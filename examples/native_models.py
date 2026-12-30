"""Compare local ggml CPU and native HelixCore outputs without sending data off-device."""
import argparse
import base64
import json
from pathlib import Path
from struct import pack
import zlib

import numpy as np

from helixcore import ChatServer


def red_image():
    def chunk(name, data):
        return pack(">I", len(data)) + name + data + pack(">I", zlib.crc32(name + data))
    header = pack(">2I5B", 256, 256, 8, 2, 0, 0, 0)
    pixels = (b"\0" + b"\xff\0\0"*256)*256
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
           + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=Path(".venv/chat"))
    parser.add_argument("--native", default="build/native/libggml-helixcore.so")
    args = parser.parse_args()
    models = args.dir
    report = {}
    embeddings = []
    for kind, path in (("cpu", None), ("hybrid", args.native)):
        options = dict(server=models/"bin/llama-server", threads=4, native=path, min_batch=16)
        client = ChatServer(models/"minilm.gguf", embeddings=True, context=512, **options)
        with client.running():
            vectors = client.embed(["A small blue cube rests on a wooden table in a bright room.",
                                    "A square blue block sits on the table next to a window.",
                                    "The planet orbits around a distant star."])
            x = np.array(vectors)
            if x.shape != (3, 384) or not np.isfinite(x).all():
                raise RuntimeError("invalid embedding")
            embeddings.append(x)
        report["embedding_"+kind] = dict(shape=x.shape, native=client.stats)
        name = "SmolVLM-256M-Instruct-Q8_0.gguf"
        client = ChatServer(models/name, mmproj=models/("mmproj-"+name), **options)
        with client.running():
            result = client.complete([{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": red_image()}},
                {"type": "text", "text": "What color is the image? Answer with one word."}
            ]}], max_tokens=12, seed=42)
        report["vision_"+kind] = dict(answer=result["choices"][0]["message"]["content"],
                                     native=client.stats)
    report["embedding_max_abs_error"] = float(np.abs(embeddings[0]-embeddings[1]).max())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
