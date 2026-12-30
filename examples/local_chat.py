"""Check chat and a single camera tool call without executing any action."""
import argparse

from helixcore import ChatServer
from helixcore.chat import view_probe

parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("--server", default="llama-server")
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--port", type=int, default=1234)
server = ChatServer(**vars(parser.parse_args()))
with server.running() as client:
    reply = client.complete([{"role": "user", "content": "In one sentence, what is a cube?"}],
                            max_tokens=96)
    print(reply["choices"][0]["message"]["content"])
    print("Camera tool probe passed" if view_probe(client) else "Camera tool probe failed")
