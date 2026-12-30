"""Single-slot KV payload planning for standard dense Qwen2 GGUF models."""
import struct

KV_FORMATS = {
    "f16": ("f16", "f16"),
    "q8_0": ("q8_0", "q8_0"),
    "mixed": ("q8_0", "q4_0"),
    "q4_0": ("q4_0", "q4_0"),
}


def _geometry(model):
    # Only examine the metadata prefix. Never allocate from untrusted lengths.
    with open(model, "rb") as stream:
        data = stream.read(1 << 20)
    pos = 0

    def take(n):
        nonlocal pos
        pos += n
        if pos > len(data):
            raise ValueError("incomplete GGUF metadata prefix, specify --kv-cache")
        return data[pos-n:pos]

    def uint(n):
        return int.from_bytes(take(n), "little")

    def string():
        return take(uint(8))

    magic, version, _, count = struct.unpack("<4sIQQ", take(24))
    if magic != b"GGUF" or version not in (2, 3):
        raise ValueError("expected little-endian GGUF v2 or v3")
    sizes = (1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)
    meta = {}
    for _ in range(min(count, 4096)):
        name = string()
        if name.startswith(b"tokenizer."):
            break
        kind = uint(4)
        if kind == 8:
            meta[name] = string()
        elif kind == 9:
            item, length = uint(4), uint(8)
            if item == 8 and length <= 4096:
                for _ in range(length):
                    string()
            elif item < len(sizes) and sizes[item]:
                take(sizes[item] * length)
            else:
                raise ValueError("unsupported GGUF array, specify --kv-cache")
        elif kind < len(sizes):
            number = uint(sizes[kind])
            if kind == 4:
                meta[name] = number
        else:
            raise ValueError("unknown GGUF field")
    layers, width, heads, kv = (meta.get(b"qwen2." + key) for key in
                                (b"block_count", b"embedding_length", b"attention.head_count",
                                 b"attention.head_count_kv"))
    if (meta.get(b"general.architecture") != b"qwen2" or
            not all(type(n) is int and n > 0 for n in (layers, width, heads, kv)) or
            width % (32 * heads) or heads % kv or
            any(meta.get(b"qwen2.attention." + side, width // heads) != width // heads
                for side in (b"key_length", b"value_length"))):
        raise ValueError("KV budgeting requires standard Qwen2 metadata, specify --kv-cache")
    return layers * kv * (width // heads)


def plan_kv(model, context, budget_mib):
    """Return the highest precision preset fitting the estimated KV tensor budget."""
    if type(budget_mib) is not int or budget_mib <= 0 or context <= 0:
        raise ValueError("KV budget and context must be positive")
    blocks = _geometry(model) * ((context + 255) // 256 * 256) // 32
    sizes = {"f16": 64, "q8_0": 34, "q4_0": 18}
    for preset, (key, value) in KV_FORMATS.items():
        payload = blocks * (sizes[key] + sizes[value])
        if payload <= budget_mib * 2**20:
            return preset, payload
    raise ValueError("even Q4_0 exceeds the KV budget, reduce context or raise --kv-budget-mib")
