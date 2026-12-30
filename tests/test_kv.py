import struct
import sys
import tempfile
import unittest
from pathlib import Path

from helixcore.chat import ChatServer
from helixcore.kv import plan_kv


def string(data):
    return struct.pack("<Q", len(data)) + data


class CacheTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.model = Path(directory.name) / "layout.gguf"
        fields = [string(b"general.architecture") + struct.pack("<I", 8) + string(b"qwen2"),
                  string(b"general.tags") + struct.pack("<IIQ", 9, 8, 1) + string(b"chat")]
        for key, value in [(b"block_count", 28), (b"embedding_length", 3584),
                           (b"attention.head_count", 28), (b"attention.head_count_kv", 4)]:
            fields.append(string(b"qwen2." + key) + struct.pack("<II", 4, value))
        self.model.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, len(fields)) + b"".join(fields))

    def client(self, **options):
        return ChatServer(self.model, server=sys.executable, **options)

    def test_padding_and_cutoffs(self):
        for mib, preset in [(224, "f16"), (119, "q8_0"), (91, "mixed"), (63, "q4_0")]:
            self.assertEqual(plan_kv(self.model, 4095, mib), (preset, mib * 2**20))
        with self.assertRaises(ValueError):
            plan_kv(self.model, 4097, 63)

    def test_flags(self):
        client = self.client(native=__file__, direct_q4=True, kv_budget_mib=100, prompt_cache_mib=0)
        self.assertEqual(client.env["HELIX_DIRECT_Q4"], "1")
        self.assertEqual(client.args[-8:], ["--cache-ram", "0", "-fa", "on", "-ctk", "q8_0", "-ctv", "q4_0"])
        self.assertNotIn("-ctk", self.client().args)

    def test_direct_kv(self):
        self.assertEqual(self.client(native=__file__).env["HELIX_DIRECT_KV"], "0")
        for opts in [dict(kv_cache="q8_0"), dict(kv_budget_mib=119)]:
            c = self.client(native=__file__, direct_kv=True, **opts)
            self.assertEqual(c.env["HELIX_DIRECT_KV"], "1")
            self.assertEqual(c.env["HELIX_DIRECT_Q4"], "0")
        for opts in [dict(kv_cache="q8_0"), dict(native=__file__),
                     dict(native=__file__, kv_budget_mib=91), dict(native=__file__, kv_cache="q4_0")]:
            with self.assertRaises(ValueError):
                self.client(direct_kv=True, **opts)

    def test_invalid(self):
        for options in [dict(kv_cache="invalid"), dict(prompt_cache_mib=-1), dict(request_timeout=0),
                        dict(kv_cache="mixed", embeddings=True), dict(direct_q4=True),
                        dict(kv_budget_mib=65, kv_cache="f16"),
                        dict(native=__file__, attention_percent=10, kv_cache="q8_0")]:
            with self.assertRaises(ValueError):
                self.client(**options)

    def test_bad_metadata(self):
        for data in [b"", self.model.read_bytes().replace(b"qwen2", b"other"),
                     struct.pack("<4sIQQQ", b"GGUF", 3, 0, 1, 2**64-1)]:
            self.model.write_bytes(data)
            with self.assertRaises(ValueError):
                self.client(kv_budget_mib=200)
