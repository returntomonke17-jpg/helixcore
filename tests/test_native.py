"""CLI and process-level tests. native/test.sh exercises the real plugin."""
import io
import os
import sys
import unittest
from unittest.mock import patch

from helixcore.chat import ChatServer, _native_stats


class Native(unittest.TestCase):
    def client(self, **options):
        return ChatServer(__file__, server=sys.executable, **options)

    def test_flags(self):
        before = os.environ.get("GGML_BACKEND_PATH")
        server = self.client(native=__file__, min_batch=16, gpu_percent=20, decode_percent=8, adaptive=True)
        self.assertEqual(server.env["HELIX_ADAPTIVE"], "1")
        with self.assertRaises(ValueError):
            self.client(native=__file__, adaptive=True)
        self.assertEqual(server.env["HELIX_MIN_BATCH"], "16")
        self.assertEqual(server.env["HELIX_GPU_PERCENT"], "20")
        self.assertEqual(server.env["HELIX_DECODE_PERCENT"], "8")
        self.assertEqual(self.client(native=__file__).env["HELIX_DECODE_PERCENT"], "0")
        with self.assertRaises(ValueError):
            self.client(decode_percent=8)
        for share in (-1, 51):
            with self.assertRaises(ValueError):
                self.client(native=__file__, decode_percent=share)
        self.assertEqual(os.environ.get("GGML_BACKEND_PATH"), before)
        with self.assertRaises(ValueError):
            self.client(native=__file__, gpu_percent=0)
        with self.assertRaises(ValueError):
            self.client(native=__file__, min_batch=2049)
        with self.assertRaises(ValueError):
            self.client(native="missing.so")

    def test_hidden_gpu_rows(self):
        self.assertEqual(self.client(native=__file__).env["HELIX_Q4_ROWS"], "0")
        for rows in (512, 2048):
            client = self.client(native=__file__, direct_q4=True, q4_rows=rows)
            self.assertEqual(client.env["HELIX_Q4_ROWS"], str(rows))
        for rows in (-1, 2049, True, 0.5):
            with self.assertRaises(ValueError):
                self.client(native=__file__, direct_q4=True, q4_rows=rows)
        with self.assertRaises(ValueError):
            self.client(native=__file__, q4_rows=512)

    def test_staggered_submission(self):
        self.assertEqual(self.client(native=__file__).env["HELIX_CPU_LEAD"], "0")
        for value in (10, 75):
            server = self.client(native=__file__, ivy=True, decode_percent=12, cpu_lead=value)
            self.assertEqual(server.env["HELIX_CPU_LEAD"], str(value))
        for value in (-1, 76, 1.5, True):
            with self.assertRaises(ValueError):
                self.client(native=__file__, ivy=True, decode_percent=12, cpu_lead=value)
        for flags in ({"ivy": True}, {"decode_percent": 12}):
            with self.assertRaises(ValueError):
                self.client(native=__file__, cpu_lead=10, **flags)

    def test_ivy_attention(self):
        client = self.client(native=__file__, ivy=True, decode_percent=8, attention_percent=12)
        self.assertEqual(client.env["HELIX_IVY"], "1")
        self.assertEqual(client.env["HELIX_ATTN_PERCENT"], "12")
        self.assertIn("-fa", client.args)
        with self.assertRaises(ValueError):
            self.client(ivy=True)
        control = self.client(native=__file__, ivy=True)
        self.assertEqual(control.env["HELIX_DECODE_PERCENT"], "0")
        self.assertEqual(control.env["HELIX_IVY"], "1")
        for flags in ({"attention_percent": 51}, {"attention_percent": -1}):
            with self.assertRaises(ValueError):
                self.client(native=__file__, **flags)
        with self.assertRaises(ValueError):
            self.client(attention_percent=12)

    def test_statistics(self):
        log = io.BytesIO(b"other messages\nhelixcore: renderer=Intel\n"
                         b"helixcore: interval selected=4096 medians_us 0=2010 4096=1800\n"
                         b"helixcore: projection medians_us 0=750 4096=640\n"
                         b"helixcore: readback medians_us 0=0 4096=35\n"
                         b"helixcore: matmuls=3 gpu_rows=8 cpu_rows=20 retries=0 cache_hits=1 "
                         b"cache_bytes=128 vectors=2 cpu_vectors=3 selected_rows=4096 "
                         b"plan_hits=2 submit_us=67 collect_us=99 gaps=1 ivy_calls=3 attn_calls=1 attn_rows=12 kv_bytes=100 kv_skipped=50 kv_calls=28 steady_gpu=9 steady_cpu=1 projection_us=7444 lead_us=453 lead_calls=2 hidden_pairs=2 hidden_calls=3 hidden_count=1 hidden_bytes=163840 hidden_us=444 hidden_submit_us=66 hidden_wait_us=42\n"
                         b"helixcore: matmuls=0 gpu_rows=0 cpu_rows=0 retries=1\n")
        stats = _native_stats(log)
        self.assertEqual(stats["matmuls"], 3)
        self.assertEqual(stats["renderer"], "Intel")
        self.assertEqual(stats["retries"], 1)
        self.assertEqual(stats["cache_hits"], 1)
        self.assertEqual(stats["vectors"], 2)
        self.assertEqual(stats["cpu_vectors"], 3)
        self.assertEqual(stats["selected_rows"], 4096)
        self.assertEqual(stats["intervals_us"], [{"selected": 4096, "0": 2010, "4096": 1800}])
        self.assertEqual(stats["plan_hits"], 2)
        self.assertEqual(stats["ivy_calls"], 3)
        self.assertEqual(stats["lead_us"], 453)
        self.assertEqual(stats["lead_calls"], 2)
        self.assertEqual(stats["hidden_pairs"], 2)
        self.assertEqual(stats["hidden_calls"], 3)
        self.assertEqual(stats["hidden_count"], 1)
        self.assertEqual(stats["hidden_bytes"], 163840)
        self.assertEqual(stats["hidden_us"], 444)
        self.assertEqual(stats["hidden_submit_us"], 66)
        self.assertEqual(stats["hidden_wait_us"], 42)
        self.assertEqual(stats["attn_calls"], 1)
        self.assertEqual(stats["projections_us"], [{"0": 750, "4096": 640}])
        self.assertEqual(stats["readback_us"], [{"0": 0, "4096": 35}])
        self.assertEqual(stats["steady_gpu"], 9)
        self.assertEqual(stats["steady_cpu"], 1)
        self.assertEqual(stats["projection_us"], 7444)
        self.assertEqual(stats["kv_calls"], 28)
        self.assertEqual(stats["kv_skipped"], 50)
        self.assertEqual(stats["submit_us"], 67)
        self.assertEqual(stats["collect_us"], 99)
        self.assertEqual(stats["gaps"], 1)

    @patch("helixcore.chat.subprocess.call", side_effect=[-11, 0])
    def test_restart_without_plugin(self, run):
        self.client(native=__file__).serve()
        self.assertEqual(run.call_count, 2)
        self.assertIn("GGML_BACKEND_PATH", run.call_args_list[0].kwargs["env"])
        self.assertNotIn("GGML_BACKEND_PATH", run.call_args_list[1].kwargs["env"])

    def test_modes(self):
        self.assertIn("--mmproj", self.client(mmproj=__file__).args)
        with self.assertRaises(ValueError):
            self.client(mmproj=__file__, embeddings=True)
        with self.assertRaises(ValueError):
            self.client().embed(["test"])
        server = self.client(embeddings=True)
        with patch.object(server, "_post", return_value={"data": [
            {"index": 1, "embedding": [1]}, {"index": 0, "embedding": [0]}]}):
            self.assertEqual(server.embed(["a", "b"]), [[0], [1]])
