import unittest

from scripts.repro_asr_quota import run_simulation


class AsrQuotaSimulationTests(unittest.TestCase):
    def test_two_peer_contention_and_fallback_reduction(self):
        before = run_simulation(peers=2, per_peer=15, interval_s=4.0, rpm=20, use_fallback=False)
        after = run_simulation(
            peers=2, per_peer=15, interval_s=4.0, rpm=20,
            use_fallback=True, max_wait=3.0, fallback_latency_ms=0.0,
        )
        self.assertEqual(before["total_requests"], 30)
        self.assertEqual(before["primary_calls"], 30)
        self.assertGreater(before["waited_requests"], 0)
        self.assertGreater(before["latency_ms"]["p90"], 3000)
        self.assertGreater(before["latency_ms"]["max"], 10000)
        self.assertEqual(after["total_requests"], 30)
        self.assertGreater(after["fallback_calls"], 0)
        self.assertEqual(after["primary_calls"] + after["fallback_calls"], 30)
        self.assertLess(after["latency_ms"]["p90"], before["latency_ms"]["p90"])
        self.assertLess(after["latency_ms"]["max"], before["latency_ms"]["max"])


if __name__ == "__main__":
    unittest.main()
