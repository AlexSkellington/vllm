import unittest

import ampere_canary as canary


class AmpereCanaryTest(unittest.TestCase):
    def setUp(self):
        self.legs = {
            name: {**dict.fromkeys(canary.LIMITS, 100.0),
                   'capacity': 532_977, 'greedy': {key: [key] for key in canary.GREEDY_CASES}}
            for name in ('A1', 'A2', 'B1', 'B2')
        }

    def test_matches_production(self):
        self.assertTrue(canary.evaluate(self.legs)['passed'])

    def test_speedup_cannot_hide_a_different_regression(self):
        for name in ('B1', 'B2'):
            self.legs[name].update(cold_200k_s=108, warm_200k_pair_tps=150)
        result = canary.evaluate(self.legs)
        self.assertFalse(result['passed'])
        self.assertIn('cold_200k_s', result['failures'][0])

    def test_changed_output_blocks(self):
        self.legs['B2']['greedy']['records'] = ['different']
        self.assertFalse(canary.evaluate(self.legs)['passed'])

    def test_short_prefill_speedup_cannot_override_greedy_output_changes(self):
        for name in ('B1', 'B2'):
            self.legs[name]['warm_16k_ttft_s'] = 83.6
            self.legs[name]['greedy']['cold_560'] = ['different']
        result = canary.evaluate(self.legs)
        self.assertFalse(result['passed'])
        self.assertIn('cold_560', result['failures'][0])

    def test_invalid_or_missing_samples_cannot_pass(self):
        self.legs['B1']['acceptance'] = float('nan')
        self.assertFalse(canary.evaluate(self.legs)['passed'])
        del self.legs['B1']['acceptance']
        with self.assertRaises(KeyError):
            canary.evaluate(self.legs)

    def test_live_backend_and_two_context_capacity_required(self):
        routes = '\n'.join(canary.ROUTES)
        self.assertEqual(canary.capacity(routes + '\nGPU KV cache size: 532,977 tokens'), 532_977)
        with self.assertRaisesRegex(RuntimeError, 'below 524288'):
            canary.capacity(routes + '\nGPU KV cache size: 515,598 tokens')
        with self.assertRaisesRegex(RuntimeError, 'backend evidence'):
            canary.capacity('GPU KV cache size: 532,977 tokens')


if __name__ == '__main__':
    unittest.main()
