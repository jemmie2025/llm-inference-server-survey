"""Synthetic unit-test fixtures only. Not inference measurements."""
import unittest
from benchmark import percentile, summarize

class MetricsTests(unittest.TestCase):
    def test_percentile(self):
        self.assertEqual(percentile([3, 1, 2], .5), 2)
        self.assertAlmostEqual(percentile([1, 2, 3], .95), 2.9)
        self.assertIsNone(percentile([], .95))

    def test_aggregate_counts_errors_and_wall_time(self):
        sample = {'ok': True, 'output_tokens': 20, 'first_text_s': .2,
                  'e2e_s': 2, 'decode_tok_s': 10}
        result = summarize([sample, sample, {'ok': False}], 4)
        self.assertEqual(result['aggregate_output_tok_s'], 10)
        self.assertEqual(result['failed'], 1)
        self.assertEqual(result['success_rate'], 2/3)
        self.assertEqual(result['requests_s'], .5)

    def test_all_failed(self):
        result = summarize([{'ok': False}], 2)
        self.assertEqual(result['aggregate_output_tok_s'], 0)
        self.assertIsNone(result['e2e_s_p95'])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            summarize([], 1)
        with self.assertRaises(ValueError):
            summarize([{'ok': False}], 0)

if __name__ == '__main__':
    unittest.main()
