import unittest

from prediction.yield_subprocess import predict_yield


class YieldSubprocessTests(unittest.TestCase):
    def test_real_prediction_completes_in_isolated_process(self):
        result = predict_yield({
            "crop": "Rice",
            "season": "Kharif     ",
            "state": "Tamil Nadu",
            "crop_year": 2024,
            "area": 1.0,
            "production": 1.0,
            "rainfall": 1200.0,
            "fertilizer": 100.0,
            "pesticide": 10.0,
        })
        self.assertIn("prediction", result)
        self.assertEqual(result["explanation"]["type"], "shap")


if __name__ == "__main__":
    unittest.main()
