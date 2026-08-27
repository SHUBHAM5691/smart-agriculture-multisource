import unittest
from unittest.mock import patch

from src.rag.imd_advisory import (
    fetch_current_state_advisory,
    identify_state,
    retrieve_live_advisory,
    wants_live_advisory,
)


class ImdAdvisoryTests(unittest.TestCase):
    def test_detects_live_request_and_state(self):
        self.assertTrue(wants_live_advisory("What is today's weather advisory for Tamil Nadu?"))
        self.assertEqual(identify_state("forecast for Tamil Nadu"), "Tamil Nadu")

    def test_missing_state_does_not_guess(self):
        docs, error = retrieve_live_advisory("latest agromet advisory", None)
        self.assertEqual(docs, [])
        self.assertIn("state name", error)

    @patch("src.rag.imd_advisory.fetch_current_state_advisory")
    def test_prediction_state_can_supply_location(self, fetch):
        fetch.return_value = [{"content": "Rice rainfall advisory", "source": "IMD", "live": True}]
        prediction = {"inputs": {"state": "Tamil Nadu"}}
        docs, error = retrieve_live_advisory("current rice advisory", prediction)
        self.assertIsNone(error)
        self.assertEqual(docs[0]["rank"], 1)
        fetch.assert_called_once_with("Tamil Nadu")

    @patch("src.rag.imd_advisory._fetch")
    def test_empty_imd_pdf_is_reported_as_unreadable(self, fetch):
        fetch.side_effect = [
            b'<a href="https://mausam.imd.gov.in/current.pdf">PDF</a>',
            b"",
        ]
        fetch_current_state_advisory.cache_clear()

        with self.assertRaisesRegex(RuntimeError, "no readable current PDF"):
            fetch_current_state_advisory("Tamil Nadu")

        fetch_current_state_advisory.cache_clear()


if __name__ == "__main__":
    unittest.main()
