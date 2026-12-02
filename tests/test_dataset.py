import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import dataproject as dp

class DataTests(unittest.TestCase):
    def test_generated_data_is_reproducible_and_valid(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dp.generate(root)
            first = dp.validate(root)
            self.assertEqual(set(first), set(dp.MODES))
            before = (root / "data/image/train.jsonl").read_bytes()
            dp.generate(root)
            self.assertEqual(before, (root / "data/image/train.jsonl").read_bytes())
            png = next((root / "assets").rglob("*.png"))
            png.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "asset checksum"):
                dp.validate(root)

    def test_wikidata_import_pins_revision_and_stays_separate(self):
        entity = {"id": "Q405", "lastrevid": 12, "labels": {"en": {"value": "Moon"}},
                  "descriptions": {"en": {"value": "natural satellite of Earth"}}}
        blob = json.dumps({"entities": {"Q405": entity}}).encode()
        rules = b"User-agent: *\nDisallow: /private\n"
        with tempfile.TemporaryDirectory() as temp, patch.object(dp, "download", side_effect=[rules, blob]):
            rows = dp.import_wikidata(Path(temp), ["Q405"])
            row = rows[0]
            self.assertEqual(row["source"]["license"], "CC0-1.0")
            self.assertEqual(row["source"]["revision"], 12)
            self.assertFalse((Path(temp) / "data/text/train.jsonl").exists())

    def test_robots_disallow_stops_before_fetch(self):
        rules = b"User-agent: *\nDisallow: /wiki/\n"
        with tempfile.TemporaryDirectory() as temp, patch.object(dp, "download", return_value=rules) as request:
            with self.assertRaisesRegex(ValueError, "robots"):
                dp.import_wikidata(Path(temp), ["Q405"])
            self.assertEqual(request.call_count, 1)

    def test_rejects_arbitrary_urls(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                dp.import_wikidata(Path(temp), ["https://example.org/"])
