import unittest

from pollinator_sim import make_groups, solve, validate
from hf_export import map_row, read_rows, ROOT


class PollinatorSimTests(unittest.TestCase):
    def test_rules_and_early_gust(self):
        x = {"start": [2, 2], "weather": {
            "warmth": [3, 3, 3, 3, 3], "gust": [0, 2, 0, 1, 0], "heading": list("NESWN")},
            "raster": [[0] * 5 for _ in range(5)]}
        x["raster"][2][0] = 2
        self.assertEqual(solve(x), {"takeoff_tick": 3, "landing": [0, 2], "found_flower": True})

    def test_committed_snapshots_match_rebuild(self):
        disk = {s:list(read_rows(ROOT / "data" / "pollinator_sim" / f"{s}.jsonl.gz"))
                for s in ("train", "validation", "test")}
        self.assertEqual(disk, dict(make_groups()))
        counts = validate(disk)
        self.assertEqual({s:m["rows"] for s,m in counts.items()},
                         {"train": 4800, "validation": 800, "test": 800})
        self.assertEqual(counts["test"]["eight_tick_exact_row_accuracy"], .5)
        self.assertEqual(map_row("pollinator_sim", disk["test"][0])["license"], "CC0-1.0")
        disk["test"][0]["target"]["takeoff_tick"] += 1
        with self.assertRaises(ValueError):
            validate(disk)
