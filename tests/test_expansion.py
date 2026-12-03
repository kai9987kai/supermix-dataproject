import ast
import json
from pathlib import Path
import tempfile
import unittest
import dataproject as dp

class ExpansionTests(unittest.TestCase):
    def test_every_mode_grows_without_losing_group_separation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dp.generate(root)
            self.assertEqual({mode:n for mode,n in dp.validate(root).items() if mode in dp.SINGLE_MODES}, dict.fromkeys(dp.SINGLE_MODES, 70))
            for mode in dp.SINGLE_MODES:
                for split, count in {"train":42,"validation":14,"test":14}.items():
                    path = root / "data" / mode / f"{split}.jsonl"
                    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                    self.assertEqual(len(rows),count)
                    self.assertGreaterEqual(len({row["task"] for row in rows}),3)
                    if mode == "code":
                        for row in rows:
                            ast.parse(row["target"]["code"])

    def test_validation_refuses_asset_reuse_across_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dp.generate(root)
            paths = [root / "data/image" / f"{s}.jsonl" for s in ("train","test")]
            train, test = [[json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()] for p in paths]
            test[0]["asset"] = train[0]["asset"]
            dp.jsonl(paths[1],test)
            with self.assertRaisesRegex(ValueError,"Asset split leakage"):
                dp.validate(root)
