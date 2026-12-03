import json
from collections import Counter
from pathlib import Path
import tempfile
import unittest
import dataproject as dp

class ContrastTests(unittest.TestCase):
    def test_separate_counterfactual_splits(self):
        self.assertIn("contrast", dp.MODES)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            dp.generate(root)
            self.assertEqual(dp.validate(root)["contrast"],1024)
            for split,count in (("train",640),("validation",192),("test",192)):
                path=root/"data/contrast"/f"{split}.jsonl"
                rows=[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(rows),count)
                self.assertEqual(set(Counter(r["pair"]["id"] for r in rows).values()),{2})
                self.assertEqual(set(Counter(r["task"] for r in rows).values()),{count//4})
            clip=[r for r in rows if r["task"]=="scoring_rule"]
            clip[0]["input"]["request"]+=" Extra unintended change."
            dp.jsonl(path,rows)
            with self.assertRaisesRegex(ValueError,"Contrast pair"):
                dp.validate(root)
