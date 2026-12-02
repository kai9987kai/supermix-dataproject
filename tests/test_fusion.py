import json
from collections import Counter
from pathlib import Path
import tempfile
import unittest

import dataproject as dp

class FusionTests(unittest.TestCase):
    def test_five_fusion_tasks_and_balanced_agreement(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            dp.generate(root)
            self.assertEqual(dp.validate(root).get("fusion"),600)
            for split, count in (("train",360),("validation",120),("test",120)):
                path=root/"data"/"fusion"/f"{split}.jsonl"
                rows=[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(rows),count)
                self.assertEqual(len({r["task"] for r in rows}),5)
                groups={r["group"] for r in rows}
                self.assertEqual(len(groups),count//5)
                self.assertEqual(Counter(r["target"]["matches"] for r in rows if r["task"]=="check_manifest"),
                                 {True:count//10,False:count//10})
            sample=rows[0]
            self.assertEqual({a["role"] for a in sample["assets"]},{"image","audio"})
            sample["assets"][0]["sha256"]="0"*64
            dp.jsonl(path,rows)
            with self.assertRaisesRegex(ValueError,"asset checksum"):
                dp.validate(root)
