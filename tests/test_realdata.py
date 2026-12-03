import io
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile
import realdata as rd

def digits_row(n,label):
    return (",".join(map(str,[n]*64+[label]))+"\n").encode()

class RealDataTests(unittest.TestCase):
    def test_train_duplicate_cannot_leak_into_published_digit_test(self):
        parts={
            "optdigits.tra":digits_row(1,1)+digits_row(2,2)+digits_row(3,3),
            "optdigits.tes":digits_row(1,1)+digits_row(3,8),
        }
        records, report=rd.assemble("optdigits",parts)
        self.assertEqual(report["conflicting_rows_dropped"],2)
        self.assertEqual(report["same_label_duplicates_dropped"],1)
        test=[r for r in records if r["split"]=="test"]
        self.assertEqual(len(test),1)
        self.assertEqual(test[0]["target"]["digit"],1)
        self.assertEqual(test[0]["source"]["member"],"optdigits.tes")

    def test_pinned_zip_rejects_changed_bytes(self):
        raw=io.BytesIO()
        with ZipFile(raw,"w") as z:
            z.writestr("optdigits.tra",digits_row(1,1))
        with self.assertRaisesRegex(ValueError,"archive digest"):
            rd.members("optdigits",raw.getvalue())

    def test_validator_rejects_modified_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"train.jsonl"
            path.write_text('{"id":"a"}\n',encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"snapshot digest"):
                rd.verify_shard(path,{"sha256":"0"*64,"rows":1},"optdigits","train")
