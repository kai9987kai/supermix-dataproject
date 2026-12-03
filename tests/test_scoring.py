import unittest
from score_contrast import score

class ScoringTests(unittest.TestCase):
    def test_pair_requires_both_and_missing_is_wrong(self):
        rows=[
            {"id":"a","task":"switch","pair":{"id":"p"},"target":{"matches":True}},
            {"id":"b","task":"switch","pair":{"id":"p"},"target":{"matches":False}},
        ]
        report=score(rows,[{"id":"a","prediction":{"matches":True}}])
        self.assertEqual(report["rows_correct"],1)
        self.assertEqual(report["pairs_correct"],0)
        self.assertEqual(report["missing"],1)
        self.assertEqual(score(rows,[{"id":"a","prediction":{"matches":1}}])["rows_correct"],0)
        with self.assertRaisesRegex(ValueError,"Unknown prediction"):
            score(rows,[{"id":"test-unknown","prediction":{}}])
