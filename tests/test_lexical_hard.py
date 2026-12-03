import unittest
from lexical_hard import signature, zero_trigram, scores, verify_rows

def row(choices):
    return {"schema":1,"mode":"text","split":"test","task":"synonym","id":"x",
            "input":{"lemma":"red","choices":choices,"part_of_speech":"noun"},
            "target":{"choice":choices[0]}}

class HardLexicalTests(unittest.TestCase):
    def test_signatures_and_no_trigram(self):
        a=["bus","tin","hat","job"]
        self.assertEqual(len({signature("red",w) for w in a}),1)
        self.assertTrue(all(zero_trigram("red",w) for w in a))
        self.assertFalse(zero_trigram("reads","reading"))
        self.assertEqual(verify_rows({"train":[],"validation":[],"test":[row(a)]})["test"]["synonym"],1)

    def test_length_or_overlap_breaks_control(self):
        with self.assertRaisesRegex(ValueError,"spelling"):
            verify_rows({"train":[],"validation":[],"test":[row(["bus","tin","hat","read"])]})

    def test_tied_scores_receive_fractional_credit(self):
        a=["bus","tin","hat","job"]
        q=scores([row(a)])
        self.assertEqual(q["synonym"]["ngram_accuracy"],0.25)
