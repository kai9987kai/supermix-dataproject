import unittest
from paired_digits import make_pairs, verify_pairs, model_input

def fixture(kind, split="test"):
    return {
        f"{kind}{d}": {"id":f"{kind}{d}", "split":split,
                      "source":{"speaker":"s","file":f"{d}_s_0.wav"},
                      "input":{"marker":d}, "target":{"digit":d}}
        for d in range(10)
    }

class PairTests(unittest.TestCase):
    def test_both_marginals_are_balanced(self):
        speech,image=fixture("a"),fixture("i")
        rows=make_pairs("test",speech,image)
        self.assertEqual(len(rows),20)
        counts=verify_pairs("test",rows,speech,image)
        self.assertEqual(counts,{"rows":20,"matches":10,"mismatches":10,"groups":1})
        payload=model_input(rows[0],speech,image)
        self.assertEqual(set(payload),{"request","audio","image"})
        self.assertNotIn("refs",payload)

    def test_leakage_or_wrong_label_rejected(self):
        speech,image=fixture("a"),fixture("i")
        rows=make_pairs("test",speech,image)
        rows[0]["target"]["match"]=not rows[0]["target"]["match"]
        with self.assertRaisesRegex(ValueError,"label"):
            verify_pairs("test",rows,speech,image)
        rows[0]["target"]["match"]=not rows[0]["target"]["match"]
        image[rows[0]["refs"]["image"]]["split"]="train"
        with self.assertRaisesRegex(ValueError,"split"):
            verify_pairs("test",rows,speech,image)
