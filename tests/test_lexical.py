import unittest
from lexical import parse_lines, make_rows, verify_rows

class LexicalTests(unittest.TestCase):
    def test_related_lemmas_never_cross_splits(self):
        lines=[
          "00000001 03 n 02 cat 0 feline 0 001 @ 00000003 n 0000 | fixture",
          "00000002 03 n 02 cat 0 mouser 0 001 @ 00000003 n 0000 | fixture",
          "00000003 03 n 01 animal 0 000 | fixture",
        ]
        senses=parse_lines(lines,"n")
        for n in range(4,400):
            word="test"+chr(97+n//26)+chr(97+n%26)
            senses[f"n:{n:08}"]=((word,),())
        rows=make_rows(senses,limit=1000)
        verify_rows(rows)
        self.assertTrue(rows)
        used={r["split"] for r in rows
              if any(x in {"cat","feline","mouser"} for x in [r["input"]["lemma"],*r["input"]["choices"]])}
        self.assertLessEqual(len(used),1)

    def test_parser_keeps_relations_not_glosses(self):
        rows=parse_lines(["00000001 03 n 02 cat 0 feline 0 001 @ 00000003 n 0000 | text is ignored"],"n")
        self.assertEqual(rows,{"n:00000001":(("cat","feline"),("n:00000003",))})
