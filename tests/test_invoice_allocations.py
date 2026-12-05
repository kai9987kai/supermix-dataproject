import unittest
from hf_export import ROOT, map_row, read_rows
from invoice_allocations import generate, solve, validate


class InvoiceAllocationsTests(unittest.TestCase):
    def test_cutoff_is_inclusive_due_day_not_overdue(self):
        x=dict(query="A",cutoff=5,invoices=[dict(id="A",principal=110,due=5),
                                           dict(id="B",principal=170,due=9)],
               receipts=[dict(id="R",posted=5,amount=100),dict(id="S",posted=7,amount=20)],
               allocations=[["B","R",40],["A","R",60],["A","S",20]],
               credits=[["A",6,30]])
        self.assertEqual(solve(x),dict(paid=60,credit=0,remaining=50,status="open"))
        x["cutoff"]=6
        self.assertEqual(solve(x),dict(paid=60,credit=30,remaining=20,status="overdue"))
        x["cutoff"]=7
        self.assertEqual(solve(x),dict(paid=80,credit=30,remaining=0,status="settled"))
        x["allocations"][0][-1]=41
        with self.assertRaises(ValueError):
            solve(x)

    def test_snapshots_and_holdout(self):
        ds={s:list(read_rows(ROOT/"data"/"invoice_allocations"/f"{s}.jsonl.gz"))
            for s in ("train","validation","test")}
        self.assertEqual(ds,generate())
        m=validate(ds)
        self.assertEqual([m[s]["rows"] for s in ds],[4800,800,800])
        self.assertEqual(m["test"]["extended_rows"],400)
        self.assertEqual(m["test"]["ignore_cutoff_exact_accuracy"],.5)
        self.assertEqual(map_row("invoice_allocations",ds["test"][0])["license"],"CC0-1.0")
        ds["test"][0]["target"]["remaining"]+=1
        with self.assertRaises(ValueError):
            validate(ds)
