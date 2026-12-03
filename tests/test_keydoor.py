import unittest
from keydoor import solve, build_rows, check_rows

class KeyDoorTests(unittest.TestCase):
    def test_wrong_side_cannot_get_key(self):
        grid=[".#.","KD.",".#."]
        self.assertFalse(solve(grid,(1,2),(2,0),False)["reachable"])
        self.assertEqual(solve(grid,(1,2),(2,0),True)["distance"],3)
        result=solve(grid,(0,0),(1,2),False)
        self.assertEqual(result["distance"],3)
        self.assertEqual(result["actions"],["S","E","E"])

    def test_small_build_keeps_paired_queries(self):
        rows=build_rows(seed=42,sizes={"train":2,"validation":2,"test":2})
        counts=check_rows(rows)
        self.assertEqual(counts["test"]["rows"],8)
        self.assertEqual(counts["test"]["reachable"],6)
        self.assertEqual(counts["test"]["ring"],4)
