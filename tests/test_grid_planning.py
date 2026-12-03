import unittest
import grid_planning as gp

class GridTests(unittest.TestCase):
    def test_optimal_ties_and_no_route(self):
        grid=["...","...","..."]
        y=gp.solve(grid,(0,0),(2,2))
        self.assertEqual(y["distance"],4)
        self.assertEqual(y["optimal_first_steps"],["E","S"])
        self.assertEqual(len(y["actions"]),4)
        self.assertEqual(gp.solve([".#.",".#.",".#."],(0,0),(0,2)),
            {"reachable":False,"distance":None,"optimal_first_steps":[],"actions":[]})

    def test_d4_fingerprint_ignores_reflections(self):
        grid=["#..",".##","..."]
        self.assertEqual(gp.layout_id(grid),gp.layout_id([row[::-1] for row in grid]))
        self.assertNotEqual(gp.layout_id(grid),gp.layout_id(["...","...","..."]))

    def test_small_split_and_class_balance(self):
        rows=gp.generate(seed=42,counts={"train":2,"validation":2,"test":2})
        counts=gp.validate_rows(rows)
        self.assertEqual(counts["test"]["rows"],12)
        self.assertEqual(counts["test"]["reachable"],6)
        self.assertEqual(counts["test"]["by_family"]["ring"],6)
        rows["test"][0]["target"]["distance"]=999
        with self.assertRaisesRegex(ValueError,"target"):
            gp.validate_rows(rows)
