import importlib.util
import unittest


class PlanVerificationTests(unittest.TestCase):
    def test_module_exists(self):
        self.assertIsNotNone(importlib.util.find_spec("plan_verification"))

    @unittest.skipUnless(importlib.util.find_spec("plan_verification"), "not implemented")
    def test_context_and_first_error(self):
        from plan_verification import verdict
        q = {"start": "A", "goal": "C", "unavailable": [], "budget": 5,
             "steps": [{"from":"A","to":"B","action":"x","cost":2,"station":"red"},
                       {"from":"B","to":"C","action":"y","cost":3,"station":"blue"}]}
        self.assertEqual(verdict(q, ["x", "y"]), {"accepted":True,"reason":"ok","step_index":None,"cost":5})
        self.assertEqual(verdict({**q,"unavailable":["blue"]}, ["x","y"])["step_index"], 1)
        self.assertEqual(verdict(q, ["y","x"])["reason"], "wrong_state")
        self.assertEqual(verdict({**q,"budget":4}, ["x","y"])["reason"], "over_budget")
        self.assertEqual(verdict(q, ["x"])["reason"], "goal_not_reached")

    @unittest.skipUnless(importlib.util.find_spec("plan_verification"), "not implemented")
    def test_split_counts_and_controls(self):
        import plan_verification as v
        data = v.generate()
        self.assertEqual(v.validate(data), {"train": 3200, "validation": 800, "test": 800})
        self.assertEqual(v.controls(data)["test"]["length_only_binary_ceiling"], 0.5)
