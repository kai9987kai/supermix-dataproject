from importlib.util import find_spec
import unittest


class WorkflowTests(unittest.TestCase):
    def test_generator_exists(self):
        self.assertIsNotNone(find_spec("workflow"), "Workflow task is not implemented")

    @unittest.skipUnless(find_spec("workflow"), "generator not implemented")
    def test_releases_and_outage_control(self):
        import workflow as w
        datasets = w.generate()
        self.assertEqual(w.validate(datasets), {
            "workflow_imitation": {"train": 1600, "validation": 400, "test": 400},
            "workflow_recovery": {"train": 3200, "validation": 800, "test": 800},
        })
        self.assertEqual(w.controls(datasets)["test"]["reuse_pre_outage_plan_success"], 0.5)

    @unittest.skipUnless(find_spec("workflow"), "generator not implemented")
    def test_scorer_checks_continuity_and_blocked_steps(self):
        import workflow as w
        q = {"start": "A", "goal": "C", "unavailable": ["red"], "steps": [
            {"from": "A", "to": "C", "action": "fast", "cost": 1, "station": "red"},
            {"from": "A", "to": "B", "action": "prep", "cost": 2, "station": "blue"},
            {"from": "B", "to": "C", "action": "finish", "cost": 3, "station": "blue"},
        ]}
        self.assertEqual(w.plan(q), ["prep", "finish"])
        self.assertEqual(w.replay(q, ["prep", "finish"])["cost"], 5)
        for invalid in (["fast"], ["finish", "prep"], ["prep"]):
            with self.assertRaises(ValueError):
                w.replay(q, invalid)
