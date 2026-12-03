import unittest
from collections import Counter
from importlib.util import find_spec


class TrainingModesTest(unittest.TestCase):
    def test_modes_exist(self):
        self.assertIsNotNone(find_spec("training_modes"), "Training mode generators are missing")

    @unittest.skipUnless(find_spec("training_modes"), "generator not implemented")
    def test_release_integrity_and_shape(self):
        import training_modes as m
        self.assertEqual(m.validate(m.generate()), {
            mode: {"train": 3600, "validation": 900, "test": 900} for mode in m.MODES
        })

    @unittest.skipUnless(find_spec("training_modes"), "generator not implemented")
    def test_scenarios(self):
        import training_modes as m
        self.assertEqual(m.execute([5, 0], [["add", 1, 0], ["neg", 1]]), [5, -5])
        self.assertEqual(m.answer("zone-A", [{"zone": "zone-AB", "slots": 7}]),
                         {"answer": None, "evidence": []})
        options = [{"time": 3, "cost": 6}, {"time": 6, "cost": 3}]
        self.assertEqual(m.preferred(options, "time")["choice"], 0)
        self.assertEqual(m.preferred(options, "cost")["choice"], 1)

    @unittest.skipUnless(find_spec("training_modes"), "generator not implemented")
    def test_corrupt_target_rejected(self):
        import training_modes as m
        data = m.generate()
        data["state_execution"]["test"][0]["target"] = {}
        with self.assertRaises(ValueError):
            m.validate(data)

    @unittest.skipUnless(find_spec("training_modes"), "generator not implemented")
    def test_pair_targets_and_shortcuts(self):
        import training_modes as m
        data = m.generate()
        for split, rows in data["plan_preference"].items():
            self.assertEqual(Counter(r["target"]["choice"] for r in rows), {0: 450 if split != "train" else 1800, 1: 450 if split != "train" else 1800})
        controls = m.controls(data)
        self.assertEqual(controls["test"]["plan_without_priority_upper_bound"], 0.5)
        self.assertEqual(controls["test"]["qa_without_records_upper_bound"], 0.5)
        self.assertEqual(controls["test"]["execution_without_program_upper_bound"], 0.5)
