import unittest
from importlib.util import find_spec


class BioModesTests(unittest.TestCase):
    def test_module_available(self):
        self.assertIsNotNone(find_spec("bio_modes"))

    @unittest.skipUnless(find_spec("bio_modes"), "not implemented")
    def test_survey_uses_only_actual_visits(self):
        from bio_modes import occupancy
        visits = [{"observation": "missed", "detect_if_present_pct": 80},
                  {"observation": "not_detected", "detect_if_present_pct": 50}]
        self.assertEqual(occupancy(60, visits)["occupancy_probability_bp"], 4286)
        self.assertEqual(occupancy(60, visits + [
            {"observation": "detected", "detect_if_present_pct": 25}
        ])["occupancy_probability_bp"], 10000)

    @unittest.skipUnless(find_spec("bio_modes"), "not implemented")
    def test_plant_uses_growth_not_final_height(self):
        from bio_modes import plant_effect
        rows = [{"variety": "oak", "start_mm": 30,"end_mm": 35,"condition":"control"},
                {"variety": "oak", "start_mm": 10,"end_mm": 17,"condition":"shade"}]
        self.assertEqual(plant_effect(rows, "oak"), {"delta_mm":2,"direction":"increase"})

    @unittest.skipUnless(find_spec("bio_modes"), "not implemented")
    def test_paired_dataset(self):
        import bio_modes as b
        data = b.generate()
        self.assertEqual(b.validate(data), {
            m: {"train":3200,"validation":800,"test":800} for m in b.MODES})
        for r in b.controls(data).values():
            self.assertEqual(r["test"]["omission_accuracy_ceiling"], 0.5)
