import unittest
from importlib.util import find_spec


class QuadratTests(unittest.TestCase):
    def test_new_mode(self):
        self.assertIsNotNone(find_spec("quadrats"))

    @unittest.skipUnless(find_spec("quadrats"), "not implemented")
    def test_count_and_fusion_control(self):
        import quadrats as q
        self.assertEqual(q.solve({"raster":["2030","0202"],"field_note":{"zone":"west","minimum":2}}),
                         {"count":2,"meets_minimum":True})
        self.assertEqual(q.validate(q.generate()), {"train":4800,"validation":800,"test":800})
