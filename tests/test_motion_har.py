import struct
import unittest
from motion_har import encode_window, choose_split, SHAPE

class MotionTests(unittest.TestCase):
    def test_averages_consecutive_samples_and_interleaves_axes(self):
        data=[[float(c)/64]*128 for c in range(6)]
        encoded,clips=encode_window(data)
        self.assertEqual(len(encoded),SHAPE[0]*SHAPE[1])
        self.assertEqual(clips,0)
        self.assertEqual(list(struct.unpack("96b",encoded))[:6],[0,1,2,2,2,2])
        varying=[[ix//8/64 for ix in range(128)]]+[[0.0]*128 for _ in range(5)]
        encoded,_=encode_window(varying)
        self.assertEqual(list(struct.unpack("96b",encoded))[::6],list(range(16)))

    def test_published_test_split_never_reassigned(self):
        self.assertEqual(choose_split("test",2),"test")
        self.assertEqual(choose_split("train",1),"validation")
        self.assertEqual(choose_split("train",3),"train")
        with self.assertRaises(ValueError):
            choose_split("dev",3)

    def test_bad_window_rejected(self):
        with self.assertRaises(ValueError):
            encode_window([[0.0]*127 for _ in range(6)])
