import io
import math
import struct
import unittest
import wave
from speech import bands, extract, recording_id, FRAME, STEPS, BANDS

def wav(hz, level=14000):
    b=io.BytesIO()
    with wave.open(b,"wb") as f:
        f.setparams((1,2,8000,0,"NONE","not compressed"))
        data=[round(level*math.sin(2*math.pi*hz*i/8000)) for i in range(1600)]
        f.writeframes(struct.pack("<1600h",*data))
    return b.getvalue()

class SpeechTests(unittest.TestCase):
    def test_centred_signal_lands_in_correct_frequency_band(self):
        x=[math.sin(2*math.pi*1000*i/8000) for i in range(FRAME)]
        q=bands(x)
        self.assertEqual(len(q),BANDS)
        self.assertIn(q.index(max(q)),(3,4))

    def test_extract_is_a_fixed_size_non_silent_grid(self):
        a=extract(wav(1000))
        b=extract(wav(2300))
        self.assertEqual(len(a),STEPS)
        self.assertTrue(all(len(x)==BANDS and all(0<=v<=63 for v in x) for x in a))
        self.assertNotEqual(a,b)

    def test_recording_name_rejects_unknown_and_traversal(self):
        self.assertEqual(recording_id("3_george_1.wav"),(3,"george",1))
        for invalid in ("../3_george_1.wav","3_unknown_1.wav","3_george_50.wav"):
            with self.assertRaises(ValueError):
                recording_id(invalid)
