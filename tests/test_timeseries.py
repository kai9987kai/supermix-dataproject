import unittest
from datetime import datetime, timedelta
import timeseries as ts

class TimeSeriesTests(unittest.TestCase):
    def setUp(self):
        t=datetime(2020,1,1,12)
        self.points=[(t+timedelta(minutes=10*i),i) for i in range(500)]

    def test_horizon_is_one_hour_not_next_value(self):
        row=next(ts.windows("appliance-energy","train",self.points))
        self.assertEqual(row["input"]["history"],list(range(12)))
        self.assertEqual(row["target"]["value"],17)
        self.assertEqual(datetime.fromisoformat(row["target_at"])-datetime.fromisoformat(row["input_end"]),timedelta(hours=1))

    def test_missing_steps_never_bridge_gaps(self):
        points=self.points[:12]+self.points[13:18]
        self.assertEqual(list(ts.windows("appliance-energy","train",points,history=11)),[])

    def test_windows_stay_inside_chronological_source_splits(self):
        last=None
        for split,part in ts.partitions(self.points).items():
            rows=list(ts.windows("appliance-energy",split,part))
            self.assertTrue(rows)
            self.assertTrue(all(row["split"]==split for row in rows))
            self.assertGreaterEqual(datetime.fromisoformat(rows[0]["window_start"]), part[0][0])
            self.assertLessEqual(datetime.fromisoformat(rows[-1]["target_at"]),part[-1][0])
            if last:
                self.assertLess(last,rows[0]["window_start"])
            last=rows[-1]["target_at"]
