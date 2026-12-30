#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Check which interval samples remain after simulation stops.

Copyright © 2024, United States Government, as represented by the Administrator
of the National Aeronautics and Space Administration. All rights reserved.

The “Fault Model Design tools - fmdtools version 2” software is licensed
under the Apache License, Version 2.0 (the "License"); you may not use this
file except in compliance with the License. You may obtain a copy of the
License at http://www.apache.org/licenses/LICENSE-2.0.

Unless required by applicable law or agreed to in writing, software distributed
under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
"""

import unittest

import numpy as np

from fmdtools.define.block.function import ExampleFunction
from fmdtools.sim.propagate import nominal


class StopAtTime(ExampleFunction):
    __slots__ = ()

    def reached_limit(self):
        return self.t.time >= self.p.z


class TestIntervalHistory(unittest.TestCase):
    def test_interval_samples_match_full_history_at_schedule_boundaries(self):
        for stop in (0, 4, 6):
            params = {"end_time": 6, "end_condition": "reached_limit"}
            model = StopAtTime(p={"z": stop}, sp=params)
            expected, full = nominal(model)
            for interval in (1, 2, 3, 8):
                with self.subTest(stop=stop, interval=interval):
                    sampled = StopAtTime(
                        p={"z": stop},
                        sp={**params, "track_times": ("interval", interval)},
                    )
                    result, history = nominal(sampled)
                    self.assertEqual(result, expected)
                    self.assertEqual(history.keys(), full.keys())
                    for name, values in full.items():
                        np.testing.assert_array_equal(
                            history[name], values[::interval], err_msg=name
                        )

    def test_stop_on_recording_step_keeps_that_sample(self):
        model = StopAtTime(
            p={"z": 2.0},
            sp={"end_time": 6, "end_condition": "reached_limit",
                "track_times": ("interval", 2)},
        )
        _, history = nominal(model)

        np.testing.assert_array_equal(history["time"], [0, 2])
        np.testing.assert_array_equal(history["s.x"], [0, 2])
        np.testing.assert_array_equal(history["m.faults.low"], [False, False])


if __name__ == "__main__":
    unittest.main()
