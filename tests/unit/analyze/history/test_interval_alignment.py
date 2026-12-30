#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Check interval history recording with local simulation steps.

Copyright © 2024, United States Government, as represented by the Administrator
of the National Aeronautics and Space Administration. All rights reserved.

The “"Fault Model Design tools - fmdtools version 2"” software is licensed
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

from fmdtools.define.block.base import SimParam
from fmdtools.define.block.function import ExampleFunction
from fmdtools.sim.propagate import nominal


class TestIntervalAlignment(unittest.TestCase):
    def test_decimal_steps_write_each_scheduled_index_once(self):
        for interval, times in (
            (1, [0.0, 0.3, 0.6, 0.9, 1.2, 1.5]),
            (2, [0.0, 0.6, 1.2]),
            (3, [0.0, 0.9]),
        ):
            with self.subTest(interval=interval):
                params = SimParam(dt=0.3, end_time=1.7,
                                  track_times=("interval", interval))
                writes = []
                for step, time in enumerate(params.get_timerange(dt=0.1)):
                    log, index = params.get_hist_ind(step, time, local_dt=0.1)
                    if log:
                        writes.append((index, time))

                self.assertEqual(writes, list(enumerate(times)))
                np.testing.assert_array_equal(params.get_histrange(), times)

    def test_run_ends_before_next_recording_time(self):
        model = ExampleFunction(sp={"end_time": 1.5, "track_times": ("interval", 2)},
                                t={"dt": 0.5})

        result, history = nominal(model)

        np.testing.assert_array_equal(history["time"], [0.0])
        np.testing.assert_array_equal(history["s.x"], [0.0])
        self.assertEqual(result["tend.classify.xy"], 3.0)
