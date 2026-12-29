#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Check initial, fractional and final stopping times.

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

from fmdtools.define.base import t_key
from fmdtools.define.block.function import ExampleFunction
from fmdtools.sim.propagate import nominal


class StopOnStep(ExampleFunction):
    __slots__ = ("checks",)

    def init_block(self, **kwargs):
        self.checks = []

    def at_limit(self):
        self.checks.append(self.t.time)
        return self.t.time == self.p.x


class TestStopBoundaries(unittest.TestCase):
    def test_observations_do_not_repeat_the_end_condition(self):
        for stop in (0.0, 0.3, 0.6):
            with self.subTest(stop=stop):
                model = StopOnStep(
                    p={"x": stop},
                    sp={"end_time": 0.6, "dt": 0.1, "end_condition": "at_limit"},
                    t={"dt": 0.1},
                )
                result, history = nominal(
                    model, protect=False, to_return={stop: "t.time", "end": "t.time"}
                )

                expected = np.arange(round(stop * 10) + 1) / 10
                np.testing.assert_array_equal(model.checks, expected)
                np.testing.assert_array_equal(history["time"], expected)
                self.assertEqual(result["tend.t.time"], stop)
                self.assertEqual(result[t_key(stop) + ".t.time"], stop)

    def test_timed_result_without_end_request_still_trims_history(self):
        model = StopOnStep(
            p={"x": 1.0}, sp={"end_time": 4, "end_condition": "at_limit"}
        )
        result, history = nominal(model, to_return={1: "s.x"})

        self.assertEqual(dict(result), {"t1p0.s.x": 1})
        np.testing.assert_array_equal(history["time"], [0, 1])


if __name__ == "__main__":
    unittest.main()
