#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Check interval histories when only the faulty scenario stops early.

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
from fmdtools.sim.propagate import sequence


class StopAfterFault(ExampleFunction):
    __slots__ = ()

    def reached_limit(self):
        return self.m.any_faults() and self.t.time >= 3


class TestIntervalSequence(unittest.TestCase):
    def test_staged_and_direct_runs_trim_each_scenario_separately(self):
        model = StopAfterFault(
            sp={"end_time": 6, "end_condition": "reached_limit",
                "track_times": ("interval", 2)},
        )
        faults = {2: {model.name: ["low"]}}
        direct = sequence(model, faultseq=faults, staged=False)
        staged = sequence(model, faultseq=faults, staged=True)

        self.assertEqual(staged, direct)
        result, history = staged
        np.testing.assert_array_equal(history["nominal.time"], [0, 2, 4, 6])
        np.testing.assert_array_equal(history["nominal.s.x"], [0, 2, 4, 6])
        np.testing.assert_array_equal(history["sequence.time"], [0, 2])
        np.testing.assert_array_equal(history["sequence.m.faults.low"], [False, True])
        # The fault sets x to 20 and adds 3 to y at both time 2 and time 3.
        np.testing.assert_array_equal(history["sequence.s.y"], [0, 3])
        self.assertEqual(result["sequence.tend.classify.xy"], 26)
        self.assertEqual(result["nominal.tend.classify.xy"], 6)


if __name__ == "__main__":
    unittest.main()
