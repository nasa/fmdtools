#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Check that timed observations preserve the simulation stopping time.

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
from fmdtools.sim.propagate import nominal, sequence
from fmdtools.sim.scenario import SingleFaultScenario


class StopAtTwo(ExampleFunction):
    __slots__ = ()

    def reached_limit(self):
        return self.s.x >= 2


class TestStoppingTime(unittest.TestCase):
    def test_request_at_stop_preserves_history_and_classification(self):
        model = StopAtTwo(sp={"end_time": 6, "end_condition": "reached_limit"})
        reference, baseline = nominal(model)
        result, history = nominal(model, to_return={2.0: "s.x", "end": "classify"})

        np.testing.assert_array_equal(history["time"], [0, 1, 2])
        self.assertEqual(history, baseline)
        self.assertEqual(result["t2p0.s.x"], 2)
        self.assertEqual(result["tend.classify.xy"], 2)
        self.assertEqual(result["tend.classify.xy"], reference["tend.classify.xy"])

    def test_unreached_times_do_not_get_results(self):
        model = StopAtTwo(sp={"end_time": 6, "end_condition": "reached_limit"})
        result, history = nominal(
            model, to_return={1: "s.x", 4: "s.x", 5: "s.x", "end": "classify"}
        )

        self.assertEqual(dict(result), {"t1p0.s.x": 1, "tend.classify.xy": 2})
        np.testing.assert_array_equal(history["s.x"], [0, 1, 2])

    def test_checkpoint_and_result_use_opposite_sides_of_the_stopping_step(self):
        model = StopAtTwo(sp={"end_time": 6, "end_condition": "reached_limit"})
        result, history, copies = nominal(
            model,
            ctimes=[2, 4],
            with_mdls=True,
            to_return={2: "s.x", 4: "s.x", "end": "classify"},
        )

        self.assertEqual(set(copies), {2})
        self.assertEqual(copies[2].t.time, 1)
        self.assertEqual(copies[2].s.x, 1)
        self.assertEqual(dict(result), {"t2p0.s.x": 2, "tend.classify.xy": 2})
        np.testing.assert_array_equal(history["time"], [0, 1, 2])

    def test_staged_and_direct_runs_agree_across_the_nominal_stop(self):
        model = StopAtTwo(sp={"end_time": 6, "end_condition": "reached_limit"})
        for time in (2.0, 4.0):
            with self.subTest(time=time):
                scenario = SingleFaultScenario.from_fault(
                    (model.name, "low"), time, mdl=model
                )
                options = dict(scen=scenario, to_return={time: "s.x", "end": "classify"})
                direct = sequence(model, staged=False, **options)
                staged = sequence(model, staged=True, **options)
                self.assertEqual(staged, direct)
                np.testing.assert_array_equal(staged[1]["nominal.time"], [0, 1, 2])
                self.assertEqual(staged[0]["nominal.tend.classify.xy"], 2)

    def test_staged_fault_after_stop_does_not_require_a_late_checkpoint(self):
        model = StopAtTwo(sp={"end_time": 6, "end_condition": "reached_limit"})
        scenario = SingleFaultScenario.from_fault((model.name, "low"), 4.0, mdl=model)
        result, history = sequence(
            model, scen=scenario, staged=True, to_return={2: "s.x", "end": "classify"}
        )

        for name in ("nominal", scenario.name):
            np.testing.assert_array_equal(history[name + ".time"], [0, 1, 2])
            self.assertEqual(result[name + ".t2p0.s.x"], 2)
            self.assertEqual(result[name + ".tend.classify.xy"], 2)


if __name__ == "__main__":
    unittest.main()
