#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Check fault and disturbance sequences that reach an end condition.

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


class StopOnLoss(ExampleFunction):
    __slots__ = ()

    def reached_limit(self):
        return self.s.x >= 10

    def classify(self, **kwargs):
        return {"loss": self.s.x, "duration": self.h["time"][-1]}


class TestSequenceTermination(unittest.TestCase):
    def test_fault_at_stop_can_end_only_the_faulty_run(self):
        model = StopOnLoss(sp={"end_time": 6, "end_condition": "reached_limit"})
        result, history = sequence(
            model,
            faultseq={2: {model.name: ["low"]}},
            to_return={2: "s.x", 4: "s.x", "end": "classify"},
            staged=False,
        )

        # The low fault sets x to 20. The nominal model keeps incrementing x.
        self.assertEqual(result["sequence.t2p0.s.x"], 20)
        self.assertNotIn("sequence.t4p0.s.x", result)
        self.assertEqual(result["sequence.tend.classify.duration"], 2)
        self.assertEqual(result["nominal.t4p0.s.x"], 4)
        self.assertEqual(result["nominal.tend.classify.duration"], 6)
        np.testing.assert_array_equal(history["sequence.time"], [0, 1, 2])
        np.testing.assert_array_equal(history["nominal.time"], np.arange(7))

    def test_later_injections_cannot_change_a_stopped_run(self):
        model = StopOnLoss(sp={"end_time": 6, "end_condition": "reached_limit"})
        result, history = sequence(
            model,
            disturbances={2: {"s.x": 10}, 3: {"s.x": 0}},
            faultseq={4: {model.name: ["low"]}},
            to_return={2: "s.x", 4: "s.x", "end": "classify"},
            include_nominal=False,
        )

        # At time 2 the disturbance sets x to 10 before the dynamic increment.
        np.testing.assert_array_equal(history["s.x"], [0, 1, 11])
        self.assertFalse(history["m.faults.low"].any())
        self.assertEqual(result["t2p0.s.x"], 11)
        self.assertNotIn("t4p0.s.x", result)
        self.assertEqual(result["tend.classify.loss"], 11)
        self.assertEqual(result["tend.classify.duration"], 2)


if __name__ == "__main__":
    unittest.main()
