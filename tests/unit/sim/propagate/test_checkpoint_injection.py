#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Check pre-injection checkpoints and the continuing simulation.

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
from fmdtools.sim.propagate import Simulation, SimEvent
from fmdtools.sim.scenario import Injection, SingleFaultScenario


class TestCheckpointInjection(unittest.TestCase):
    def test_checkpoint_preserves_fault_history_and_classification(self):
        model = ExampleFunction(sp={"end_time": 4})
        scenario = SingleFaultScenario.from_fault((model.name, "low"), 2, mdl=model)
        expected = Simulation(mdl=model, scen=scenario)()
        result, history, copies = Simulation(
            mdl=model, scen=scenario, ctimes=[2]
        )(with_mdls=True)

        self.assertEqual(copies[2].t.time, 1.0)
        self.assertEqual(copies[2].s.x, 1.0)
        self.assertFalse(copies[2].m.any_faults())
        np.testing.assert_array_equal(history["s.x"], [0, 1, 20, 20, 20])
        np.testing.assert_array_equal(history["m.faults.low"], [0, 0, 1, 1, 1])
        self.assertEqual(result["tend.classify.xy"], 29.0)
        self.assertEqual((result, history), expected)

    def test_disturbance_precedes_behavior_and_result_collection(self):
        model = ExampleFunction()
        event = SimEvent(
            time=2.0,
            copy=True,
            injection=Injection(disturbances={"s.x": 10.0}),
            to_return=["s.x"],
        )
        event.run(model)
        self.assertEqual(event.mdl_copy.s.x, 1.0)
        self.assertEqual(model.t.time, 2.0)
        self.assertEqual(model.s.x, 11.0)
        self.assertEqual(event.result["s.x"], 11.0)

    def test_end_condition_before_checkpoint_prevents_injection(self):
        class StopAtOne(ExampleFunction):
            __slots__ = ()

            def reached_limit(self):
                return self.s.x >= 1

        model = StopAtOne(sp={"end_time": 4, "end_condition": "reached_limit"})
        event = SimEvent(
            time=2.0,
            copy=True,
            injection=Injection(faults={model.name: ["low"]}),
        )
        event.run(model)
        self.assertEqual(model.t.time, 1.0)
        self.assertFalse(model.m.any_faults())
        self.assertIsNone(event.mdl_copy)

    def test_direct_copy_still_stops_before_injection(self):
        model = ExampleFunction()
        checkpoint = model(time=2.0, faults=["low"], copy=True)
        for obj in (model, checkpoint):
            self.assertEqual(obj.t.time, 1.0)
            self.assertFalse(obj.m.any_faults())
