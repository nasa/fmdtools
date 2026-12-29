#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Check injections across a sequence of checkpointed events.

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
from unittest.mock import patch

import numpy as np

from fmdtools.define.block.function import ExampleFunction
from fmdtools.sim.propagate import Simulation
from fmdtools.sim.scenario import Scenario, Sequence, SingleFaultScenario


class TestCheckpointSequences(unittest.TestCase):
    def test_adjacent_checkpoints_with_mixed_injections(self):
        model = ExampleFunction(sp={"end_time": 4})
        sequence = Sequence(
            faultseq={2: {model.name: ["low"]}},
            disturbances={1: {"s.x": 7.0}, 2: {"s.y": 10.0}, 3: {"s.y": -1.0}},
        )
        scenario = Scenario(name="mixed", sequence=sequence)
        outputs = {2.0: ["s.x", "s.y", "classify"], "end": "classify"}
        expected = Simulation(mdl=model, scen=scenario, to_return=outputs)()
        result, history, copies = Simulation(
            mdl=model, scen=scenario, ctimes=[1, 2, 3], to_return=outputs
        )(with_mdls=True)

        self.assertEqual(copies[1].s.x, 0.0)
        self.assertEqual(copies[2].s.x, 8.0)
        self.assertFalse(copies[2].m.any_faults())
        self.assertEqual(copies[3].s.y, 13.0)
        self.assertTrue(copies[3].m.has_fault("low"))
        np.testing.assert_array_equal(history["s.x"], [0, 8, 20, 20, 20])
        np.testing.assert_array_equal(history["s.y"], [0, 0, 13, 2, 5])
        self.assertEqual(result["t2p0.classify.xy"], 33.0)
        self.assertEqual(result["tend.classify.xy"], 25.0)
        self.assertEqual((result, history), expected)

    def test_repeated_checkpoint_requests_inject_once(self):
        model = ExampleFunction(sp={"end_time": 1.0, "dt": 0.25}, t={"dt": 0.25})
        for time in (0.0, 0.5, 1.0):
            with self.subTest(time=time):
                scenario = SingleFaultScenario.from_fault((model.name, "low"), time,
                                                         mdl=model)
                expected = Simulation(mdl=model, scen=scenario)()
                # A second injection can be invisible in the set of active faults.
                with patch.object(ExampleFunction, "inject_faults", autospec=True,
                                  side_effect=ExampleFunction.inject_faults) as inject:
                    actual = Simulation(mdl=model, scen=scenario, ctimes=[time, time])()
                applied = [c.args[1] for c in inject.call_args_list if c.args[1]]
                self.assertEqual(applied, [{model.name: ["low"]}])
                self.assertEqual(actual, expected)
