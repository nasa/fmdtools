#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Compare continuing and replayed simulations at injection checkpoints.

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

from fmdtools.define.architecture.function import ExFxnArch
from fmdtools.define.block.function import ExampleFunction
from fmdtools.define.container.rand import ExampleRand
from fmdtools.sim.propagate import Simulation
from fmdtools.sim.scenario import JointFaultScenario, SingleFaultScenario


class NoisyFunction(ExampleFunction):
    """Add one random draw to the output on each dynamic step."""

    __slots__ = ()
    container_r = ExampleRand

    def dynamic_behavior(self):
        super().dynamic_behavior()
        self.r.set_rand_state("noise", "normal", 0.0, 1.0)
        self.s.y += self.r.s.noise


class TestCheckpointReplay(unittest.TestCase):
    def test_joint_fault_checkpoint_can_branch_to_nominal_or_faulty_run(self):
        model = ExFxnArch(sp={"end_time": 4})
        faults = (("ex_fxn", "low"), ("ex_fxn2", "short"))
        scenario = JointFaultScenario.from_faults(faults, 2.0, mdl=model)
        expected = Simulation(mdl=model, scen=scenario)()
        result, history, copies = Simulation(
            mdl=model, scen=scenario, ctimes=[2]
        )(with_mdls=True)

        checkpoint = copies[2]
        replay = Simulation(mdl=checkpoint, scen=scenario, copy=True)()
        nominal = Simulation(mdl=checkpoint, copy=True)()
        self.assertEqual(replay, expected)
        self.assertEqual(nominal, Simulation(mdl=model)())
        self.assertEqual(checkpoint.t.time, 1.0)
        for name, fault in faults:
            self.assertFalse(checkpoint.fxns[name].m.any_faults())
            np.testing.assert_array_equal(
                history[f"fxns.{name}.m.faults.{fault}"], [0, 0, 1, 1, 1]
            )
        self.assertEqual((result, history), replay)

    def test_seeded_replay_preserves_random_draws_and_fault_effects(self):
        model = NoisyFunction(sp={"end_time": 4, "run_stochastic": True}, r={"seed": 37})
        scenario = SingleFaultScenario.from_fault((model.name, "low"), 2, mdl=model)
        expected = Simulation(mdl=model, scen=scenario)()
        result, history, copies = Simulation(
            mdl=model, scen=scenario, ctimes=[2]
        )(with_mdls=True)
        replay = Simulation(mdl=copies[2], scen=scenario, copy=True)()

        noise = history["r.s.noise"]
        self.assertGreater(np.ptp(noise[1:]), 0.0)
        np.testing.assert_array_equal(noise, replay[1]["r.s.noise"])
        self.assertEqual(replay, expected)
        self.assertEqual((result, history), replay)
