"""
Verify that the pump process carries no state across steps or scenarios.

Copyright © 2024, United States Government, as represented by the Administrator
of the National Aeronautics and Space Administration. All rights reserved.

The "Fault Model Design tools - fmdtools version 2" software is licensed
under the Apache License, Version 2.0 (the "License"); you may not use this
file except in compliance with the License. You may obtain a copy of the
License at http://www.apache.org/licenses/LICENSE-2.0.

Unless required by applicable law or agreed to in writing, software distributed
under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
"""

import pickle
import subprocess
import unittest

import numpy as np
from fmdtools_examples.external_simulation.adapter import call_step
from fmdtools_examples.external_simulation.external_sim import StepRequest
from fmdtools_examples.external_simulation.model_main import CoupledFunction
from fmdtools_examples.external_simulation.model_process import (
    ProcessPump,
    process_step,
)

from fmdtools.sim import propagate


class TestProcessLifecycle(unittest.TestCase):
    def test_copied_pumps_continue_from_their_own_volume(self):
        pump = ProcessPump()
        pump(time=1.0)
        for branch in (pump.copy(), pickle.loads(pickle.dumps(pump))):
            branch(time=2.0, faults=["stopped"])
            self.assertEqual(branch.s.value, 2.0)
            self.assertEqual(branch.s.calls, 2)
            self.assertEqual(pump.s.calls, 1)
            self.assertFalse(pump.m.any_faults())

        pump(time=3.0)
        self.assertEqual(pump.s.value, 6.0)
        fresh = pump.new()
        self.assertIsInstance(fresh, ProcessPump)
        self.assertEqual(fresh.s.calls, 0)
        self.assertEqual(fresh.s.value, 0.0)

    def test_seeded_reset_replays_the_in_process_history(self):
        options = {"r": {"seed": 31}, "sp": {"run_stochastic": True}}
        _, reference = propagate.nominal(CoupledFunction(**options))
        pump = ProcessPump(**options)
        for run in range(2):
            with self.subTest(run=run):
                pump(time=3.0)
                history = pump.h.flatten()
                for key in ("r.s.multiplier", "s.last_rate", "s.value", "s.calls"):
                    np.testing.assert_array_equal(history[key], reference[key])
                pump.reset()
                self.assertEqual(pump.s.calls, 0)
                self.assertEqual(pump.s.value, 0.0)

    def test_failed_calculation_does_not_affect_the_next_process(self):
        # Both inputs are finite, but the proposed volume overflows in the child.
        with self.assertRaises(subprocess.CalledProcessError) as failure:
            call_step(StepRequest(1.0, 1.0, 1e308, 1e308), process_step)
        self.assertEqual(failure.exception.stdout, "")
        result = call_step(StepRequest(2.0, 1.0, 5.0, 2.0), process_step)
        self.assertEqual(result.value, 7.0)
