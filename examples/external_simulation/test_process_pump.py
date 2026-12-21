"""
Check the separate pump process against known reservoir volumes.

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

import subprocess
import unittest
from unittest.mock import patch

import numpy as np
from fmdtools_examples.external_simulation.adapter import call_step
from fmdtools_examples.external_simulation.external_sim import StepRequest, StepResult
from fmdtools_examples.external_simulation.model_process import (
    ProcessPump,
    process_step,
)

from fmdtools.sim import propagate


class TestProcessPump(unittest.TestCase):
    def test_reverse_flow_over_half_a_second(self):
        request = StepRequest(time=3.0, dt=0.5, value=5.0, rate=-2.0)
        self.assertEqual(call_step(request, process_step), StepResult(4.0))

    def test_one_process_per_update(self):
        with patch.object(subprocess, "run", wraps=subprocess.run) as run:
            result, history = propagate.nominal(ProcessPump())

        self.assertEqual(run.call_count, 3)
        np.testing.assert_array_equal(history["s.value"], [0.0, 2.0, 4.0, 6.0])
        np.testing.assert_array_equal(history["s.calls"], [0, 1, 2, 3])
        self.assertEqual(result["tend.classify.value"], 6.0)
