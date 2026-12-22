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

import json
import subprocess
import sys
import unittest
from pathlib import Path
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


class TestProcessFailures(unittest.TestCase):
    def test_invalid_input_never_launches_the_pump(self):
        with patch.object(subprocess, "run") as run:
            for dt, rate in ((0.0, 2.0), (1.0, float("inf")), (1.0, True)):
                with self.subTest(dt=dt, rate=rate), self.assertRaises(ValueError):
                    call_step(StepRequest(1.0, dt, 0.0, rate), process_step)
            run.assert_not_called()

    def test_standalone_pump_rejects_invalid_requests(self):
        script = Path(__file__).resolve().with_name("external_sim.py")
        for fields in (
            {"dt": -1},
            {"rate": True},
            {"value": "2"},
            {"time": 0},
            {"value": 1e308, "rate": 1e308},
        ):
            request = dict(time=1.0, dt=1.0, rate=2.0, value=0.0)
            request.update(fields)
            with self.subTest(fields=fields):
                completed = subprocess.run(
                    [sys.executable, "-I", str(script)],
                    input=json.dumps(request),
                    text=True,
                    capture_output=True,
                    timeout=10,
                )
                self.assertNotEqual(completed.returncode, 0)
                self.assertEqual(completed.stdout, "")

    def test_invalid_output_cannot_replace_the_previous_volume(self):
        model = ProcessPump()
        model(time=1.0)
        before = model.s.asdict()
        for output in (
            "",
            "error",
            "[]",
            "{}",
            '{"value": 1, "extra": 2}',
            '{"value": 1, "value": 2}',
            '{"value": true}',
            '{"value": "2"}',
            '{"value": NaN}',
            '{"value": 1e400}',
            '{"value": 1}{}',
        ):
            reply = subprocess.CompletedProcess([], 0, stdout=output)
            with (
                self.subTest(output=output),
                patch.object(subprocess, "run", return_value=reply) as run,
            ):
                with self.assertRaises(ValueError):
                    model.dynamic_behavior()
                run.assert_called_once()
                self.assertEqual(model.s.asdict(), before)
                self.assertFalse(model.m.any_faults())

    def test_exit_and_timeout_propagate_without_retry(self):
        model = ProcessPump()
        model(time=1.0)
        before = model.s.asdict()
        for error in (
            subprocess.CalledProcessError(2, "pump", stderr="bad request"),
            subprocess.TimeoutExpired("pump", 10),
        ):
            with (
                self.subTest(error=error),
                patch.object(subprocess, "run", side_effect=error) as run,
            ):
                with self.assertRaises(type(error)) as caught:
                    model.dynamic_behavior()
                self.assertIs(caught.exception, error)
                run.assert_called_once()
                self.assertTrue(run.call_args.kwargs["check"])
                self.assertGreater(run.call_args.kwargs["timeout"], 0)
                self.assertEqual(model.s.asdict(), before)
                self.assertFalse(model.m.any_faults())
