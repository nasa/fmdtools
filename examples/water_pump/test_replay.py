#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Check the stochastic pump example against a saved replicate.

Copyright © 2024, United States Government, as represented by the Administrator
of the National Aeronautics and Space Administration. All rights reserved.

The “"Fault Model Design tools - fmdtools version 2"” software is licensed
under the Apache License, Version 2.0 (the "License"); you may not use this
file except in compliance with the License. You may obtain a copy of the
License at http://www.apache.org/licenses/LICENSE-2.0.

Unless required by applicable law or agreed to in writing, software distributed
under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fmdtools.analyze.history import History
from fmdtools.analyze.result import Result
from fmdtools_examples.water_pump.script_replay import replay, run_experiment


class TestPumpReplay(unittest.TestCase):

    def test_replay_from_inputs_alone(self):
        for mode in ("shared", "independent"):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                directory = Path(tmp) / mode
                run_experiment(directory, seed_comb=mode, seed=0)
                with (directory / "inputs.json").open(encoding="utf-8") as stream:
                    inputs = json.load(stream)
                rows = inputs["scenarios"]
                self.assertEqual(inputs["sample_seed"], 0)
                self.assertEqual(inputs["seed_comb"], mode)
                self.assertEqual(len(rows), 4)
                self.assertEqual([row["weight"] for row in rows.values()], [0.25] * 4)
                paired = rows["rep0_var_0"]["seed"] == rows["rep0_var_2"]["seed"]
                self.assertEqual(paired, mode == "shared")
                self.assertTrue(inputs["simulation"]["run_stochastic"])
                self.assertIn(["on", 5, 49], inputs["simulation"]["phases"])

                result = Result.load(str(directory / "result.json"))
                history = History.load(str(directory / "history.json"))
                (directory / "result.json").unlink()
                (directory / "history.json").unlink()
                # Check both delays so the pump's default delay cannot mask an error.
                for name in rows:
                    actual, trace = replay(directory, name)
                    self.assertEqual(dict(actual), dict(result.get(name)))
                    expected = history.get(name)
                    self.assertEqual(trace.keys(), expected.keys())
                    for key in trace:
                        np.testing.assert_array_equal(trace[key], expected[key],
                                                      err_msg=key)

    def test_unknown_seed_policy(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "independent"):
                run_experiment(Path(tmp) / "run", seed_comb="independant")

    def test_refuse_to_replace_a_run(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                run_experiment(tmp)
            self.assertEqual(list(Path(tmp).iterdir()), [])
