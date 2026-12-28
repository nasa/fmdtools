#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Check that saving and loading results preserves distinct names.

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

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from fmdtools.analyze.history import History
from fmdtools.analyze.result import Result

# First scenario from fmdtools 1.3.0, example_pump/tutorial_endclasses.csv.
PUMP_CSV = """\
"('ImportEE no_v, t=27', 'rate')",\
"('ImportEE no_v, t=27', 'cost')",\
"('ImportEE no_v, t=27', 'expected cost')"
0.0003600000000000001,15174.999999999998,546300.0
"""


class TestResultKeys(unittest.TestCase):
    def test_literal_keys_round_trip(self):
        names = ("case.cost(USD)", "case.costUSD", "pump's", "pumps",
                 "flow, rate", "flow", "('pump', 'cost')", "pump")
        for cls in (Result, History):
            data = {key: float(i) if cls is Result else np.array([i, i + 1])
                    for i, key in enumerate(names, 1)}
            for ext in ("csv", "json", "npz"):
                with self.subTest(cls=cls, ext=ext), TemporaryDirectory() as tmp:
                    path = str(Path(tmp) / ("results." + ext))
                    cls(data).save(path)
                    loaded = cls.load(path).flatten()
                    self.assertEqual(set(loaded), set(data))
                    for key, value in data.items():
                        np.testing.assert_array_equal(loaded[key], value)

    def test_individual_results_keep_scenario_and_metric_names(self):
        for ext in ("csv", "json", "npz"):
            with self.subTest(ext=ext), TemporaryDirectory() as tmp:
                folder = Path(tmp) / "runs"
                path = str(folder) + "." + ext
                Result({"cost(USD)": 10.0}).save(path, result_id="pump's (A), run 1")
                Result({"cost(USD)": 40.0}).save(path, result_id="pumps A")
                loaded = Result.load_folder(str(folder), ext)
                self.assertEqual(dict(loaded), {
                    "pump's (A), run 1.cost(USD)": 10.0,
                    "pumps A.cost(USD)": 40.0,
                })

    def test_tuple_headers_are_literal_by_default(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pump.csv"
            path.write_text(PUMP_CSV, encoding="utf8")
            loaded = Result.load(str(path))
            self.assertEqual(set(loaded), {
                "('ImportEE no_v, t=27', 'rate')",
                "('ImportEE no_v, t=27', 'cost')",
                "('ImportEE no_v, t=27', 'expected cost')",
            })
