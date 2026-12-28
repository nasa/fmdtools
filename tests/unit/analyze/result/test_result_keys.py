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

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from fmdtools.analyze.history import History
from fmdtools.analyze.result import Result, load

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


class TestLegacyTupleKeys(unittest.TestCase):
    def test_legacy_pump_metrics_keep_the_full_path(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pump.csv"
            path.write_text(PUMP_CSV, encoding="utf8")
            result = Result.load(str(path), legacy_tuple_keys=True)
            scenario = "ImportEE no_v, t=27"
            self.assertEqual(set(result), {scenario + ".rate", scenario + ".cost",
                                           scenario + ".expected cost"})
            self.assertAlmostEqual(result[scenario + ".rate"], 0.00036)
            self.assertAlmostEqual(result[scenario + ".cost"], 15175.0)
            self.assertAlmostEqual(result[scenario + ".expected cost"], 546300.0)

    def test_only_string_tuples_are_decoded(self):
        key = repr(("pump's (A), t=1", "flow", "rate"))
        data = {key: 1, "('cost',)": 2, "('cost')": 3, "('cost', 2)": 4,
                "('cost', broken)": 5, "pump": 6}
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "results.json")
            Result(data).save(path)
            expected = dict(data)
            expected["pump's (A), t=1.flow.rate"] = expected.pop(key)
            expected["cost"] = expected.pop("('cost',)")
            self.assertEqual(load(path, Rclass=dict, legacy_tuple_keys=True), expected)

    def test_mixed_keys_raise_in_either_order(self):
        for ext in ("csv", "json"):
            for names in (("('pump', 'cost')", "pump.cost"),
                          ("pump.cost", "('pump', 'cost')")):
                with self.subTest(ext=ext, names=names), TemporaryDirectory() as tmp:
                    path = Path(tmp) / ("results." + ext)
                    data = dict(zip(names, (10, 40)))
                    if ext == "json":
                        path.write_text(json.dumps(data), encoding="utf8")
                    else:
                        Result(data).save(str(path))
                    message = r"pump\.cost.*legacy_tuple_keys"
                    with self.assertRaisesRegex(ValueError, message):
                        Result.load(str(path), legacy_tuple_keys=True)
                    self.assertEqual(dict(Result.load(str(path))), data)

    def test_individual_history_decodes_only_the_metric_path(self):
        scenario = "('pump', 'run')"
        metric = "('flow', 'rate')"
        values = np.array([1.0, 3.0])
        for ext in ("csv", "json", "npz"):
            with self.subTest(ext=ext), TemporaryDirectory() as tmp:
                folder = Path(tmp) / "runs"
                History({metric: values}).save(str(folder) + "." + ext,
                                              result_id=scenario)
                hist = History.load_folder(str(folder), ext, legacy_tuple_keys=True)
                self.assertIsInstance(hist, History)
                key = scenario + "." + (metric if ext == "npz" else "flow.rate")
                self.assertEqual(set(hist), {key})
                np.testing.assert_array_equal(hist[key], values)

    def test_legacy_folder_rejects_overlapping_paths(self):
        for ext in ("csv", "json"):
            with self.subTest(ext=ext), TemporaryDirectory() as tmp:
                folder = Path(tmp) / "runs"
                path = str(folder) + "." + ext
                Result({"('flow', 'rate')": 10}).save(path, result_id="pump")
                (folder / ("pump." + ext)).rename(folder / ("old." + ext))
                Result({"flow.rate": 40}).save(path, result_id="pump")
                with self.assertRaisesRegex(ValueError, r"pump\.flow\.rate"):
                    Result.load_folder(str(folder), ext, legacy_tuple_keys=True)
                self.assertEqual(dict(Result.load_folder(str(folder), ext)), {
                    "pump.('flow', 'rate')": 10, "pump.flow.rate": 40,
                })
