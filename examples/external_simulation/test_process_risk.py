"""
Check external pump stop histories and expected delivery losses.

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

import unittest

import numpy as np
from fmdtools_examples.external_simulation.model_process import ProcessPump
from fmdtools_examples.external_simulation.pump_scenarios import sample_pump_stops
from fmdtools_examples.external_simulation.script_process_risk import pump_stop_fmea


class TestProcessPumpRisk(unittest.TestCase):
    def test_stop_prevents_delivery_on_the_injection_step(self):
        sample, results, histories = sample_pump_stops(ProcessPump())
        original = dict(results)
        risk = pump_stop_fmea(sample, results)
        self.assertEqual(dict(results), original)
        self.assertEqual(results["nominal.tend.classify.value"], 6.0)
        self.assertEqual(
            {s.time: s.rate for s in sample.scenarios()}, {1.0: 0.0025, 2.0: 0.0075}
        )
        volumes = {1.0: [0, 0, 0, 0], 2.0: [0, 2, 2, 2]}
        for scenario in sample.scenarios():
            with self.subTest(time=scenario.time):
                expected = volumes[scenario.time]
                trace = histories.get(scenario.name)
                np.testing.assert_array_equal(trace["s.value"], expected)
                np.testing.assert_array_equal(trace["s.calls"], [0, 1, 2, 3])
                self.assertEqual(
                    results[scenario.name + ".tend.classify.value"], expected[-1]
                )

        # A stop loses 6 or 4 litres, with probabilities 0.0025 and 0.0075 per run.
        self.assertAlmostEqual(risk["expected_shortfall"][("stopped", 1.0)], 0.015)
        self.assertAlmostEqual(risk["expected_shortfall"][("stopped", 2.0)], 0.030)
        self.assertAlmostEqual(risk.as_table()["expected_shortfall"].sum(), 0.045)

    def test_staging_preserves_paired_random_inputs_and_loss(self):
        model = ProcessPump(r={"seed": 31}, sp={"run_stochastic": True})
        draws = np.random.default_rng(31).uniform(0.9, 1.1, 4)
        # The first draw is at initialization. Only later draws deliver water.
        expected = 0.0025 * 2 * sum(draws[1:]) + 0.0075 * 2 * sum(draws[2:])
        for staged in (False, True):
            with self.subTest(staged=staged):
                sample, results, histories = sample_pump_stops(model, staged=staged)
                for name in ("nominal", *sample.scen_names()):
                    np.testing.assert_array_equal(
                        histories[name + ".r.s.multiplier"], draws
                    )
                table = pump_stop_fmea(sample, results).as_table()
                self.assertAlmostEqual(table["expected_shortfall"].sum(), expected)
