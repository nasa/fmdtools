#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Check the satellite classifier across repeated observing conditions.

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

import importlib.util
import unittest
from unittest.mock import patch

from fmdtools_examples.planetary_observation.model_classifier import (
    ClassifyingSatellite,
)
from fmdtools_examples.planetary_observation.script_classification import (
    CLASSIFICATION_METRICS,
    compare_image_noise,
    run_classification_analysis,
    run_classification_trials,
)
from fmdtools.sim import propagate

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("sklearn"), "requires fmdtools[examples]")
class TestClassificationTrials(unittest.TestCase):
    def test_trials_match_independent_runs_and_average_each_scenario(self):
        seeds = (0, 8, 31)
        params = {"noise_std": 0.25}
        trials = run_classification_trials(
            iter(seeds),
            params=params,
            times=iter((1, 3)),
            time_weights=iter((0.6, 0.4)),
        )
        self.assertEqual(trials.seeds, seeds)
        reference = []
        for seed in seeds:
            model = ClassifyingSatellite(
                p=params, r={"seed": seed}, sp={"run_stochastic": True}
            )
            result, history = propagate.fault_sample(
                model,
                trials.sample,
                staged=False,
                include_nominal=True,
                showprogress=False,
            )
            reference.append(result)
            self.assertEqual(trials.results[f"seed_{seed}"], result)
            recorded = trials.histories[f"seed_{seed}"]
            self.assertEqual(set(recorded), set(history))
            for key, values in history.items():
                np.testing.assert_array_equal(recorded[key], values, err_msg=key)
        for key in reference[0]:
            self.assertAlmostEqual(
                trials.mean_result[key], np.mean([run[key] for run in reference])
            )
        self.assertEqual(params, {"noise_std": 0.25})
        self.assertFalse(
            np.array_equal(
                trials.histories["seed_0"]["nominal.fxns.schedule.r.s.noise"],
                trials.histories["seed_8"]["nominal.fxns.schedule.r.s.noise"],
            )
        )

    def test_repeating_the_reference_keeps_fault_mass_and_timing(self):
        trials = run_classification_trials(
            (np.int64(4), 0),
            stochastic=False,
            params={"bias": 0.0},
            time_weights=(0.6, 0.4),
        )
        # Both targets occur before minute 3. Only the early outage misses them.
        self.assertEqual(len(trials.sample.scenarios()), 8)
        self.assertAlmostEqual(sum(trials.fmea["sum_scenario_rate"].values()), 0.05)
        for group in (("capture", "failed"), ("process", "failed")):
            self.assertAlmostEqual(trials.fmea["average_missed_targets"][group], 1.2)
            self.assertAlmostEqual(trials.fmea["expected_missed_targets"][group], 0.012)
        self.assertAlmostEqual(
            sum(trials.fmea["expected_missed_targets"].values()), 0.024
        )

    def test_reordering_seeds_and_disabling_staging_preserve_results(self):
        first = run_classification_trials((0, 31))
        second = run_classification_trials((31, 0), staged=False)
        self.assertEqual(first.mean_result, second.mean_result)
        self.assertEqual(first.fmea.data, second.fmea.data)
        for seed in first.seeds:
            result, history, sample, _ = run_classification_analysis(
                seed=seed, stochastic=True
            )
            self.assertEqual(first.results[f"seed_{seed}"], result)
            self.assertEqual(first.histories[f"seed_{seed}"], history)
            self.assertEqual(sample.scen_names(), first.sample.scen_names())

    def test_noise_sweep_pairs_images_and_isolates_bias(self):
        table = compare_image_noise(iter((0, 31)), iter((0.0, 0.25)), bias=0.4)
        self.assertTrue(table.index.is_unique)
        self.assertEqual(len(table), 8)
        self.assertTrue((table["target_opportunities"] == 2).all())
        for seed in (0, 31):
            self.assertEqual(table.loc[(0.0, seed, False), "missed_targets"], 0)
            self.assertEqual(table.loc[(0.0, seed, True), "missed_targets"], 2)
            result, _, sample, _ = run_classification_analysis(
                seed=seed,
                stochastic=True,
                params=dict(
                    noise_std=0.25,
                    bias=0.4,
                    obscuration_prob=0.0,
                    contact_loss_prob=0.0,
                ),
            )
            early = next(
                s.name
                for s in sample.scenarios()
                if s.fault == "biased" and s.time == 1
            )
            for biased, name in ((False, "nominal"), (True, early)):
                for field in table:
                    self.assertEqual(
                        table.loc[(0.25, seed, biased), field],
                        result[f"{name}.tend.classify.{field}"],
                    )

    def test_zero_bias_preserves_every_noisy_decision_count(self):
        table = compare_image_noise((1, 5, 8), (0.3,), bias=0.0)
        self.assertTrue(
            table.xs(True, level="biased").equals(table.xs(False, level="biased"))
        )
        for levels in ((), (0, 0), (-0.1,), (float("nan"),), (float("inf"),), (True,)):
            with self.subTest(levels=levels), self.assertRaises(ValueError):
                compare_image_noise((0,), levels)

    def test_pairing_uses_the_same_pass_for_each_fault(self):
        trials = run_classification_trials((0, 1, 31), params={"noise_std": 0.25})
        pairs = trials.paired_counts()
        self.assertEqual(len(pairs), 3 * 8)
        self.assertGreater(pairs["nominal"].nunique(), 1)
        for (seed, name), row in pairs.iterrows():
            run = trials.results[f"seed_{seed}"]
            self.assertEqual(row.nominal, run["nominal.tend.classify.missed_targets"])
            self.assertEqual(row.faulty, run[name + ".tend.classify.missed_targets"])
            self.assertEqual(row.change, row.faulty - row.nominal)
        for scenario in trials.sample.scenarios():
            if scenario.obj == "downlink":
                self.assertTrue(
                    (pairs.xs(scenario.name, level="scenario").change == 0).all()
                )
        with self.assertRaises(ValueError):
            trials.paired_counts("unknown")

    def test_unavailable_images_are_not_counted_twice(self):
        trials = run_classification_trials((0, 1), params={"obscuration_prob": 1.0})
        pairs = trials.paired_counts()
        self.assertTrue((pairs.nominal == 2).all())
        self.assertTrue((pairs.change == 0).all())
        self.assertTrue((trials.paired_counts("unclassified").nominal == 4).all())

    def test_signed_change_retains_errors_prevented_by_an_outage(self):
        with patch(
            "fmdtools_examples.planetary_observation.model_classifier.predict_digit",
            return_value=1,
        ):
            trials = run_classification_trials((0,), stochastic=False)
        outage = next(
            s.name
            for s in trials.sample.scenarios()
            if s.obj == "process" and s.time == 1
        )
        self.assertEqual(
            trials.paired_counts("classification_errors").loc[(0, outage), "change"], -4
        )
        self.assertEqual(
            trials.paired_counts("unclassified").loc[(0, outage), "change"], 4
        )
        self.assertEqual(trials.paired_counts().loc[(0, outage), "change"], 0)

    def test_sampling_error_combines_injection_times_within_each_seed(self):
        # With no sensor noise these seeds obscure both targets or neither.
        trials = run_classification_trials(
            (1, 2), params={"obscuration_prob": 0.5, "noise_std": 0.0, "bias": 0.0}
        )
        table = trials.fmea_with_uncertainty()
        # Camera failure costs 2 in both obscured scenarios and 2 or 0 in
        # clear ones. Weighted totals are .02 and .005. Paired changes are
        # 0 and .005. For two observations the SEM is half their distance.
        camera = table.loc[("capture", "failed")]
        self.assertAlmostEqual(camera.expected_missed_targets, 0.0125)
        self.assertAlmostEqual(camera.expected_missed_targets_se, 0.0075)
        self.assertAlmostEqual(camera.expected_delta_missed_targets, 0.0025)
        self.assertAlmostEqual(camera.expected_delta_missed_targets_se, 0.0025)
        link = table.loc[("downlink", "failed")]
        self.assertAlmostEqual(link.expected_missed_targets_se, 0.01)
        self.assertEqual(link.expected_delta_missed_targets, 0.0)
        self.assertEqual(link.expected_delta_missed_targets_se, 0.0)

    def test_fmea_errors_match_independent_rate_sums(self):
        trials = run_classification_trials(
            (8, 0, 1),
            times=(3, 1, 5),
            time_weights=(0.6, 0.4, 0.0),
            params={"noise_std": 0.3},
        )
        for metric in CLASSIFICATION_METRICS:
            table = trials.fmea_with_uncertainty(metric)
            for group, row in table.iterrows():
                scenarios = [
                    sc
                    for sc in trials.sample.scenarios()
                    if (sc.obj, sc.fault) == group
                ]
                raw, changes = [], []
                for result in trials.results.values():
                    suffix = ".tend.classify." + metric
                    baseline = result["nominal" + suffix]
                    raw.append(
                        sum(sc.rate * result[sc.name + suffix] for sc in scenarios)
                    )
                    changes.append(
                        sum(
                            sc.rate * (result[sc.name + suffix] - baseline)
                            for sc in scenarios
                        )
                    )
                for prefix, values in (
                    ("expected_", raw),
                    ("expected_delta_", changes),
                ):
                    self.assertAlmostEqual(row[prefix + metric], np.mean(values))
                    self.assertAlmostEqual(
                        row[prefix + metric + "_se"],
                        np.std(values, ddof=1) / np.sqrt(len(values)),
                    )
        self.assertNotIn("expected_missed_targets_se", trials.fmea)

    def test_sampling_error_requires_multiple_seeds(self):
        one = run_classification_trials((0,)).fmea_with_uncertainty()
        self.assertTrue(one.filter(regex="_se$").isna().all().all())
        repeat = run_classification_trials(
            (0, 1), stochastic=False
        ).fmea_with_uncertainty()
        self.assertTrue((repeat.filter(regex="_se$") == 0.0).all().all())

    def test_invalid_trials_fail_before_simulation(self):
        with patch.object(propagate, "fault_sample") as simulate:
            for seeds in ((), (-1,), (1, 1), (True,), (1.5,), ("2",)):
                with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                    run_classification_trials(seeds)
            with self.assertRaises(ValueError):
                run_classification_trials((0, 1), time_weights=(0.1, 0.2))
            simulate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
