#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run image-classification fault scenarios and a native FMEA for the satellite.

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

import math
from dataclasses import dataclass
from numbers import Real

from fmdtools_examples.planetary_observation.model_classifier import (
    ClassifyingSatellite,
)
from fmdtools_examples.planetary_observation.script_risk_analysis import (
    make_fault_sample,
    validate_seeds,
)
from fmdtools.analyze.history import History
from fmdtools.analyze.result import Result
from fmdtools.analyze.tabulate import FMEA
from fmdtools.sim import propagate
from fmdtools.sim.sample import FaultSample

import pandas as pd

CLASSIFICATION_METRICS = [
    "missed_targets",
    "false_positives",
    "classification_errors",
    "unclassified",
]


def run_classification_analysis(
    *,
    seed=0,
    stochastic=False,
    staged=True,
    params=None,
    times=(1, 3),
    time_weights=(0.25, 0.75),
):
    """Return (result, history, sample, fmea) for one paired disturbance realization.

    Parameters follow run_risk_analysis, with one nonnegative integer seed.
    ImageMissionParam accepts held-out image indices and target digit classes.
    The average columns condition on injection time; expected columns apply
    the synthetic fault rates exactly once. Nominal outputs remain separate.
    A noisy single-seed result is one realization, not a Monte Carlo estimate.
    Detection counts describe selection, not the identity of downlinked data.
    """
    trials = run_classification_trials(
        (seed,),
        stochastic=stochastic,
        staged=staged,
        params=params,
        times=times,
        time_weights=time_weights,
    )
    key = f"seed_{trials.seeds[0]}"
    return trials.results[key], trials.histories[key], trials.sample, trials.fmea


@dataclass
class ClassificationAnalysis:
    """Classification counts and histories by seed, with a common fault sample.

    Each seed_<integer> contains the nominal run and all fault scenarios.
    mean_result includes the nominal counts. Only faults enter the FMEA.
    """

    seeds: tuple
    sample: FaultSample
    results: Result
    histories: History
    mean_result: Result
    fmea: FMEA

    def paired_counts(self, metric="missed_targets"):
        """Compare each fault to its own no-fault pass before applying rates.

        Each row contains counts, indexed by disturbance seed and scenario.
        A negative change means the fault reduced this count. For example, a
        failed processor makes no incorrect predictions because it makes no
        predictions at all. Check unclassified observations alongside errors.
        """
        if metric not in CLASSIFICATION_METRICS:
            raise ValueError(f"Unknown classification metric: {metric}")
        suffix = f".tend.classify.{metric}"
        rows = []
        for seed in self.seeds:
            result = self.results[f"seed_{seed}"]
            baseline = result["nominal" + suffix]
            for name in self.sample.scen_names():
                count = result[name + suffix]
                rows.append((seed, name, baseline, count, count - baseline))
        return pd.DataFrame(
            rows, columns=["seed", "scenario", "nominal", "faulty", "change"]
        ).set_index(["seed", "scenario"])

    def fmea_with_uncertainty(self, metric="missed_targets"):
        """Add Monte Carlo standard errors and paired changes to a metric's FMEA.

        Each seed contributes one rate-weighted count per fault, summing
        across injection times before estimating sampling variability. The
        paired change subtracts the same seed's no-fault count at each time.
        These are contributions per simulated pass under the assumed rates.
        The standard errors measure variation across independent seeds only.
        With a single seed they are undefined (NaN).
        """
        pairs = self.paired_counts(metric)
        expected = "expected_" + metric
        delta = "expected_delta_" + metric
        table = self.fmea.as_table(sort=False)[
            ["sum_scenario_rate", "average_" + metric, expected]
        ].copy()
        rates = self.sample.get_scen_values("rate")
        for group, names in self.sample.get_scen_groups("obj", "fault").items():
            # A scenario rate already includes the injection-time weight.
            rows = pairs.loc[pairs.index.isin(names, level="scenario")]
            weights = [rates[name] for name in rows.index.get_level_values("scenario")]
            weighted = rows[["faulty", "change"]].mul(weights, axis=0)
            per_seed = weighted.groupby(level="seed").sum()
            table.loc[group, expected + "_se"] = per_seed["faulty"].sem()
            table.loc[group, delta] = per_seed["change"].mean()
            table.loc[group, delta + "_se"] = per_seed["change"].sem()
        return table.sort_index()


def run_classification_trials(
    seeds,
    *,
    stochastic=True,
    staged=True,
    params=None,
    times=(1, 3),
    time_weights=(0.25, 0.75),
):
    """Estimate onboard detection counts over equally weighted disturbance seeds.

    For example, run_classification_trials(range(32)) repeats the same images
    under 32 sets of observing conditions. Within a seed the no-fault run and
    each fault see the same random draws. Seeds must be distinct nonnegative
    integers. Set stochastic=False to reproduce the deterministic reference.

    The classification counts describe onboard selection. They cannot identify
    which images reached the ground. Each FMEA row averages over seeds before
    applying injection-time weights and the assumed fault rate.
    """
    seeds = validate_seeds(seeds)
    times, time_weights = tuple(times), tuple(time_weights)
    template = ClassifyingSatellite(
        p={} if params is None else params,
        r={"seed": seeds[0]},
        sp={"run_stochastic": stochastic},
    )
    sample = make_fault_sample(template, times, time_weights)
    results, histories = Result(), History()
    for seed in seeds:
        model = template.new(r={"seed": seed})
        result, history = propagate.fault_sample(
            model, sample, staged=staged, include_nominal=True, showprogress=False
        )
        results[f"seed_{seed}"] = result
        histories[f"seed_{seed}"] = history

    mean_result = results.get_expected(round_value=False)
    time_mass = dict(zip(times, time_weights))
    table = FMEA(
        mean_result,
        sample,
        sum_metric="scenario_rate",
        average_metric=CLASSIFICATION_METRICS,
        expected_metric=CLASSIFICATION_METRICS,
        weights={
            scenario.name: time_mass[scenario.time] for scenario in sample.scenarios()
        },
        rates="scenario_rate",
        round_value=False,
    )
    return ClassificationAnalysis(seeds, sample, results, histories, mean_result, table)


def compare_image_noise(seeds, noise_levels=(0.0, 0.1, 0.25), *, bias=0.4):
    """Compare detection with and without a persistent brightness bias.

    Each pass uses the same four images. Gaussian noise shifts all pixels in
    one image together. The bias starts at minute 1 and the camera clips the
    resulting values to [0, 1]. Disable obscuration and contact loss to
    isolate changes in the classifier. Each row reports counts for one pass,
    without fault-rate weighting.
    """
    seeds = validate_seeds(seeds)
    levels = tuple(noise_levels)
    if (
        not levels
        or any(
            isinstance(level, bool)
            or not isinstance(level, Real)
            or not math.isfinite(level)
            or level < 0
            for level in levels
        )
        or len(set(levels)) != len(levels)
    ):
        raise ValueError("Provide distinct finite nonnegative noise levels")
    rows = []
    for level in levels:
        params = dict(
            noise_std=level, bias=bias, obscuration_prob=0.0, contact_loss_prob=0.0
        )
        for seed in seeds:
            model = ClassifyingSatellite(
                p=params, r={"seed": seed}, sp={"run_stochastic": True}
            )
            result, _ = propagate.one_fault(model, "capture", "biased", time=1)
            for biased, run in (
                (False, result.get("nominal")),
                (True, result.get_faulty()),
            ):
                counts = run.get("tend.classify")
                rows.append(
                    dict(
                        noise_std=level,
                        seed=seed,
                        biased=biased,
                        target_opportunities=counts["target_opportunities"],
                        missed_targets=counts["missed_targets"],
                        false_positives=counts["false_positives"],
                        classification_errors=counts["classification_errors"],
                    )
                )
    return pd.DataFrame(rows).set_index(["noise_std", "seed", "biased"])


if __name__ == "__main__":
    result, history, sample, table = run_classification_analysis()
    print("No-fault classification counts:")
    print(result.get("nominal"))
    print("Synthetic single-fault contributions:")
    print(table.as_table(sort_by="expected_missed_targets"))
