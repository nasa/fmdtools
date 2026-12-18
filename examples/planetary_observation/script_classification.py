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

from dataclasses import dataclass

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


if __name__ == "__main__":
    result, history, sample, table = run_classification_analysis()
    print("No-fault classification counts:")
    print(result.get("nominal"))
    print("Synthetic single-fault contributions:")
    print(table.as_table(sort_by="expected_missed_targets"))
