#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Save the inputs for a stochastic pump experiment and replay one replicate.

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
import platform
from pathlib import Path

import numpy as np

import fmdtools
from fmdtools.sim import propagate
from fmdtools.sim.sample import ParameterDomain, ParameterSample
from fmdtools.sim.scenario import ParameterScenario
from fmdtools_examples.water_pump.model_stochastic import Pump, PumpParam


def run_experiment(directory, seed_comb="shared", seed=42):
    """Save pump outputs and inputs together in a new directory.

    Use an integer seed or None to draw fresh entropy for this run.
    """
    if seed_comb not in ("shared", "independent"):
        raise ValueError("Expected 'shared' or 'independent'")

    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    model = Pump(sp={"run_stochastic": True})
    domain = ParameterDomain(PumpParam)
    domain.add_variable("delay")
    sample = ParameterSample(domain, seed=seed)
    sample.add_variable_replicates([[1], [10]], replicates=2, seed_comb=seed_comb)

    # The scenario name is the prefix used in the result and history files.
    manifest = {
        "model": f"{Pump.__module__}.{Pump.__name__}",
        "parameters": model.p.asdict(jsonable=True),
        "simulation": model.sp.asdict(jsonable=True),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "fmdtools": fmdtools.__version__},
        "sample_seed": int(sample.seedsequence.entropy),
        "seed_comb": seed_comb,
        "scenarios": {
            s.name: {"delay": s.p["delay"], "seed": int(s.r["seed"]), "weight": s.prob}
            for s in sample.scenarios()
        },
    }
    result, history = propagate.parameter_sample(model, sample, showprogress=False)
    directory.mkdir()
    result.save(str(directory / "result.json"))
    history.save(str(directory / "history.json"))
    with (directory / "inputs.json").open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)


def replay(directory, name):
    """Rerun one named replicate using the saved inputs alone."""
    with (Path(directory) / "inputs.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    row = manifest["scenarios"][name]
    model = Pump(p=manifest["parameters"], sp=manifest["simulation"])
    scenario = ParameterScenario(name=name, p={"delay": row["delay"]},
                                 r={"seed": row["seed"]}, prob=row["weight"])
    return propagate.Simulation(mdl=model, scen=scenario)()
