"""
Estimate lost delivery when the external reservoir pump stops.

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

from fmdtools.analyze.tabulate import FMEA

from .model_process import ProcessPump
from .pump_scenarios import sample_pump_stops


def pump_stop_fmea(sample, results):
    """Return the expected litres lost per run for each stop time.

    Compare each stopped pump with its nominal run under the same inputs.
    Keep the original terminal results available for other analyses.
    """
    nominal = results["nominal.tend.classify.value"]
    losses = {}
    for scenario in sample.scenarios():
        prefix = scenario.name + ".tend.classify."
        losses[prefix + "shortfall"] = nominal - results[prefix + "value"]

    return FMEA(
        results,
        sample,
        add_res=losses,
        group_by=("fault", "time"),
        expected_metric="shortfall",
        rates="scenario_rate",
        round_value=False,
    )


if __name__ == "__main__":
    sample, results, _ = sample_pump_stops(ProcessPump())
    table = pump_stop_fmea(sample, results).as_table(sort=False)
    print(table)
    print(f"Expected shortfall: {table['expected_shortfall'].sum():.3f} litres per run")
