"""
Run each reservoir update in a separate Python process.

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
from dataclasses import asdict
from pathlib import Path

from .external_sim import StepRequest, StepResult, read_message
from .model_main import CoupledFunction


def process_step(request: StepRequest) -> StepResult:
    """Send a validated snapshot to the pump and read its proposed volume."""
    script = Path(__file__).resolve().with_name("external_sim.py")
    completed = subprocess.run(
        [sys.executable, "-I", str(script)],
        input=json.dumps(asdict(request), allow_nan=False),
        capture_output=True,
        encoding="utf-8",
        check=True,
        timeout=10,
    )
    return StepResult(**read_message(completed.stdout, {"value"}))


class ProcessPump(CoupledFunction):
    """Keep time, faults and reservoir state in fmdtools between calls."""

    external_step = staticmethod(process_step)


if __name__ == "__main__":
    from fmdtools.sim import propagate

    _, history = propagate.nominal(ProcessPump())
    print(history["s.value"])
