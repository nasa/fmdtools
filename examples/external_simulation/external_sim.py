"""
Standalone reservoir update used as a simple external calculation.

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
import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class StepRequest:
    """Owned scalar inputs for one update, with no live model references.

    time is the update's end time in seconds, dt its positive duration in
    seconds, value the preceding accumulated quantity, and rate its change
    per second. The caller supplies any fault/noise effects in rate.
    """

    time: float
    dt: float
    value: float
    rate: float


@dataclass(frozen=True)
class StepResult:
    """The proposed accumulated value after one update."""

    value: float


def reference_step(request: StepRequest) -> StepResult:
    """Return value + rate * dt without changing inputs or retaining state."""
    return StepResult(request.value + request.rate * request.dt)


def read_message(text, fields):
    """Read one flat JSON object, rejecting duplicate or unexpected fields."""

    def unique_fields(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError("Duplicate pump field")
        return values

    # Use floats for integer tokens too, so both use the same range check.
    data = json.loads(text, object_pairs_hook=unique_fields, parse_int=float)
    if not isinstance(data, dict) or data.keys() != fields:
        raise ValueError(f"Expected pump fields {sorted(fields)}")
    for name, value in data.items():
        if not isinstance(value, float) or not math.isfinite(value):
            raise ValueError(f"Expected a finite number for {name}")
    return data


if __name__ == "__main__":
    import sys

    message = read_message(sys.stdin.read(), {"time", "dt", "value", "rate"})
    request = StepRequest(**message)
    if request.dt <= 0 or request.time < request.dt:
        raise ValueError("Require time >= dt > 0")
    # Serialize before writing so an overflowing update produces no partial reply.
    print(json.dumps(asdict(reference_step(request)), allow_nan=False))
