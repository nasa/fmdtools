#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tests for time containers and local timestep alignment.

Copyright © 2024, United States Government, as represented by the Administrator
of the National Aeronautics and Space Administration. All rights reserved.

The “Fault Model Design tools - fmdtools version 2” software is licensed
under the Apache License, Version 2.0 (the "License"); you may not use this
file except in compliance with the License. You may obtain a copy of the
License at http://www.apache.org/licenses/LICENSE-2.0.

Unless required by applicable law or agreed to in writing, software distributed
under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
"""

from decimal import Decimal
import unittest

import numpy as np

from fmdtools.define.block.function import ExampleFunction
from fmdtools.define.container.time import Time


class TestTime(unittest.TestCase):
    """Test Time behavior, including decimal local timestep alignment."""

    def test_compatible_local_steps_and_timer_increments(self):
        cases = [
            (1.0, 0.1), (0.3, 0.1), (0.1, 0.3), (1.0, 0.2),
            (0.03, 0.01), (0.01, 0.03), (0.001, 0.0001),
            (0.7, 0.1), (0.5, 0.5), (1.0, 0.5),
            (0.25, 0.5), (1.0, 2.0),
        ]
        for cast in (float, np.float64):
            for global_dt, local_dt in cases:
                with self.subTest(cast=cast.__name__, global_dt=global_dt, local_dt=local_dt):
                    larger, smaller = sorted(
                        (Decimal(str(global_dt)), Decimal(str(local_dt))),
                        reverse=True,
                    )
                    self.assertEqual(larger % smaller, 0)
                    step = cast(local_dt)

                    class LocalTime(Time):
                        timernames = ("sample",)

                    clock = LocalTime(dt=step, global_dt=cast(global_dt))

                    self.assertEqual(clock.dt, local_dt)
                    self.assertEqual(clock.timers["sample"].tstep, -local_dt)
                    clock.set_timestep(dt=step, global_dt=global_dt, use_global=True)
                    self.assertEqual(clock.dt, global_dt)
                    self.assertEqual(clock.timers["sample"].tstep, -global_dt)
                    clock.set_timestep(dt=step, global_dt=global_dt, use_global=False)
                    self.assertEqual(clock.dt, local_dt)
                    self.assertEqual(clock.timers["sample"].tstep, -local_dt)

    def test_incompatible_local_steps_still_raise(self):
        cases = [(1.0, 0.3), (0.3, 0.2), (0.2, 0.3), (0.1, 0.15)]
        for global_dt, local_dt in cases:
            with self.subTest(global_dt=global_dt, local_dt=local_dt):
                step = local_dt

                with self.assertRaisesRegex(Exception, "doesn't line up"):
                    Time(dt=step, global_dt=global_dt)

    def test_interval_history_counts_tracking_steps_instead_of_local_steps(self):
        class StopOnLocalStep(ExampleFunction):
            __slots__ = ()

            def reached_limit(self):
                return self.t.time >= self.p.z

        # Record every second 0.3 step, while executing at 0.1 intervals.
        for stop, times, states in (
            (0.5, [0.0], [0]),
            (0.6, [0.0, 0.6], [0, 6]),
            (0.7, [0.0, 0.6], [0, 6]),
            (1.2, [0.0, 0.6, 1.2], [0, 6, 12]),
        ):
            with self.subTest(stop=stop):
                model = StopOnLocalStep(
                    p={"z": stop},
                    sp={"dt": 0.3, "end_time": 1.8, "track_times": ("interval", 2),
                        "end_condition": "reached_limit"},
                    t={"dt": 0.1},
                )
                model(time="end", end_of_simulation=True)
                self.assertEqual(model.t.time, stop)
                np.testing.assert_array_equal(model.h["time"], times)
                np.testing.assert_array_equal(model.h["s.x"], states)

    def test_function_simulation_with_decimal_local_step(self):
        for local_dt in (0.1, 0.2, 0.01):
            with self.subTest(local_dt=local_dt):

                class LocalFunction(ExampleFunction):
                    default_t = {'dt': local_dt}

                local = LocalFunction("local", t={"dt": local_dt, "use_global": False})
                control = ExampleFunction("control", t={"dt": local_dt, "use_global": False})
                local(time=1.0, proptype="dynamic")
                control(time=1.0, proptype="dynamic")
                self.assertEqual(local.t.dt, local_dt)
                self.assertEqual(local.t.time, control.t.time)
                self.assertEqual(local.s.x, control.s.x)
                np.testing.assert_array_equal(local.h["s.x"], control.h["s.x"])
                np.testing.assert_array_equal(local.h["time"], control.h["time"])


if __name__ == "__main__":
    unittest.main()
