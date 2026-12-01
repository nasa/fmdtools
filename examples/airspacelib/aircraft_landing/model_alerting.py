# -*- coding: utf-8 -*-
"""
Model of alerting system.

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


from fmdtools.define.flow.base import Flow
from fmdtools.define.block.function import Function
from fmdtools.define.container.state import State
from fmdtools.define.container.mode import Mode

from fmdtools_examples.airspacelib.aircraft_landing.model_environment import AirportEnvironment


class AlertState(State):
    obstacle_present: bool = False


class ControlMode(Mode):
    """Modes of the control system."""

    fault_positive = ()
    fault_negative = ()


class Alert(Flow):
    container_s = AlertState


class AlertPilot(Function):
    container_m = ControlMode
    flow_alert = Alert
    flow_environment = AirportEnvironment

    def dynamic_behavior(self):
        if self.m.has_fault("positive"):
            obstacle_present = True
        elif self.m.has_fault("negative"):
            obstacle_present = False
        else:
            obstacle_present, dist = self.environment.ga.obstacle_on_way()
        self.alert.s.obstacle_present = obstacle_present


if __name__ == "__main__":
    ap = AlertPilot()
    ap()
    ap(faults="positive")

    ap2 = AlertPilot(environment={'ga': {'p': {'obstacle': True}}})
    ap2()
    ap2(faults="negative")