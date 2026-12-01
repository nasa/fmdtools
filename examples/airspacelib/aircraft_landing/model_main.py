# -*- coding: utf-8 -*-
"""
Combined model of the aircraft landing at the airport.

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


from fmdtools.define.architecture.function import FunctionArchitecture
from fmdtools.define.container.parameter import Parameter
from fmdtools.sim import propagate


from fmdtools_examples.airspacelib.base.plane.control import ControlsFlow
from fmdtools_examples.airspacelib.base.common.position import Trajectory3
from fmdtools_examples.airspacelib.base.plane.aero import AircraftDOFs, AeroParameter

from fmdtools_examples.airspacelib.aircraft_landing.model_controlflight import ControlFlight, ControlParameter
from fmdtools_examples.airspacelib.aircraft_landing.model_aviate import Aviate
from fmdtools_examples.airspacelib.aircraft_landing.model_environment import AirportEnvironment, MoffettFieldParameter, ModifyEnvironment


class AircraftLandingParameter(Parameter):
    controls: ControlParameter = ControlParameter()
    aircraft: AeroParameter = AeroParameter()
    environment: MoffettFieldParameter = MoffettFieldParameter()
    


class AircraftLanding(FunctionArchitecture):
    container_p = AircraftLandingParameter
    default_sp = {'end_time': 100}
    default_t = {'force_locals': False}

    def init_architecture(self, **kwargs):
        self.add_flow('environment', AirportEnvironment, p=self.p.environment)
        self.add_flow('controls', ControlsFlow)
        self.add_flow('aircraft_dofs', AircraftDOFs)
        self.add_flow('aircraft_trajectory', Trajectory3)

        self.add_fxn('aviate', Aviate, 'controls', 'aircraft_dofs', 'aircraft_trajectory', 'environment', p=self.p.aircraft)
        self.add_fxn('control_flight', ControlFlight, 'controls', 'aircraft_dofs', 'aircraft_trajectory', 'environment', p=self.p.controls)
        self.add_fxn('modify_environment', ModifyEnvironment, 'environment')


pos = {'aircraftlanding.flows.environment': [0.74, 0.34],
       'aircraftlanding.flows.controls': [-0.79, 0.08],
       'aircraftlanding.flows.aircraft_dofs': [-0.32, -0.11],
       'aircraftlanding.flows.aircraft_trajectory': [0.29, -0.39],
       'aircraftlanding.fxns.aviate': [-0.6, -0.66],
       'aircraftlanding.fxns.control_flight': [-0.24, 0.36],
       'aircraftlanding.fxns.modify_environment': [0.74, 0.79]}


if __name__ == "__main__":
    """
    ap = AircraftLanding()
    ap(time='end')

    fig, ax = ap.flows['environment'].ga.show_infrastructure()
    fig, ax = ap.h.plot_trajectories('flows.aircraft_trajectory.s.x', 'flows.aircraft_trajectory.s.y', fig=fig, ax=ax, time_groups=['nominal'], time_ticks=20.0)

    ap.h.plot_trajectories('flows.aircraft_trajectory.s.x', 'flows.aircraft_trajectory.s.y','flows.aircraft_trajectory.s.z', time_groups=['nominal'], time_ticks=20.0)
    ap.h.plot_trajectories('flows.aircraft_dofs.s.xe', 'flows.aircraft_dofs.s.ye','flows.aircraft_dofs.s.ze', time_groups=['nominal'], time_ticks=20.0)

    ap.h.plot_line("fxns.control_flight.m.mode")

    fig, ax = ap.flows['environment'].ga.show_infrastructure()
    
    fig, ax = ap.flows['environment'].ga.show(figsize=(10,10), z=True, legend=False)

    fig, ax = ap.h.plot_trajectories('flows.aircraft_trajectory.s.x', 'flows.aircraft_trajectory.s.y', 'flows.aircraft_trajectory.s.z', fig=fig, ax=ax, time_groups=['nominal'], time_ticks=20.0, legend=False)
    """
    ap = AircraftLanding()
    ap.as_modelgraph().draw(pos=pos)

    result, hist = propagate.one_fault(ap, 'control_flight', "false_abort", time=48)

    fig, ax = ap.flows['environment'].ga.show_infrastructure(overlay_labels=False,
                                                             title="Moffett Field Landing/Approach",
                                                             legend=False)
    hist.nominal.plot_trajectories('flows.aircraft_trajectory.s.x',
                                   'flows.aircraft_trajectory.s.y',
                                   fig=fig, ax=ax, time_groups=['nominal'],
                                   time_ticks=20.0, 
                                   legend = dict(bbox_to_anchor = (0.65, 1)))
    ax.set_xticklabels([])
    ax.set_yticklabels([])

    hist.plot_line('flows.aircraft_trajectory.s.z',
                   'flows.aircraft_trajectory.s.distance',
                   'fxns.control_flight.m.mode',
                   'flows.controls.s.elevator',
                   'flows.controls.s.throttle',
                   'flows.controls.s.brakes',
                   'flows.aircraft_trajectory.s.dz',
                   'flows.aircraft_trajectory.s.goal_z',
                   'flows.aircraft_dofs.s.u',
                   'flows.aircraft_dofs.s.theta',
                   'flows.controls.s.elevator',
                   'flows.controls.s.flaps')

    # result, hist = propagate.nominal(ap)
    fig, ax = ap.flows['environment'].ga.show_as_one_color(figsize=(5,5), z=True, legend=True,)
    ax.view_init(elev=10, azim=45, roll=0)
    hist.plot_trajectories('flows.aircraft_trajectory.s.x',
                           'flows.aircraft_trajectory.s.y',
                           'flows.aircraft_trajectory.s.z',
                           fig=fig, ax=ax, time_groups=['nominal', "faulty"],
                           xlabel="East/West",
                           ylabel="North/south",
                           zlabel="Elevation above runway (meters)",
                           time_ticks=20.0,
                           title="False Abort at Time t=40.0",
                           legend = dict(bbox_to_anchor = (0.4,0.75)))
    ax.set_xticklabels([])
    ax.set_yticklabels([])



    # hist.flows.aircraft_trajectory.s.z