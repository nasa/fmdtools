#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Scenario rates for single faults registered in a fault domain.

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

import unittest

from fmdtools.define.block.function import ExampleFunction
from fmdtools.define.container.mode import ExampleMode
from fmdtools.sim.propagate import Simulation
from fmdtools.sim.sample import FaultDomain, FaultSample


class ScaledMode(ExampleMode):
    failrate = 0.2


class ScaledFunction(ExampleFunction):
    container_m = ScaledMode


class TestDomainFaultRates(unittest.TestCase):
    def test_explicit_probability_and_weight_apply_once(self):
        model = ExampleFunction(sp={"end_time": 4})
        for prob in (0.125, 0.0):
            with self.subTest(prob=prob):
                domain = FaultDomain(model)
                domain.add_fault(model.name, "low", prob=prob)
                sample = FaultSample(domain)
                sample.add_fault_times([2], weights=[0.5])
                scenario, = sample.scenarios()
                self.assertEqual(scenario.rate, prob * 0.5)
                self.assertEqual(domain.faults[(model.name, "low")].prob, prob)
                self.assertEqual(model.m.get_fault("low").prob, 1.0)

    def test_class_faults_do_not_require_runtime_replacement_for_rate_changes(self):
        model = ScaledFunction(sp={"end_time": 4})
        for name, prob in (("short", 0.025), ("no_charge", 0.125)):
            with self.subTest(name=name):
                domain = FaultDomain(model)
                domain.add_fault(model.name, name, prob=0.125)
                sample = FaultSample(domain, def_mdl_phasemap=False)
                sample.add_fault_times([2], weights=[0.5])
                scenario, = sample.scenarios()
                self.assertAlmostEqual(scenario.rate, prob * 0.5)
                self.assertEqual(scenario.sequence[2].faults, {model.name: [name]})
                _, history = Simulation(mdl=model, scen=scenario)()
                self.assertTrue(history["m.faults." + name][2])

    def test_direct_call_can_override_probability_or_use_an_unregistered_fault(self):
        model = ScaledFunction()
        domain = FaultDomain(model)
        key = (model.name, "low")
        domain.add_fault(*key, prob=0.125)
        sample = FaultSample(domain, def_mdl_phasemap=False)
        sample.add_single_fault_scenario(key, 2, prob=0.4, weight=0.5)
        sample.add_single_fault_scenario((model.name, "short"), 3)
        explicit, unregistered = sample.scenarios()
        self.assertAlmostEqual(explicit.rate, 0.2 * 0.4 * 0.5)
        self.assertAlmostEqual(unregistered.rate, 0.2 * 1e-5)
        self.assertAlmostEqual(domain.faults[key].prob, 0.025)

    def test_indexed_and_plain_faults_use_the_same_scaled_probability(self):
        model = ScaledFunction(sp={"end_time": 4})
        for name in ("low", "short", "no_charge"):
            with self.subTest(name=name):
                domain = FaultDomain(model)
                for index in ("", "variant"):
                    domain.add_fault(model.name, name, ind=index, prob=0.125)
                sample = FaultSample(domain, def_mdl_phasemap=False)
                sample.add_fault_times([2], weights=[0.5])
                plain, indexed = sample.scenarios()
                self.assertEqual(plain.rate, indexed.rate)
                self.assertNotEqual(plain.name, indexed.name)
                for scenario in (plain, indexed):
                    sim = Simulation(mdl=model, scen=scenario)
                    sim()
                    self.assertTrue(sim.mdl.m.has_fault(name))
                    if name == "low":
                        self.assertAlmostEqual(sim.mdl.m.get_fault(name).prob, 0.025)

    def test_runtime_fields_follow_domain_and_explicit_overrides(self):
        model = ScaledFunction(sp={"end_time": 4})
        key = (model.name, "low")
        domain = FaultDomain(model)
        domain.add_fault(*key, prob=0.125, cost=8.0, disturbances={"s.x": 7.0})
        original = domain.faults[key].asdict()
        sample = FaultSample(domain)
        sample.add_single_fault_scenario(key, 1, cost=0.0, prob=0.5)
        sample.add_single_fault_scenario(key, 2, disturbances={"s.x": 0.0})
        sample.add_single_fault_scenario(key, 3)
        expected = [(0.1, 0.0, 7.0), (0.025, 8.0, 0.0), (0.025, 8.0, 7.0)]
        for scenario, (rate, cost, value) in zip(sample.scenarios(), expected):
            with self.subTest(time=scenario.time):
                sim = Simulation(mdl=model, scen=scenario)
                _, history = sim()
                self.assertAlmostEqual(scenario.rate, rate)
                self.assertAlmostEqual(sim.mdl.m.get_fault("low").prob, rate)
                self.assertEqual(sim.mdl.m.get_fault("low").cost, cost)
                self.assertEqual(history["s.x"][-1], value)
        self.assertEqual(domain.faults[key].asdict(), original)
        self.assertEqual(model.m.get_fault("low").cost, 0.0)
        self.assertFalse(model.m.any_faults())

    def test_read_only_definition_accepts_rate_inputs_without_replacing_the_fault(self):
        model = ScaledFunction(sp={"end_time": 4})
        domain = FaultDomain(model)
        key = (model.name, "short")
        domain.add_fault(*key, prob=0.125)
        sample = FaultSample(domain, def_mdl_phasemap=False)
        sample.add_single_fault_scenario(
            key, 2, prob=0.5, starttime=0, cost=100.0, disturbances={}
        )
        scenario, = sample.scenarios()
        self.assertEqual(scenario.time, 0)
        self.assertEqual(scenario.rate, 0.1)
        self.assertEqual(scenario.sequence[2].faults, {model.name: ["short"]})
        with self.assertRaisesRegex(ValueError, "fault_short"):
            sample.add_single_fault_scenario(key, 3, disturbances={"s.x": 7.0})
        self.assertEqual(sample.get_times(), [2])

    def test_zero_mode_rate_still_applies_registered_disturbance(self):
        class ZeroMode(ScaledMode):
            failrate = 0.0

        class ZeroFunction(ScaledFunction):
            container_m = ZeroMode

        model = ZeroFunction(sp={"end_time": 4})
        domain = FaultDomain(model)
        domain.add_fault(model.name, "low", prob=0.125, disturbances={"s.x": 6.0})
        sample = FaultSample(domain)
        sample.add_fault_times([2])
        scenario, = sample.scenarios()
        self.assertEqual(scenario.rate, 0.0)
        _, history = Simulation(mdl=model, scen=scenario)()
        self.assertEqual(history["s.x"][-1], 6.0)

    def test_indexed_fault_uses_its_own_opportunities_in_joined_phases(self):
        from fmdtools.analyze.phases import PhaseMap
        from fmdtools.sim.sample import JointFaultSample

        model = ExampleFunction(sp={"end_time": 4})
        domain = FaultDomain(model)
        domain.add_fault(model.name, "low", "variant", prob=0.125, phases={"run": 0.5})
        sample = JointFaultSample(domain, phasemaps=[PhaseMap({"run": [0, 4]})])
        sample.add_fault_times([2])
        scenario, = sample.scenarios()
        self.assertEqual(scenario.rate, 0.0625)
