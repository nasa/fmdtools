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
