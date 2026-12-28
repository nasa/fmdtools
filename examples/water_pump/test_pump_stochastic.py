#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tests of the stochastic pump model.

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

from fmdtools_examples.water_pump.model_stochastic import Pump, PumpParam

from fmdtools_tests.common import CommonTests

from fmdtools.sim import propagate as prop
from fmdtools.sim.sample import ParameterSample, ParameterDomain
from fmdtools.analyze.common import suite_for_plots
from fmdtools.analyze.tabulate import NominalEnvelope

import numpy as np
from matplotlib import pyplot as plt
import multiprocessing as mp
import unittest


class StochasticPumpTests(unittest.TestCase, CommonTests):
    maxDiff = None

    def setUp(self):
        self.mdl = Pump(sp=dict(run_stochastic=True))

    def tearDown(self):
        plt.close('all')

    def test_stochastic_pdf(self):
        """Tests that (1) track_pdf option runs and (2) gives repeated
        probability density results under the same seed(s)"""
        testvals = [8.695319186944289,
                    49.32124529702974,
                    0.31327201999190035,
                    21.386958080811567,
                    3.331196298953918,
                    9.066120598345039,
                    131.79987407014573,
                    5.81402243889764,
                    19.01081621541118]
        mdl = Pump(sp={'run_stochastic': True, 'track_pdf': True})
        for i in range(1, 10):
            mdl.update_seed(i)
            mdl(time=i)
            pd = mdl.return_probdens()
            self.assertAlmostEqual(pd, testvals[i-1])

    def test_run_safety(self):
        """Test so models with the same seed will run the same/produce same results."""
        for seed in [1, 10, 209840]:
            mdl = Pump(r={'seed': seed}, sp=dict(run_stochastic=True))
            res_1, hist_1 = prop.nominal(mdl, showprogress=False, warn_faults=False)
            res_f1, hist_f1 = prop.single_faults(mdl, showprogress=False)
            if seed is None:
                seed = mdl.r.seed
            mdl2 = Pump(r={'seed': seed}, sp=dict(run_stochastic=True))
            res_2, hist_2 = prop.nominal(mdl2, showprogress=False, warn_faults=False)
            res_f2, hist_f2 = prop.single_faults(mdl2, showprogress=False)
            self.assertTrue(all(hist_1.fxns.move_water.s.eff ==
                            hist_2.fxns.move_water.s.eff))
            self.check_same_hist(hist_f1, hist_f2)

    def test_set_seeds(self):
        """Test that model seeds set with update_seed."""
        for seed in [1, 10, 209840]:
            mdl = Pump(r={'seed': seed})
            mdl2 = Pump()
            mdl2.update_seed(seed)
            self.assertEqual(seed, mdl.r.seed, mdl2.r.seed)

    def test_parameter_replicate_histories(self):
        """Repeat a sampling design and check which pump runs share grid noise."""
        def run(mode):
            domain = ParameterDomain(PumpParam)
            domain.add_variable("delay")
            sample = ParameterSample(domain, seed=42)
            sample.add_variable_replicates([[1], [10]], replicates=2, seed_comb=mode)
            model = Pump(sp={"run_stochastic": True})
            _, history = prop.parameter_sample(model, sample, showprogress=False)
            return sample.get_scen_values("r.seed"), history

        for mode in ("shared", "independent"):
            with self.subTest(seed_comb=mode):
                seeds, history = run(mode)
                repeated_seeds, repeated = run(mode)
                self.assertEqual(seeds, repeated_seeds)
                self.assertEqual(history.keys(), repeated.keys())
                for key in history:
                    np.testing.assert_array_equal(history[key], repeated[key], err_msg=key)

                noise = [history[name + ".fxns.import_ee.r.s.grid_noise"]
                         for name in seeds]
                self.assertEqual(len(noise), 4)
                self.assertEqual(len(set(seeds.values())), 2 if mode == "shared" else 4)
                self.assertFalse(np.array_equal(noise[0], noise[1]))
                for first, second in zip(noise[:2], noise[2:]):
                    self.assertEqual(np.array_equal(first, second), mode == "shared")

    def test_run_approach(self):
        """Test that random behaviors average out."""
        mdl = Pump(track={'fxns': {'move_water': "r"}}, sp=dict(run_stochastic=True))
        ps = ParameterSample()
        ps.add_variable_replicates([], replicates=1000)
        res, hist = prop.parameter_sample(mdl, ps, showprogress=False,
                                          warn_faults=False,
                                          to_return={})
        ave_effs = []
        std_effs = []
        for scen in ps.named_scenarios():
            ave_effs.append(np.mean(hist.get(scen).fxns.move_water.r.s.eff))
            std_effs.append(np.std(hist.get(scen).fxns.move_water.r.s.eff))
        ave_eff = np.mean(ave_effs)
        std_eff = np.mean(std_effs)
        # test means
        self.assertAlmostEqual(ave_eff, mdl.fxns['move_water'].r.s.eff_update[1][0], 1)
        self.assertLess(abs(std_eff-mdl.fxns['move_water'].r.s.eff_update[1][1]), 0.05)

    def test_model_copy_same(self):
        self.check_model_copy_same(self.mdl, Pump(sp=dict(run_stochastic=True)),
                                   [10, 20, 30], 25, max_time=55)

    def test_model_copy_different(self):
        self.check_model_copy_different(self.mdl, [10, 20, 30], max_time=55)

    @unittest.skip('Reset not fully implemented yet and unused throughout.')
    def test_model_reset(self):
        mdl = Pump()
        mdl2 = Pump()
        mdl2.update_seed(mdl.r.seed)
        self.check_model_reset(mdl, mdl2, [10, 20, 30], max_time=55)

    def test_param_sample_save(self):
        ps = ParameterSample()
        ps.add_variable_replicates([], replicates=10)
        self.check_ps_save(self.mdl, ps, "stochpump_res.npz", "spump_hist.npz",
                           pool=mp.Pool(4))
        self.check_ps_save(self.mdl, ps, "stochpump_res.csv", "spump_hist.csv",
                           pool=mp.Pool(4))
        self.check_ps_save(self.mdl, ps, "stochpump_res.json", "spump_hist.json",
                           pool=mp.Pool(4))

    def test_param_sample_isave(self):
        ps = ParameterSample()
        ps.add_variable_replicates([], replicates=10)
        fnames = ("spump_res", "spump_hist")
        self.check_ps_isave(self.mdl, ps, *fnames, "npz", pool=mp.Pool(4))
        self.check_ps_isave(self.mdl, ps, *fnames, "csv", pool=mp.Pool(4))
        self.check_ps_isave(self.mdl, ps, *fnames, "json", pool=mp.Pool(4))

    def test_nested_sample_save(self):
        ps = ParameterSample()
        ps.add_variable_replicates([], replicates=10)
        faultdomains = {'fd': (('all', ), {})}
        faultsamples = {'fs': (('fault_phases', 'fd'), {})}
        self.check_ns_save(self.mdl, ps, faultdomains, faultsamples, "spump_res.npz", "spump_hist.npz", pool=mp.Pool(4))
        self.check_ns_save(self.mdl, ps, faultdomains, faultsamples, "spump_res.csv", "spump_hist.csv", pool=mp.Pool(4))
        self.check_ns_save(self.mdl, ps, faultdomains, faultsamples, "spump_res.json", "spump_hist.json", pool=mp.Pool(4))

    def test_nested_sample_isave(self):
        ps = ParameterSample()
        ps.add_variable_replicates([], replicates=10)
        faultdomains = {'fd': (('all', ), {})}
        faultsamples = {'fs': (('fault_phases', 'fd'), {})}
        fnames = ("spump_res", "spump_hist")
        self.check_ns_isave(self.mdl, ps, faultdomains, faultsamples, *fnames, "npz", pool=mp.Pool(4))
        self.check_ns_isave(self.mdl, ps, faultdomains, faultsamples, *fnames, "csv", pool=mp.Pool(4))
        self.check_ns_isave(self.mdl, ps, faultdomains, faultsamples, *fnames, "json", pool=mp.Pool(4))

    def test_plot_nominal_vals(self):
        """tests nominal_vals_1d"""
        mdl = Pump(sp=dict(run_stochastic=True))
        ps = ParameterSample()
        ps.add_variable_replicates([], replicates=10)
        res, hist = prop.parameter_sample(mdl, ps,
                                          showprogress=False, warn_faults=False)
        res['rep0_var_0.classify.cost'] = 10.0
        # an.plot.nominal_vals_1d(app, endres, 'r.seed', metric="nonsense")
        title = "should show at least one red line over range of seeds"

        ne = NominalEnvelope(ps, res, 'cost', 'r.seed')
        ne.as_plot(title=title, f_kwargs={'alpha': 1.0})

    def test_plot_nominal_vals_xd(self):
        """tests nominal_vals_2d and nominal_vals_3d"""
        mdl = Pump(sp=dict(run_stochastic=True))

        pd = ParameterDomain(PumpParam)
        pd.add_variable("delay")

        ps2 = ParameterSample(pd)
        ps2.add_variable_replicates([[0]], replicates=100, name="nodelay")
        ps2.add_variable_replicates([[10]], replicates=100, name="delay10")
        ps2.add_variable_replicates([[15]], replicates=100, name="delay15")
        nomres, nomhist = prop.parameter_sample(mdl, ps2, warn_faults=False,
                                                showprogress=False)

        res, hist = prop.parameter_sample(mdl, ps2,
                                          showprogress=False, warn_faults=False)
        res['delay_10_20.classify.cost'] = 10.0
        title = ("should show at least one red x over range of seeds," +
                 " probs, and delay={1, 10}")
        f_kwargs = {'alpha': 1.0}
        n_kwargs = {'alpha': 0.01}
        ne1 = NominalEnvelope(ps2, res, 'cost', 'r.seed', 'p.delay')

        ne1.as_plot(title=title, f_kwargs=f_kwargs, n_kwargs=n_kwargs)

        ne2 = NominalEnvelope(ps2, res, 'cost', 'r.seed', 'p.delay', 'prob')
        ne2.as_plot(title=title, f_kwargs=f_kwargs, n_kwargs=n_kwargs)

    def test_plot_nested_hists(self):
        """Qualitative test to show that distributions carry over to fault scenarios
        in a nested approach."""
        mdl = Pump(sp=dict(run_stochastic=True))
        pd = ParameterDomain(PumpParam)
        pd.add_variable("delay")

        ps = ParameterSample(pd)
        ps.add_variable_replicates([[5]], replicates=10, name="delay5")
        ps.add_variable_replicates([[15]], replicates=10, name="delay15")

        faultdomains = {'fd': (('fault', 'export_water', 'block'), {})}
        faultsamples = {'fs': (('fault_phases', 'fd'), {})}

        ecs, hists, apps = prop.nested_sample(mdl, ps,
                                              showprogress=False,
                                              faultdomains=faultdomains,
                                              faultsamples=faultsamples,
                                              pool=mp.Pool(4))

        # test plot groups (and make sure behavior is different/expected in faults):
        comp_mdlhists = hists.get_scens('export_water_block_t27p0')
        comp_groups = {'delay_5': ps.get_scens(p={'delay': 5}),
                       'delay_15': ps.get_scens(p={'delay': 15})}
        title = "should show stochastic behavior in two groups"
        comp_mdlhists.plot_line('fxns.move_water.s.eff',
                                'fxns.move_water.s.total_flow',
                                'flows.wat_2.s.flowrate',
                                'flows.wat_2.s.pressure',
                                comp_groups=comp_groups,
                                aggregation='percentile',
                                time_slice=27,
                                title=title)
        # test metric dist
        title = "should show three groups for total_flow but one for eff"
        comp_mdlhists.plot_metric_dist([5, 10, 15],
                                       'fxns.move_water.s.eff',
                                       'fxns.move_water.s.total_flow',
                                       'flows.wat_2.s.flowrate',
                                       'flows.wat_2.s.pressure',
                                       title=title, alpha=0.5)

    def test_rand_paramsample_plot(self):
        ps = ParameterSample()
        ps.add_variable_replicates([], 20)
        mdl = Pump(sp=dict(run_stochastic=True))
        res, hist = prop.parameter_sample(mdl, ps, warn_faults=False, showprogress=False)

        title = "should show bounds and perc of random variables over time"
        hist.plot_line('fxns.move_water.r.s.eff', 'fxns.move_water.s.total_flow',
                        'flows.wat_2.s.flowrate', 'flows.wat_2.s.pressure',
                        'fxns.import_ee.r.s.effstate', 'fxns.import_ee.r.s.grid_noise',
                        'flows.ee_1.s.voltage', 'flows.sig_1.s.power',
                       color='blue', comp_groups={}, aggregation='percentile',
                       title=title)

        title = 'should show mean and ci of random variables over time'
        hist.plot_line('fxns.move_water.r.s.eff', 'fxns.move_water.s.total_flow',
                       'flows.wat_2.s.flowrate', 'flows.wat_2.s.pressure',
                       'fxns.import_ee.r.s.effstate', 'fxns.import_ee.r.s.grid_noise',
                       'flows.ee_1.s.voltage', 'flows.sig_1.s.power',
                       color='blue', comp_groups={}, aggregation='mean_ci',
                       title=title)
        plt.close('all')

    def test_mdl_pickle(self):
        from fmdtools.define.block.base import SimParam
        from fmdtools.define.architecture.base import check_model_pickleability
        sp = SimParam(phases=(('start', 0, 4), ('on', 5, 49), ('end', 50, 55)),
                      end_time=55, dt=1.0, units='hr')
        mdl = Pump(r={'seed': 5}, sp=sp)
        check_model_pickleability(mdl, try_pick=True)

    def test_model_set_vars(self):
        """Test that vars are set to using set_vars."""
        mdl = Pump()
        mdl.set_vars([['ee_1', 's', 'current']], [3.0])
        self.assertEqual(mdl.flows['ee_1'].s.current, 3.0)


if __name__ == '__main__':
    # suite = unittest.TestSuite()
    # suite.addTest(StochasticPumpTests("test_stochastic_pdf"))
    # suite.addTest(StochasticPumpTests("test_save_load_nominalapproach_indiv"))
    # runner = unittest.TextTestRunner()
    # runner.run(suite)

    # runner = unittest.TextTestRunner()
    # runner.run(suite_for_plots(StochasticPumpTests))

    # runner = unittest.TextTestRunner()
    # runner.run(suite_for_plots(StochasticPumpTests, True))
    unittest.main()
