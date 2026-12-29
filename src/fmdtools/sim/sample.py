#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Module for defining samples of Faults and Parameters to simulate.

Has classes:

- :class:`ParameterDomain`: Defines domain for sampling from Parameters.
- :class:`FaultDomain`: Defines domain for sampling from Faults.
- :class:`FaultSample`: Defines a sample of fault scenarios.
- :class:`SampleApproach`: Defines a set of fault scenario samples.
- :Class:`ParameterSample`: Defines a sample of a set of parameters.
- :Class:`ParameterResultSample`: Defines a sample from Result values.
- :Class:`ParameterHistSample`: Defines a sample from History values.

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
from fmdtools.define.base import get_var, nest_dict, gen_timerange, is_numeric
from fmdtools.define.container.parameter import Parameter, ExampleParameter
from fmdtools.define.architecture.function import ExFxnArch
from fmdtools.sim.scenario import SingleFaultScenario, JointFaultScenario
from fmdtools.sim.scenario import ParameterScenario
from fmdtools.analyze.common import calc_metric
from fmdtools.analyze.phases import PhaseMap, join_phasemaps

import numpy as np
import itertools
import inspect
import copy
from collections.abc import Mapping


def pass_var(*x):
    return x


class ParameterDomain(object):
    """
    Defines a domain to sample from a Parameter.

    Attributes
    ----------
    parameter_init: Parameter/method
        Method which may be used to initialize a parameter. If a method is provided, it
        may only take kwargs as input (which will map to ParameterDomain variables).
    variables : dict
        Variables (inputs to parameter_init) and their range/set constraints.
    constants : dict
        Variables (inputs to parameter_init) with set parameter values.

    Examples
    --------
    Given the parameter:

    >>> class ExampleParameter(Parameter):
    ...    x: float = 1.0
    ...    y: float = 2.0
    ...    z: float = 0.0
    ...    x_lim = (0, 10)
    ...    y_set = (1.0, 2.0, 3.0, 4.0)

    We can then define the following domain, which by default gets set constraints:

    >>> expd = ParameterDomain(ExampleParameter)
    >>> expd.add_variables("y", "x")
    >>> expd.add_constants(z=20)
    >>> expd
    ParameterDomain with:
     - variables: {'y': {1.0, 2.0, 3.0, 4.0}, 'x': (0, 10)}
     - constants: {'z': 20}
     - parameter_initializer: ExampleParameter

    This ParameterDomain then becomes a callable with the given variables:

    >>> expd(1, 2)
    ExampleParameter(x=2.0, y=1.0, z=20.0)

    And we can separately check the set contraints for the variables:

    >>> expd.get_set_constraints(1, 2)
    (False, False)
    >>> expd.get_set_constraints(0, 20)
    (True, True)

    This can also work with nested parameters:

    >>> class ExNestedParam(Parameter):
    ...    ex_param: ExampleParameter = ExampleParameter()
    ...    k: float = 20.0

    >>> expd1 = ParameterDomain(ExNestedParam)
    >>> expd1.add_variables("ex_param.x", "ex_param.y", "k")
    >>> expd1(1,2, 3)
    ExNestedParam(ex_param=ExampleParameter(x=1.0, y=2.0, z=0.0), k=3.0)
    """

    def __init__(self, parameter_init):
        self.parameter_init = parameter_init
        self.variables = {}
        self.var_maps = {}
        self.constants = {}

    def add_variable(self, variable, var_set=(), var_lim=(), var_map=pass_var):
        """
        Add a variable to the ParameterDomain.

        Parameters
        ----------
        variable : str
            Name of the variable in parameter_init.
        var_set : tuple, optional
            Discrete set constraints for the variable. The default is ().
        var_lim : tuple, optional
            Variable limits. The default is ().
        var_map: function, optional
            Preprocessing variable mapping, mapping the input to the parameter domain
            to the actual variable value. May be used to e.g., encode different discrete
            options listed as strings ('arch1', 'arch2') as integers (1, 2).
            The default is pass_var, which passes the input variable.
        """
        if var_set:
            var_domain = set(var_set)
        elif var_lim:
            var_domain = var_lim
        elif (inspect.isclass(self.parameter_init)
              and issubclass(self.parameter_init, Parameter)):
            var_domain = self.parameter_init.get_set_const(variable)
        else:
            var_domain = ()
        self.variables[variable] = var_domain
        if var_map:
            self.var_maps[(variable,)] = var_map

    def add_variables(self, *variables, sets={}, lims={}, var_map=pass_var):
        """
        Add a list of variables to the ParameterDomain.

        Parameters
        ----------
        *variables : str
            Names of the variables in parameter_init
        sets : dict, optional
            Set constraints for the variables. The default is {}.
        lims : dict, optional
            Variable limits. The default is {}.
        var_map: function, optional
            Preprocessing variable mapping, mapping the input to the parameter domain
            to the actual variable value. May be used to e.g., encode different discrete
            options listed as strings ('arch1', 'arch2') as integers (1, 2).
            The default is pass_var, which passes the input variable.
        """
        for variable in variables:
            self.add_variable(variable,
                              var_set=sets.get(variable, ()),
                              var_lim=lims.get(variable, ()),
                              var_map=False)
        if var_map:
            self.var_maps[variables] = var_map

    def add_constant(self, constant, value):
        """
        Add a value to be set to a constant value in the ParameterDomain.

        Parameters
        ----------
        constant : str
            Name of the parameter_init field to set to the constant value.
        value : value
            Value to set the constant to.
        """
        self.constants[constant] = value

    def add_constants(self, **constants):
        """
        Add a number of constant values to the ParameterDomain to be set as constant.

        Parameters
        ----------
        **constants : kwargs
            args to set as constant and their values.
        """
        for constant, value in constants.items():
            self.add_constant(constant, value)

    def get_set_constraints(self, *x):
        """
        Get the set constraints at a value of the variables x.

        Parameters
        ----------
        *x : values
            Values of the variables.

        Returns
        -------
        set_constraints : tuple
            Set constraint values (True or False) accross the variables.
            If False, the constraint is met. If True, the constraint is violated.
        """
        set_constraints = []
        for i, (variable, const) in enumerate(self.variables.items()):
            if not const:
                set_const = False
            else:
                if i < len(x):
                    arg = x[i]
                else:
                    raise Exception("x of invalid length: "+str(len(x)))
                if type(const) is tuple:
                    set_const = not (const[0] <= arg <= const[1])
                elif type(const) is set:
                    set_const = not (arg in const)
            set_constraints.append(set_const)
        return tuple(set_constraints)

    def get_map_vars(self, *x):
        """Map inputs by variable name and return them in domain order.

        Groups receive the original values of their named inputs. Later groups
        may replace earlier mappings of the same variable. Unmapped supplied
        values pass through unchanged; each map returns one value per input.
        """
        inputs = dict(zip(self.variables, x))
        mapped = dict(inputs)
        for var_group, mapper in self.var_maps.items():
            names = [name for name in var_group if name in inputs]
            values = list(mapper(*(inputs[name] for name in names)))
            if len(values) != len(names):
                raise ValueError("Each parameter map must return one mapped value "
                                 "per supplied variable.")
            mapped.update(zip(names, values))
        return [mapped[name] for name in inputs]

    def get_param_kwargs(self, *x):
        """Get kwargs for the parameter at the given value of x."""
        x_mapped = self.get_map_vars(*x)
        return {**x_to_kwargs(self.constants, self.variables, *x_mapped)}

    def __call__(self, *x):
        """Generate the parameter at a given value of the variables."""
        kwargs = self.get_param_kwargs(*x)

        if inspect.isclass(self.parameter_init) and issubclass(self.parameter_init, Parameter):
            kwargs['check_type'] = False
            kwargs['check_pickle'] = False
            kwargs['check_lim'] = False
            kwargs['set_type'] = True

        return self.parameter_init(**kwargs)

    def __repr__(self):
        rep = ("ParameterDomain with:" +
               "\n - variables: " + str(self.variables) +
               "\n - constants: " + str(self.constants) +
               "\n - parameter_initializer: " + self.parameter_init.__name__)
        return rep

    def get_var_iters(self, resolution=1.0, resolutions={}):
        """
        Get iterables for each variable (provided given resolution).

        Creates iterable based on the provided set constraints or domain limits
        (inclusive). If a numerical resolution is provided that does not line
        up with the greater end point, that point will be cut off (see example).

        For continuous domains, the upper endpoint is included only when it is
        on the requested grid, allowing for roundoff. Numerical resolutions
        must be finite and positive. 
        
        Discrete options use one-dimensional object arrays to preserve their
        exact values and types.


        Parameters
        ----------
        resolution : float, optional
            Default (finite, positive) resolution for the ranges. The default is 1.
        resolutions : dict, optional
            Dict of resolutions for each variable e.g. {'var1': 0.1}.
            The default is {}.

        Returns
        -------
        var_iters : dict
            Dict or iterables for each variable.

        Examples
        --------
        >>> expd.get_var_iters()
        {'y': array([1.0, 2.0, 3.0, 4.0], dtype=object), 'x': array([ 0.,  1.,  2.,  3.,  4.,  5.,  6.,  7.,  8.,  9., 10.])}
        >>> expd.get_var_iters(resolution=4.0)
        {'y': array([1.0, 2.0, 3.0, 4.0], dtype=object), 'x': array([0., 4., 8.])}

        """
        var_iters = dict.fromkeys(self.variables)
        for variable in var_iters:
            if isinstance(self.variables[variable], tuple):
                ran = self.variables[variable]
                if variable in resolutions:
                    res = resolutions[variable]
                else:
                    res = resolution
                if not np.isfinite(res) or res <= 0:
                    raise ValueError("Parameter resolution must be finite and positive.")
                values = np.arange(ran[0], ran[1]+res, res)
                tolerance = 0
                if np.issubdtype(values.dtype, np.floating):
                    tolerance = (4 * np.finfo(values.dtype).eps *
                                 max(abs(ran[0]), abs(ran[1]), abs(res)))
                # Keep an aligned endpoint despite roundoff, never an extra step.
                values = values[values <= ran[1] + tolerance]
                var_iters[variable] = np.minimum(values, ran[1])
            elif isinstance(self.variables[variable], set):
                var_iters[variable] = np.fromiter(self.variables[variable],
                                                  dtype=object)
            else:
                raise Exception("Invalid set constraint for variable " + variable)
        return var_iters

    def get_x_defaults(self):
        """Get default values for x from parameter."""
        default_param = self.parameter_init()
        x_defaults = []
        for variable in self.variables:
            x_def = get_var(default_param, variable)
            x_defaults.append(x_def)
        return tuple(x_defaults)


def x_to_kwargs(constants, variables, *x):
    """Convert x over the defined variables into a set of kwargs."""
    var_args = {}
    for i, variable in enumerate(variables):
        if i < len(x):
            var_args[variable] = x[i]
        else:
            raise Exception("x of invalid length: "+str(len(x)))
    return nest_dict({**var_args, **constants})


# example paramdomain/sample for testing
expd = ParameterDomain(ExampleParameter)
expd.add_variables("y", "x")
expd.add_constants(z=20)
expd


def same_mode(modename1, modename2, exact=True):
    """Check if modename1 and modename2 are the same."""
    if exact:
        return modename1 == modename2
    else:
        return modename1 in modename2


def _combine_sample_weights(sampletimes, weights=None):
    """Combine coincident times in first-occurrence order without renormalizing.

    Omitted weights give each input occurrence equal mass. Accumulate in input
    order, retaining the callers' scalar arithmetic and empty-sample behavior.
    """
    combined = {}
    for i, time in enumerate(sampletimes):
        weight = 1/len(sampletimes) if weights is None else weights[i]
        combined[time] = combined.get(time, 0.0) + weight
    return list(combined), list(combined.values())


def sample_times_even(times, numpts, dt=1.0):
    """
    Get sample times by rounding evenly spaced quantiles to the timestep.

    Rounded values outside the supplied support are snapped to its nearest
    available time. This keeps disconnected mode phases and offset grids valid
    while preserving existing rounding when its result is already available.
    Coincident sample times are returned once with their weights combined,
    preventing named scenarios from discarding repeated nodes' probability mass.

    Parameters
    ----------
    times : list
        Times to sample.
    numpts : int
        Number of points to sample.

    Returns
    -------
    sampletimes : list
        List of times to sample
    weights : list
        Weights.

    Examples
    --------
    >>> sample_times_even([0.0, 1.0, 2.0, 3.0, 4.0], 2)
    ([1.0, 3.0], [0.5, 0.5])
    """
    if numpts+2 > len(times):
        sampletimes = times
    else:
        pts = [np.quantile(times, p/(numpts+1)) for p in range(numpts+2)][1:-1]
        sampletimes = [round(pt/dt)*dt for pt in pts]
        available = np.asarray(times)
        sampletimes = [time if np.any(available == time)
                       else times[np.argmin(np.abs(available - time))]
                       for time in sampletimes]
    return _combine_sample_weights(sampletimes)


def sample_times_quad(times, nodes, weights):
    """
    Get the sample times for the given quadrature defined by nodes and weights.

    Nodes snapping to the same discrete time have their normalized weights
    combined. Each time is returned once, in first-occurrence order, so named
    fault scenarios do not discard duplicate nodes' probability mass.

    Parameters
    ----------
    times : list
        Times to sample.
    nodes : nodes
        quadrature nodes (ranging between -1 and 1)
    weights : weights
        corresponding quadrature weights

    Returns
    -------
    sampletimes : list
        List of times to sample
    weights : list
        Weights.

    Examples
    --------
    >>> sample_times_quad([0,1,2,3,4], [-0.5, 0.5], [0.5, 0.5])
    ([1, 3], [np.float64(0.5), np.float64(0.5)])
    """
    quantiles = np.array(nodes)/2 + 0.5
    if len(quantiles) > len(times):
        raise Exception("Nodes length " + str(len(nodes))
                        + " longer than times " + str(len(times)))
    else:
        exac_times = [np.quantile(times, q) for q in quantiles]
        sampletimes = [times[np.argmin(np.abs(np.array(times)-t))] for t in exac_times]
        weights = np.array(weights)/sum(weights)
    return _combine_sample_weights(sampletimes, weights)


class FaultDomain(object):
    """
    Defines the faults which will be sampled from in an approach.

    Attributes
    ----------
    fxns : dict
        Dict of fxns in the given Simulable (to simulate)
    faults : dict
        Dict of faults to inject in the simulable
    """

    def __init__(self, mdl):
        self.mdl = mdl
        self.fxns = mdl.get_fxns()
        self.faults = {}

    def __repr__(self):
        faultlist = [str(fault) for fault in self.faults]
        if len(faultlist) > 10:
            faultlist = faultlist[0:10] + ["...more"]
        modestr = "FaultDomain with faults:" + "\n -" + "\n -".join(faultlist)
        return modestr

    def add_fault(self, fxnname, faultmode, ind='', **kwargs):
        """
        Add a fault to the FaultDomain.

        Parameters
        ----------
        fxnname : str
            Name of the simulable to inject in
        faultmode : str
            Name of the faultmode to inject.
        ind : str
            If multiple of the same modes are to be in the FaultDomain, an index for
            those modes.

        Examples
        --------
        >>> exfd2 = FaultDomain(ExFxnArch())
        >>> exfd2.add_fault('ex_fxn', 'low', '10', disturbances={'s.x': 10.0})
        >>> exfd2.add_fault('ex_fxn', 'low', '15', disturbances={'s.x': 15.0})
        >>> exfd2.add_fault('ex_fxn', 'low')
        >>> exfd2
        FaultDomain with faults:
         -('ex_fxn', 'low', '10')
         -('ex_fxn', 'low', '15')
         -('ex_fxn', 'low')
        >>> [*exfd2.faults.values()]
        [Fault(prob=1.0, cost=0.0, phases=(), disturbances=(('s.x', 10.0),), units=sim), Fault(prob=1.0, cost=0.0, phases=(), disturbances=(('s.x', 15.0),), units=sim), Fault(prob=1.0, cost=0.0, phases=(), disturbances=(('s.x', 20.0),), units=sim)]
        """
        fault = self.mdl.get_fault(fxnname, faultmode, **kwargs)
        if not ind:
            self.faults[(fxnname, faultmode)] = fault
        else:
            self.faults[(fxnname, faultmode, ind)] = fault

    def add_fault_space(self, fxnname, faultmode, dist_ranges, n='all', seed=42,
                        prefix="", **kwargs):
        """
        Create a parametric space of disturbances for a given fault.

        Parameters
        ----------
        fxnname : str
            Name of the simulable to inject the fault in.
        faultmode : str
            Name of the fault mode (at simulable.m) to sample/parameterize. The fault
            must have been defined as a field in the Mode class.
        dist_ranges : dict
            Ranges for the mode disturbances, e.g. {'s.x': (0, 5)} to elicit ranges
            or {'s.x': {1,2,3}} for defined sets
            The input mapping and its sets are not modified.
        n : int, optional
            Max number of modes to generate. If more than this, the modes are sampled
            randomly. Limits at or above the number of combinations retain the full
            space. The default is 'all'.
        seed : int, optional
            Seed for sampling the modes (if limited). The default is 42.
        prefix : str, optional
            Prefix to differentiate different fault spaces. Default is ''.
        **kwargs : kwargs
            Keyword arguments to apply accross the faults.

        Examples
        --------
        >>> exfd2 = FaultDomain(ExFxnArch())
        >>> exfd2.add_fault_space('ex_fxn', 'low', {'s.x': (0, 10, 11)})
        >>> exfd2
        FaultDomain with faults:
         -('ex_fxn', 'low', '0')
         -('ex_fxn', 'low', '1')
         -('ex_fxn', 'low', '2')
         -('ex_fxn', 'low', '3')
         -('ex_fxn', 'low', '4')
         -('ex_fxn', 'low', '5')
         -('ex_fxn', 'low', '6')
         -('ex_fxn', 'low', '7')
         -('ex_fxn', 'low', '8')
         -('ex_fxn', 'low', '9')
         -...more
         >>> [f.disturbances[0][1] for f in exfd2.faults.values()]
         [np.float64(0.0), np.float64(1.0), np.float64(2.0), np.float64(3.0), np.float64(4.0), np.float64(5.0), np.float64(6.0), np.float64(7.0), np.float64(8.0), np.float64(9.0), np.float64(10.0)]
        """
        # Check if n is one of the required types.
        if not (isinstance(n, str) and n == 'all'):
            if (isinstance(n, (bool, np.bool_))
                    or not isinstance(n, (int, np.integer)) or n < 0):
                raise ValueError("n must be 'all' or a non-negative integer.")
            n = int(n)
            if n == 0:
                return
        
        # Work on owned sets before inserting the nominal-state sentinel.
        dist_ranges = {state: vals.copy() if isinstance(vals, set) else vals
                       for state, vals in dist_ranges.items()}
        
        # determine overall state combinations to sample from
        for state, vals in dist_ranges.items():
            if isinstance(vals, tuple):
                dist_ranges[state] = set(np.linspace(*vals))
            # nans added for nominal states to be included in combinations
            # (to remove at mode creation)
            dist_ranges[state].add(np.nan)  # used to represent nominal state
        dist_keys = [*dist_ranges.keys()]
        statecombos = [i for i in itertools.product(*dist_ranges.values())]

        # refine state combos given limited number to sample
        if type(n) is int and len(statecombos) > n:
            rng = np.random.default_rng(seed)
            full_list = [i for i, _ in enumerate(statecombos)]
            sample = rng.choice(full_list, size=n, replace=False)
            statecombos = [statecombos[i] for i in sample]

        # calculate notional probability given number of samples
        prob = kwargs.get('prob', 1/len(statecombos))
        loc_kwargs = {**kwargs, 'prob': prob}

        for comb_i, statecombo in enumerate(statecombos):
            disturbance = tuple([(dist_keys[i], sc) for i, sc in enumerate(statecombo)
                                 if not np.isnan(sc)])
            if disturbance:
                kwar = {**loc_kwargs, 'disturbances': disturbance}
                self.add_fault(fxnname, faultmode, ind=prefix+str(comb_i), **kwar)

    def add_faults(self, *faults):
        """
        Add multiple faults to the FaultDomain.

        Parameters
        ----------
        *faults : tuple
            Faults (simname, faultmode) to inject

        Examples
        --------
        >>> exfd = FaultDomain(ExFxnArch())
        >>> exfd.add_faults(("ex_fxn", "no_charge"))
        >>> exfd
        FaultDomain with faults:
         -('ex_fxn', 'no_charge')
        """
        for fault in faults:
            self.add_fault(fault[0], fault[1])

    def add_all(self):
        """
        Add all faults in the Simulable to the FaultDomain.

        Examples
        --------
        >>> exfd = FaultDomain(ExFxnArch())
        >>> exfd.add_all()
        >>> exfd
        FaultDomain with faults:
         -('exfxnarch.fxns.ex_fxn', 'low')
         -('exfxnarch.fxns.ex_fxn', 'no_charge')
         -('exfxnarch.fxns.ex_fxn', 'short')
         -('exfxnarch.fxns.ex_fxn2', 'low')
         -('exfxnarch.fxns.ex_fxn2', 'no_charge')
         -('exfxnarch.fxns.ex_fxn2', 'short')
        """
        faults = [(scope, mode)
                  for scope, mds in self.mdl.get_faults(only_present=False).items()
                  for mode in mds]
        self.add_faults(*faults)

    def add_all_modes(self, *modenames, exact=True):
        """
        Add all modes with the given modenames to the FaultDomain.

        Parameters
        ----------
        *modenames : str
            Names of the modes
        exact : bool, optional
            Whether the mode name must be an exact match. The default is True.
        """
        for modename in modenames:
            faults = [(scope, mode)
                      for scope, mds in self.mdl.get_faults(only_present=False).items()
                      for mode in mds if mode == modename]
            self.add_faults(*faults)

    def add_all_fxnclass_modes(self, *fxnclasses):
        """
        Add all modes corresponding to the given fxnclasses.

        Parameters
        ----------
        *fxnclasses : str
            Name of the fxnclass (e.g., "AffectDOF", "MoveWater")

        Examples
        --------
        >>> exfd = FaultDomain(ExFxnArch())
        >>> exfd.add_all_fxnclass_modes("ExampleFunction")
        >>> exfd
        FaultDomain with faults:
         -('ex_fxn', 'low')
         -('ex_fxn', 'no_charge')
         -('ex_fxn', 'short')
         -('ex_fxn2', 'low')
         -('ex_fxn2', 'no_charge')
         -('ex_fxn2', 'short')
        """
        for fxnclass in fxnclasses:
            faults = [(fxnname, mode)
                      for fxnname, fxn in self.mdl.fxns_of_class(fxnclass).items()
                      for mode in fxn.m.get_all_faultnames() if hasattr(fxn, 'm')]
            self.add_faults(*faults)

    def add_all_fxn_modes(self, *fxnnames):
        """
        Add all modes in the given simname.

        Parameters
        ----------
        *fxnnames : str
            Names of the functions (e.g., "affect_dof", "move_water").

        Examples
        --------
        >>> exfd = FaultDomain(ExFxnArch())
        >>> exfd.add_all_fxn_modes("ex_fxn2")
        >>> exfd
        FaultDomain with faults:
         -('exfxnarch.fxns.ex_fxn2', 'low')
         -('exfxnarch.fxns.ex_fxn2', 'no_charge')
         -('exfxnarch.fxns.ex_fxn2', 'short')
        """
        for fxnname in fxnnames:
            fxn = self.fxns[fxnname]
            faults = [(scope, mode)
                      for scope, modes in fxn.get_faults(only_present=False).items()
                      for mode in modes]
            self.add_faults(*faults)

    def add_singlecomp_modes(self, *fxns):
        """
        Add all single-component modes in functions.

        Parameters
        ----------
        *fxns : str
            Names of the functions containing the components.

        Examples
        --------
        >>> from fmdtools_examples.multirotor_drone.model_rural import Drone
        >>> fd = FaultDomain(Drone())
        >>> fd.add_singlecomp_modes("affect_dof")
        >>> fd
        FaultDomain with faults:
         -('drone.fxns.affect_dof.ca.comps.lf', 'ctlbreak')
         -('drone.fxns.affect_dof.ca.comps.lf', 'ctldn')
         -('drone.fxns.affect_dof.ca.comps.lf', 'ctlup')
         -('drone.fxns.affect_dof.ca.comps.lf', 'mechbreak')
         -('drone.fxns.affect_dof.ca.comps.lf', 'mechfriction')
         -('drone.fxns.affect_dof.ca.comps.lf', 'openc')
         -('drone.fxns.affect_dof.ca.comps.lf', 'propbreak')
         -('drone.fxns.affect_dof.ca.comps.lf', 'propstuck')
         -('drone.fxns.affect_dof.ca.comps.lf', 'propwarp')
         -('drone.fxns.affect_dof.ca.comps.lf', 'short')
        """
        if not fxns:
            fxns = tuple(self.fxns)
        for fxn in fxns:
            if hasattr(self.fxns[fxn], 'ca'):
                firstcomp = [*self.fxns[fxn].ca.comps.values()][0]
                fts = [(sc, fmode)
                       for sc, mds in firstcomp.get_faults(only_present=False).items()
                       for fmode in mds]
                self.add_faults(*fts)


exfd = FaultDomain(ExFxnArch())
exfd.add_all_modes("no_charge", "short")

exfd2 = FaultDomain(ExFxnArch())
exfd2.add_fault('ex_fxn', 'low', '10', disturbances={'s.x': 10.0})
exfd2.add_fault('ex_fxn', 'low', '15', disturbances={'s.x': 15.0})
exfd2.add_fault('ex_fxn', 'low')


class BaseSample():
    """
    Overarching sample class (for FaultSample and SampleApproach).

    Subclasses should have methods:
        - scenarios() for getting all scenarios from the sample
        - get_times() for getting all times from the sample
    """

    def get_scens(self, **kwargs):
        """
        Get scenarios with the values corresponding to **kwargs.

        Parameters
        ----------
        **kwargs : kwargs
            key-value pairs for the Scenario (e.g., fault='faultname')

        Returns
        -------
        scens : dict
            Dict of scenarios with the given properties.
        """
        scens = {i.name: i for i in self.scenarios()}
        for kwarg in kwargs:
            scens = {k: v for k, v in scens.items() if get_var(v, kwarg) == kwargs[kwarg]}
        return scens

    def get_scen_values(self, value):
        """
        Get a dict of information from the set of scenarios.

        Parameters
        ----------
        value : str
            Value or dot-separated path to get from the scenarios, using the
            same lookup as scenario filtering and grouping (e.g., 'p.gain').
        """
        return {scenname: get_var(scen, value)
                for scenname, scen in self.get_scens().items()}

    def get_metric(self, value, ids="all", **kwargs):
        """
        Get metrics from scenario(s).

        Parameters
        ----------
        value : str
            Scenario value to take the metric over.
        ids : list, optional
            List of scenarios to get the metric over. The default is "all".
        **kwargs : kwargs
            kwargs to calc_metric. Rate and weight mappings are aligned by
            selected scenario name; a missing selected key raises KeyError.
            Explicit arrays retain their supplied order.

        Returns
        -------
        metric : float
            Metric (by default, average) over the set of scenarios.

        Examples
        --------
        >>> exfs.get_metric("rate")
        np.float64(0.0)
        >>> exfs2 = copy.deepcopy(exfs)
        >>> exfs2.scenarios()[0].rate=2
        >>> exfs2.get_metric("rate", method="sum")
        np.float64(2.0)
        >>> exfs2.get_metric("rate", method="average")
        np.float64(0.25)
        """
        values = self.get_scen_values(value)
        if ids != "all":
            values = {name: val for name, val in values.items() if name in ids}
        for option in ("rates", "weights"):
            factors = kwargs.get(option)
            if isinstance(factors, Mapping):
                kwargs[option] = [factors[name] for name in values]
        data = np.array(list(values.values()))
        return calc_metric(data, **kwargs)

    def get_groups_scens(self, groupnames, groups):
        """
        Get scenarios related to the given groups.

        Parameters
        ----------
        groupnames : list
            List of scenario properties to group (e.g., 'obj'', 'fault')
        groups : list
            Groups to get e.g, [ ('fxnname1', 'fault1')]

        Returns
        -------
        scen_groups : dict
            dict of scenarios for each group with structure
            {(field1_val, field2_val) : [scenarios]}
        """
        scen_groups = {}
        for group in groups:
            group_kwargs = {groupname: group[i]
                            for i, groupname in enumerate(groupnames)}
            scen_groups[group] = list(self.get_scens(**group_kwargs))
        return scen_groups

    def group_scens(self, *groupnames):
        """
        Get the groups of scenario parameters corresponding to *groupnames.

        Parameters
        ----------
        *groupnames : str
            Fields of the scenarios to group. e.g., 'obj' or 'fault'

        Returns
        -------
        groups : list
            List of tuples corresponding to the groups
        """
        groups = list(set([tuple([get_var(v, groupname) for groupname in groupnames])
                           for v in self.scenarios()]))
        return groups

    def get_scen_groups(self, *groupnames):
        """
        Get all groups of scenarios grouped by *groupnames.

        Parameters
        ----------
        *groupnames : str
            Fields of the underlying scenarios in self.scenarios()

        Returns
        -------
        scen_groups : dict
            Dict of scenarios
        """
        groups = self.group_scens(*groupnames)
        return self.get_groups_scens(groupnames, groups)

    def num_scenarios(self):
        """Get the number of scenarios in the sample."""
        return len(self.scenarios())

    def named_scenarios(self):
        """Get dict of scenarios by name."""
        return {scen.name: scen for scen in self.scenarios()}

    def scen_names(self):
        """Get list of scen names."""
        return [s.name for s in self.scenarios()]


class FaultSample(BaseSample):
    """
    Defines a sample of a given faultdomain.

    Parameters
    ----------
    faultdomain: FaultDomain
        Domain of faults to sample from
    phasemap: PhaseMap, (optional)
        Phases of operation to sample over. The default model map uses both the
        model's phases and its timestep. Explicit maps retain their own timestep.

    Attributes
    ----------
    _scenarios : list
        List of scenarios to sample.
    _times : set
        Set of times where the scenarios will occur

    Examples
    --------
    >>> exfs = FaultSample(exfd)
    >>> exfs.add_fault_times([1, 2])
    >>> exfs
    FaultSample of scenarios: 
     - exfxnarch_fxns_ex_fxn_no_charge_t1
     - exfxnarch_fxns_ex_fxn_no_charge_t2
     - exfxnarch_fxns_ex_fxn2_no_charge_t1
     - exfxnarch_fxns_ex_fxn2_no_charge_t2
     - exfxnarch_fxns_ex_fxn_short_t1
     - exfxnarch_fxns_ex_fxn_short_t2
     - exfxnarch_fxns_ex_fxn2_short_t1
     - exfxnarch_fxns_ex_fxn2_short_t2
    """

    def __init__(self, faultdomain, phasemap={}, def_mdl_phasemap=True):
        self.faultdomain = faultdomain
        if not phasemap and def_mdl_phasemap:
            phasemap = PhaseMap(faultdomain.mdl.sp.phases,
                                dt=faultdomain.mdl.sp.dt)
        self.phasemap = phasemap
        self._scenarios = []
        self._times = set()

    def __repr__(self):
        scens = self.scen_names()
        tot = len(scens)
        if tot > 10:
            scens = scens[0:10]+["... (" + str(tot) + " total)"]
        rep = "FaultSample of scenarios: " + "\n - " + "\n - ".join(scens)
        return rep

    def prune_scenarios(self, scen_var='rate', comparator=np.greater, value=0.0):
        """
        Prune scenarios and retain only their injection times.

        Parameters
        ----------
        scen_var : str, optional
            Variable to prune. The default is 'rate'.
        comparator : method, optional
            Numpy method. The default is np.greater_equal.
        value : float, optional
            Value to compare against. The default is 0.0.
        """
        self._scenarios = [scen for scen in self._scenarios
                           if comparator(get_var(scen, scen_var), value)]
        self._times = {time for scen in self._scenarios for time in scen.times}

    def get_times(self):
        """Get all sampled times."""
        return list(self._times)

    def scenarios(self):
        """Get all sampled scenarios."""
        return [*self._scenarios]

    def _get_fault_args(self, faulttup, kwargs):
        """Separate rate inputs from the definition to install at injection."""
        if len(faulttup) == 2 and faulttup not in self.faultdomain.faults:
            return {}, kwargs

        scope, name = faulttup[:2]
        fault = self.faultdomain.faults[faulttup]
        mode = self.faultdomain.mdl._get_fault_mode(scope)
        field = 'fault_' + name
        default = mode.get_fault(name)
        if field in mode.__fields__:
            if len(faulttup) > 2 or kwargs or fault != default:
                params = fault.asdict()
                # A dictionary field takes a conditional probability. The mode
                # multiplies it by failrate on both lookup and injection.
                if isinstance(getattr(mode, field), dict) and mode.failrate:
                    params['prob'] /= mode.failrate
                return {}, {**params, **kwargs}
        else:
            # Class constants can be activated by name but cannot be replaced.
            cost = kwargs.pop('cost', fault.cost)
            disturbances = kwargs.pop('disturbances', fault.disturbances)
            if isinstance(disturbances, dict):
                disturbances = tuple(disturbances.items())
            if cost != default.cost or disturbances != default.disturbances:
                raise ValueError(f"Declare {field} as a mode field to override "
                                 "its cost or disturbances.")

        rates = dict(prob=fault.prob, phases=fault.phases, units=fault.units)
        if 'prob' not in kwargs:
            # The stored probability already includes the mode failure rate.
            rates['failrate'] = 1.0
        for key in ('prob', 'phases', 'units', 'failrate'):
            if key in kwargs:
                rates[key] = kwargs.pop(key)
        return rates, kwargs

    def add_single_fault_scenario(self, faulttup, time, weight=1.0, **kwargs):
        """
        Add a single fault scenario to the list of scenarios.

        Parameters
        ----------
        faulttup : tuple
            Fault to add ('blockname', 'faultname').
        time : float
            Time of the fault scenario.
        weight : float, optional
            Weighting factor for the scenario rate. The default is 1.0.
        kwargs : kwargs
            Explicit arguments override the domain's rate parameters. A direct
            call for an unregistered pair uses the model defaults. Cost and
            disturbance changes require a runtime field on the mode.

        Examples
        --------
        >>> from fmdtools_examples.multirotor_drone.model_rural import Drone
        >>> mdl = Drone()
        >>> fd = FaultDomain(mdl)
        >>> fd.add_fault("affect_dof.ca.comps.rf", "propwarp")
        >>> fs = FaultSample(fd, phasemap=PhaseMap({"on": [0, 2], "off": [3, 5]}))
        >>> fs.add_single_fault_scenario(("affect_dof.ca.comps.rf", "propwarp"), 5)
        >>> fs
        FaultSample of scenarios: 
         - affect_dof_ca_comps_rf_propwarp_t5
        >>> fs2 = FaultSample(exfd2)
        >>> fs2.add_single_fault_scenario(('ex_fxn', 'low', '15'), 5)
        >>> fs2.scenarios()
        [SingleFaultScenario(sequence={5.0: Injection(faults={'ex_fxn': {'low': {'prob': np.float64(1.0), 'cost': np.float64(0.0), 'phases': (), 'disturbances': (('s.x', 15.0),), 'units': np.str_('sim')}}}, disturbances={})}, times=(5,), obj='ex_fxn', fault='low', rate=np.float64(1.0), name='ex_fxn_low_15_t5', time=5, phase='na')]
        """
        rate_kwargs, kwargs = self._get_fault_args(faulttup, kwargs)
        rate_maps = getattr(self, '_rate_phasemaps', {})
        scen = SingleFaultScenario.from_fault(faulttup, time, mdl=self.faultdomain.mdl,
                                              weight=weight, phasemap=self.phasemap,
                                              rate_phasemap=rate_maps.get(faulttup),
                                              rate_kwargs=rate_kwargs, **kwargs)
        self._times.add(time)
        self._scenarios.append(scen)

    def add_joint_fault_scenario(self, faulttups, time, weight=1.0, baserate='ind',
                                 p_cond=1.0):
        """
        Add a joint fault scenario using this sample's phase map.

        Phase-dependent opportunities and exposure times follow the same map as
        single-fault scenarios.

        Parameters
        ----------
        faulttups : tuple
            Faults to add (('blockname', 'faultname'), ('blockname2', 'faultname2')).
        time : float
            Time of the fault scenario.
        weight : float, optional
            Weighting factor for the scenario rate. The default is 1.0.
        baserate : str/tuple
            Fault (fxn, mode) to get base rate for the scenario from (for joint faults).
            Default is 'ind' which calculates the rate as independent (rate1*rate2*...).
            Can also be 'max', which uses the max fault likelihood.
        p_cond : float
            Conditional fault probability for joint fault modes. Used if not using
            independent base rate assumptions to calculate. Default is 1.0.

        Examples
        --------
        >>> from fmdtools_examples.multirotor_drone.model_rural import Drone
        >>> fd = FaultDomain(Drone())
        >>> fd.add_fault("affect_dof.ca.comps.rf", "propwarp")
        >>> fd.add_fault("affect_dof.ca.comps.lf", "propwarp")
        >>> fs = FaultSample(fd, phasemap=PhaseMap({"on": [0, 2], "off": [3, 5]}))
        >>> fs.add_joint_fault_scenario((("affect_dof.ca.comps.rf", "propwarp"),("affect_dof.ca.comps.lf", "propwarp")), 5)
        >>> fs
        FaultSample of scenarios: 
         - affect_dof_ca_comps_rf_propwarp__affect_dof_ca_comps_lf_propwarp_t5
        >>> fs.scenarios()[0].sequence[5].faults
        {'affect_dof.ca.comps.rf': ['propwarp'], 'affect_dof.ca.comps.lf': ['propwarp']}
        >>> fs.add_single_fault_scenario(("affect_dof.ca.comps.rf", "propwarp"), 5)
        >>> fs.add_single_fault_scenario(("affect_dof.ca.comps.lf", "propwarp"), 5)
        >>> fs.scenarios()[0].rate == fs.scenarios()[1].rate*fs.scenarios()[2].rate
        np.True_
        """
        self._times.add(time)
        scen = JointFaultScenario.from_faults(faulttups, time, mdl=self.faultdomain.mdl,
                                              weight=weight, baserate=baserate,
                                              p_cond=p_cond, phasemap=self.phasemap,
                                              rate_phasemaps=getattr(
                                                  self, '_rate_phasemaps', None))
        self._scenarios.append(scen)

    def add_fault_times(self, times, weights=[], n_joint=1, **joint_kwargs):
        """
        Add all single-fault scenarios to the list of scenarios at the given times.

        Parameters
        ----------
        times : list
            List of times.
        weights : list, optional
            Weight factors corresponding to the times. Lists, tuples and arrays
            are supported, including explicit zero weights. An empty sequence
            or None selects implicit phase weights. The default is [].
        n_joint : int
            Number of joint fault modes.
        **joint_kwargs : kwargs
            baserate and p_cond arguments to add_joint_fault_scenario.

        Examples
        --------
        >>> from fmdtools_examples.multirotor_drone.model_rural import Drone
        >>> mdl = Drone()
        >>> fd = FaultDomain(mdl)
        >>> fd.add_fault("affect_dof.ca.comps.rf", "propwarp")
        >>> fs = FaultSample(fd, phasemap=PhaseMap({"on": [0, 2], "off": [3, 5]}))
        >>> fs.add_fault_times([1,2,3])
        >>> fs
        FaultSample of scenarios: 
         - affect_dof_ca_comps_rf_propwarp_t1
         - affect_dof_ca_comps_rf_propwarp_t2
         - affect_dof_ca_comps_rf_propwarp_t3
         >>> fd.add_fault("affect_dof.ca.comps.lf", "propwarp")
         >>> fd.add_fault("affect_dof.ca.comps.rr", "propwarp")
         >>> fs = FaultSample(fd)
         >>> fs.add_fault_times([5], n_joint=2)
         >>> fs
         FaultSample of scenarios: 
          - affect_dof_ca_comps_rf_propwarp__affect_dof_ca_comps_lf_propwarp_t5
          - affect_dof_ca_comps_rf_propwarp__affect_dof_ca_comps_rr_propwarp_t5
          - affect_dof_ca_comps_lf_propwarp__affect_dof_ca_comps_rr_propwarp_t5
         >>> fs = FaultSample(fd)
         >>> fs.add_fault_times([5], n_joint=3)
         >>> fs
         FaultSample of scenarios: 
          - affect_dof_ca_comps_rf_propwarp__affect_dof_ca_comps_lf_propwarp__affect_dof_ca_comps_rr_propwarp_t5
        """
        has_weights = weights is not None and len(weights) > 0
        jointfaults = itertools.combinations(self.faultdomain.faults, n_joint)
        for faulttups in jointfaults:
            for i, time in enumerate(times):
                if has_weights:
                    weight = weights[i]
                elif self.phasemap:
                    phase_samples = self.phasemap.calc_samples_in_phases(*times)
                    phase = self.phasemap.find_base_phase(time)
                    weight = 1/phase_samples[phase]
                else:
                    weight = 1.0
                if n_joint == 1:
                    self.add_single_fault_scenario(faulttups[0], time, weight=weight)
                else:
                    self.add_joint_fault_scenario(faulttups, time, weight=weight,
                                                  **joint_kwargs)

    def add_fault_phases(self, *phases_to_sample, method='even', args=(1,),
                         phase_methods={}, phase_args={},
                         n_joint=1, **joint_kwargs):
        """
        Sample scenarios in the given phases using a set sampling method.

        Without a phase map, sample the configured model start-to-end interval
        at its timestep rather than assuming the simulation starts at zero.

        Parameters
        ----------
        *phases_to_sample : str
            Names of phases to sample. If no
        method : str, optional
            'even', 'quad', 'all', which selects whether to use sample_times_even or
            sample_times_quad, or gets all times, respectively. The default is 'even'.
        args : tuple, optional
            Arguments to the sampling method. The default is (1,).
        phase_methods : dict, optional
            Method ('even' or 'quad') to use of individual phases (if not default).
            The default is {}.
        phase_args : dict, optional
            Method args to use for individual phases (if not default).
            The default is {}.
        n_joint : int
            Number of joint fault modes to include in sample.
        **joint_kwargs : kwargs
            baserate and p_cond arguments to add_joint_fault_scenario.

        Examples
        --------
        >>> from fmdtools_examples.multirotor_drone.model_rural import Drone
        >>> mdl = Drone()
        >>> fd = FaultDomain(mdl)
        >>> fd.add_fault("affect_dof.ca.comps.rf", "propwarp")
        >>> fs = FaultSample(fd, phasemap=PhaseMap({"on": [0, 2], "off": [3, 5]}))
        >>> fs.add_fault_phases("off")
        >>> fs
        FaultSample of scenarios: 
         - affect_dof_ca_comps_rf_propwarp_t4p0
        """
        if self.phasemap:
            phasetimes = self.phasemap.get_sample_times(*phases_to_sample)
        else:
            interval = [self.faultdomain.mdl.sp.start_time,
                        self.faultdomain.mdl.sp.end_time]
            tstep = self.faultdomain.mdl.sp.dt
            phasetimes = {'phase': gen_timerange(interval[0], interval[-1], tstep)}

        for phase, times in phasetimes.items():
            loc_method = phase_methods.get(phase, method)
            loc_args = phase_args.get(phase, args)
            if loc_method == 'even':
                sampletimes, weights = sample_times_even(times, *loc_args,
                                                         dt=self.faultdomain.mdl.sp.dt)
            elif loc_method == 'quad':
                sampletimes, weights = sample_times_quad(times, *loc_args)
            elif loc_method == 'all':
                sampletimes = times
                weights = [1/len(sampletimes) for i in sampletimes]
            else:
                raise Exception("Invalid method: "+loc_method)
            self.add_fault_times(sampletimes, weights, n_joint=n_joint, **joint_kwargs)


exfs = FaultSample(exfd)
exfs.add_fault_times([1, 2])


class _ProjectedRatePhaseMap(PhaseMap):
    """
    Project a phasemap from a joint PhaseMap over a given source phasemap.

    Uses a joint interval's exposure with the source fault's opportunity phase.
    """

    def __init__(self, joint, source):
        super().__init__(joint.phases, dt=joint.dt)
        self._source = source

    def find_base_phase(self, time):
        """Return the source label to get the corresponding phase in the source."""
        return self._source.find_base_phase(time)


class JointFaultSample(FaultSample):
    """FaultSample for faults in multiple faultdomains and phasemaps."""

    def __init__(self, *faultdomains, phasemaps=[], def_mdl_phasemap=True):
        joint_domain = FaultDomain(faultdomains[0].mdl)
        for faultdomain in faultdomains:
            joint_domain.faults.update(faultdomain.faults)
        phasemap = join_phasemaps(*phasemaps) if phasemaps else {}
        super().__init__(joint_domain, phasemap=phasemap,
                         def_mdl_phasemap=def_mdl_phasemap)
        # Joint phase tuples describe intersections, but each fault's opportunity
        # vector names phases in its own source map. Keep the intersection length.
        self._rate_phasemaps = {}
        if phasemaps and len(phasemaps) in (1, len(faultdomains)):
            for index, domain in enumerate(faultdomains):
                source = phasemaps[min(index, len(phasemaps)-1)]
                projected = _ProjectedRatePhaseMap(self.phasemap, source)
                for faulttup, fault in domain.faults.items():
                    # Preserve explicit opportunity factors keyed by joined phases.
                    uses_joint_labels = any(phase in self.phasemap.phases
                                            for phase, _ in fault.phases)
                    self._rate_phasemaps[faulttup] = (
                        self.phasemap if uses_joint_labels else projected
                    )


class SampleApproach(BaseSample):
    """
    Class for defining an agglomeration of fault samples accross an entire model.

    Attributes
    ----------
    mdl : Simulable
        Model
    phasemaps : dict
        Dict of phasemaps {'phasemapname': PhaseMap} which map to the various objects
        of the model.
    faultdomains : dict
        Dict of the faultdomains to sample {'domainname': FaultDomain}
    faultsamples: dict
        Dict of the FaultSamples making up the approach {'samplename': FaultSample}
    """

    def __init__(self, mdl, phasemaps=None, def_mdl_phasemap=True):
        """Own the map registry while preserving supplied PhaseMap objects."""
        self.mdl = mdl
        self.phasemaps = {} if phasemaps is None else dict(phasemaps)
        if def_mdl_phasemap:
            self.phasemaps['mdl'] = PhaseMap(self.mdl.sp.phases, dt=self.mdl.sp.dt)
        self.faultdomains = {}
        self.faultsamples = {}

    def __repr__(self):
        fd_str = ", ".join(self.faultdomains)
        fs_str = ", ".join(self.faultsamples)
        rep = "SampleApproach for " + self.mdl.name + " with:" +\
            " \n faultdomains: " + fd_str +\
            "\n faultsamples: " + fs_str
        return rep

    def add_faultdomain(self, name, add_method, *args, **kwargs):
        """
        Instantiate and associates a FaultDomain with the SampleApproach.

        Parameters
        ----------
        name : str
            Name to give the faultdomain (in faultdomains).
        add_method : str
            Method to add faults to the faultdomain with
            (e.g., to call Faultdomain.add_all, use "all")
        *args : args
            Arguments to add_method.
        **kwargs : kwargs
            Keyword arguments to add_method

        Examples
        --------
        >>> from fmdtools_examples.multirotor_drone.model_rural import Drone
        >>> s = SampleApproach(Drone())
        >>> s.add_faultdomain("all_faults", "all")
        >>> s
        SampleApproach for drone with: 
         faultdomains: all_faults
         faultsamples: 
        >>> s.faultdomains['all_faults']
        FaultDomain with faults:
         -('drone.fxns.manage_health', 'lostfunction')
         -('drone.fxns.store_ee', 'lowcharge')
         -('drone.fxns.store_ee', 'nocharge')
         -('drone.fxns.store_ee.ca.comps.s1p1', 'break')
         -('drone.fxns.store_ee.ca.comps.s1p1', 'degr')
         -('drone.fxns.store_ee.ca.comps.s1p1', 'lowcharge')
         -('drone.fxns.store_ee.ca.comps.s1p1', 'nocharge')
         -('drone.fxns.store_ee.ca.comps.s1p1', 'short')
         -('drone.fxns.dist_ee', 'break')
         -('drone.fxns.dist_ee', 'degr')
         -...more
        """
        faultdomain = FaultDomain(self.mdl)
        meth = getattr(faultdomain, 'add_'+add_method)
        meth(*args, **kwargs)
        self.faultdomains[name] = faultdomain

    def add_faultsample(self, name, add_method, faultdomains, *args, phasemap={},
                        **kwargs):
        """
        Instantiate and associate a FaultSample with the SampleApproach.

        Parameters
        ----------
        name : str
            Name for the faultsample.
        add_method : str
            Method to add scenarios to the FaultSample with.
            (e.g., to call Faultdomain.add_fault_times, use "fault_times")
        faultdomains : str or list
            Registered domain name or list of names. Multiple names construct a
            JointFaultSample from those domains and the selected phase maps.
        *args : args
            args to add_method.
        phasemap : str/PhaseMap/dict/tuple, optional
            Phasemap to instantiate the FaultSample with. If a dict/tuple is provided,
            uses a PhaseMap with the dict/tuple as phases. The default is {}.
            If a list, passes to JointFaultSample
        **kwargs : kwargs
            add_method kwargs.

        Examples
        --------
        >>> from fmdtools_examples.multirotor_drone.model_rural import Drone
        >>> s = SampleApproach(Drone())
        >>> s.add_faultdomain("all_faults", "all")
        >>> s.add_faultsample("start_times", "fault_times", "all_faults", [1,3,4])
        >>> s
        SampleApproach for drone with: 
         faultdomains: all_faults
         faultsamples: start_times
        >>> s.faultsamples['start_times']
        FaultSample of scenarios: 
         - drone_fxns_manage_health_lostfunction_t1
         - drone_fxns_manage_health_lostfunction_t3
         - drone_fxns_manage_health_lostfunction_t4
         - drone_fxns_store_ee_lowcharge_t1
         - drone_fxns_store_ee_lowcharge_t3
         - drone_fxns_store_ee_lowcharge_t4
         - drone_fxns_store_ee_nocharge_t1
         - drone_fxns_store_ee_nocharge_t3
         - drone_fxns_store_ee_nocharge_t4
         - drone_fxns_store_ee_ca_comps_s1p1_break_t1
         - ... (171 total)
        """
        if type(phasemap) is str:
            phasemap = self.phasemaps[phasemap]
        elif isinstance(phasemap, PhaseMap) or not phasemap:
            phasemap = phasemap
        elif isinstance(phasemap, dict) or isinstance(phasemap, tuple):
            phasemap = PhaseMap(phasemap)
        elif isinstance(phasemap, list):
            phasemap = [self.phasemaps[ph] for ph in phasemap]
        else:
            raise Exception("Invalid arg for phasemap: "+str(phasemap))
        if type(faultdomains) is list:
            if len(faultdomains) > 1:
                domains = [self.faultdomains[name] for name in faultdomains]
                maps = phasemap if isinstance(phasemap, list) else (
                    [phasemap] if phasemap else [])
                faultsample = JointFaultSample(*domains, phasemaps=maps)
            else:
                faultsample = FaultSample(self.faultdomains[faultdomains[0]], phasemap)
        else:
            faultsample = FaultSample(self.faultdomains[faultdomains], phasemap)
        meth = getattr(faultsample, 'add_'+add_method)
        meth(*args, **kwargs)
        self.faultsamples[name] = faultsample

    def add_faultdomains(self, **faultdomains):
        """
        Add dict of faultdomains to the SampleApproach.

        Parameters
        ----------
        **faultdomains : tuple
            FaultDomains to add to the SampleApproach and their arguments.
            Has structure::
            {'fd_name': (*args, **kwargs)}
            where args and kwargs are arguments/kwargs to SampleApproach.add_faultdomain
            (after name).
        """
        for fd in faultdomains:
            self.add_faultdomain(fd, *faultdomains[fd][0], **faultdomains[fd][1])

    def add_faultsamples(self, **faultsamples):
        """
        Add dict of faultsamples to the SampleApproach.

        Parameters
        ----------
        **faultsamples : tuple
            FaultSamples to add to othe SampleApproach and their arguments.
            Has structure::
            fs_name = (*args, **kwargs)}
            where args and kwargs are arguments/kwargs to SampleApproach.add_faultsample
            (after name).
        """
        for fs in faultsamples:
            self.add_faultsample(fs, *faultsamples[fs][0], **faultsamples[fs][1])

    def get_times(self):
        """Get all sampletimes covered by the SampleApproach."""
        return list(set(np.concatenate([list(samp.get_times())
                                        for samp in self.faultsamples.values()])))

    def scenarios(self):
        """Get all scenarios in the SampleApproach."""
        return [scen for faultsample in self.faultsamples.values()
                for scen in faultsample.scenarios()]

    def prune_scenarios(self, scen_var='rate', comparator=np.greater, value=0.0):
        """
        Prune scenarios from the FaultSample.

        Parameters
        ----------
        scen_var : str, optional
            Variable to prune. The default is 'rate'.
        comparator : method, optional
            Numpy method. The default is np.greater_equal.
        value : float, optional
            Value to compare against. The default is 0.0.
        """
        for fs in self.faultsamples.values():
            fs.prune_scenarios(scen_var=scen_var, comparator=comparator, value=value)


class ParameterSample(BaseSample):
    """
    Class for sampling parameters and other immutable model attributes.

    ...

    Attributes
    ----------
    seed : int
        Seed for random sampling.
    seedsequence : np.ramdom.SeedSequence
        Corresponding seed sequence
    sp : dict
        Non-default SimParam arguments
    t : dict
        Non-default Time arguments.
    paramdomain: ParamDomain
        Parameter domain object to sample
    """

    def __init__(self, paramdomain=None, seed=None, sp=None, t=None):
        """Initialize a sample with independent defaults.

        Omitted domains and simulation settings are created for this instance.
        Explicitly supplied objects retain their existing shared-reference behavior.
        """
        self.seed = seed
        self.seedsequence = np.random.SeedSequence(seed)
        self.sp = {} if sp is None else sp
        self.t = {} if t is None else t
        self.paramdomain = (ParameterDomain(Parameter) if paramdomain is None
                            else paramdomain)
        self._scenarios = []

    def __repr__(self):
        scens = self.scen_names()
        tot = len(scens)
        if tot > 10:
            scens = scens[0:10]+["... (" + str(tot) + " total)"]
        rep = "ParameterSample of scenarios:" + "\n - " + "\n - ".join(scens)
        return rep

    def scenarios(self):
        """Return list of scenarios that make up the ParameterSample."""
        return [*self._scenarios]

    def add_variable_scenario(self, *x, seed=False, sp={}, t={}, weight=1.0, name='var',
                              inputparams={}):
        """
        Add a scenario to the ParamSample.

        Parameters
        ----------
        *x : vars
            Values of the variables defined in the parameter domain.
        seed : int, optional
            Seed to include in the ParameterScenario, including zero. False
            (the default) or None uses the sample seed when one is configured.
        sp : dict, optional
            SimParam arguments to the ParameterScenario. The default is {}.
        t : dict, optional
            Time arguments to the ParameterScenario. The default is {}
        weight : float, optional
            Weight (probability) allocated to the scenario. The default is 1.0.
        name : str, optional
            Name to assign the scenario. The default is 'param'.
        inputparams : dict, optional
            Input parameters (if different from Parameter input).

        Examples
        --------
        >>> ex_ps = ParameterSample(expd)
        >>> ex_ps.add_variable_scenario(1, 2)
        >>> ex_ps
        ParameterSample of scenarios:
         - var_0
        >>> ex_ps.scenarios()[0].p['z']
        20
        >>> ex_ps.scenarios()[0].p['y']
        1
        >>> ex_ps.scenarios()[0].p['x']
        2
        """
        param_args = self.paramdomain.get_param_kwargs(*x)
        if seed is not False and seed is not None:
            r = {'seed': seed}
        elif self.seed is not False and self.seed is not None:
            r = {'seed': self.seed}
        else:
            r = {}
        if not sp:
            sp = self.sp
        if not t:
            t = self.t
        name = name+"_"+str(len(self.scenarios()))
        if not inputparams:
            inputparams = {i: x[i] for i in range(len(x))}

        scen = ParameterScenario(p=param_args,
                                 r=r,
                                 sp=sp,
                                 t=t,
                                 prob=weight,
                                 name=name,
                                 inputparams=inputparams)
        self._scenarios.append(scen)

    def add_variable_replicates(self, x_combos, replicates=1, seed_comb='shared',
                                name='var', weight=1.0):
        """
        Add replicates for the given cominations of variables.

        Parameters
        ----------
        x_combos : list
            List of combinations of variable values. [x_1, x_2...]. If empty, the
            default values of x are used.
        replicates : int, optional
            Number of replicates to add of the variable. The default is 1.
        seed_comb : str, optional
            How to combine seeds ('shared' or 'independent'). 'shared' uses the same
            seed for each value while 'independent' uses different seeds over all
            variable values, including one replicate per value. A single total
            scenario retains the sample seed. The default is 'shared'.
        name : str, optional
            Name prefix for the set of replicates. The default is 'var'.
        weight : float, optional
            Total weight for the replicates (i.e., total probability to divide between
            samples). The default is 1.0.

        Examples
        --------
        >>> ex_ps = ParameterSample(expd)
        >>> ex_ps.add_variable_replicates([[1,1], [2,2]])
        >>> ex_ps
        ParameterSample of scenarios:
         - rep0_var_0
         - rep0_var_1
        >>> scen0 =ex_ps.scenarios()[0]
        >>> scen0.prob
        0.5
        >>> scen0.p['x']
        1
        >>> scen0.p['y']
        1
        >>> scen0.inputparams
        {0: 1, 1: 1}
        >>> scen1 =ex_ps.scenarios()[1]
        >>> scen1.prob
        0.5
        >>> scen1.p['x']
        2
        >>> scen1.p['y']
        2
        >>> scen1.inputparams
        {0: 2, 1: 2}
        """
        if len(x_combos) == 0:
            x_combos = [self.paramdomain.get_x_defaults()]
        n_scens = replicates * len(x_combos)
        weight = weight/n_scens
        if seed_comb == 'shared' and replicates > 1:
            seeds = self.seedsequence.generate_state(replicates)
        elif seed_comb == 'independent' and n_scens > 1:
            seeds = self.seedsequence.generate_state(n_scens)
        else:
            seeds = []
        scen_num = 0
        for x_combo in x_combos:
            for i in range(replicates):
                if replicates > 1 and (seed_comb == 'shared'):
                    seed = seeds[i]
                elif n_scens > 1 and (seed_comb == 'independent'):
                    seed = seeds[scen_num]
                else:
                    seed = False
                loc_name = "rep" + str(i) + "_" + name
                self.add_variable_scenario(*x_combo, name=loc_name,
                                           weight=weight, seed=seed)
                scen_num += 1

    def add_variable_ranges(self, combmethod='product', comb_kwargs={},
                            n_samp=False, name='range', **rep_kwargs):
        """
        Combine and add a set of ranges to the ParamSample.

        Parameters
        ----------
        combmethod : str, optional
            Name of the combination method ('product', 'orthogonal', 'random') for the
            class. The default is 'product'.
        comb_kwargs : dict, optional
            Keyword arguments to the self.combine_methodname. The default is {}.
        n_samp : int, optional
            Number of values to randomly sample from the set of combinations.
            The default is False, which samples all.
        name : str, optional
            Name for the range. The default is 'range'.
        **rep_kwargs : kwargs
            kwargs to add_variable_replicates (seed, weight, etc.).

        Examples
        --------
        >>> ex_ps = ParameterSample(expd)
        >>> ex_ps.add_variable_ranges()
        >>> ex_ps
        ParameterSample of scenarios:
         - rep0_range_0
         - rep0_range_1
         - rep0_range_2
         - rep0_range_3
         - rep0_range_4
         - rep0_range_5
         - rep0_range_6
         - rep0_range_7
         - rep0_range_8
         - rep0_range_9
         - ... (44 total)

        >>> ex_ps2 = ParameterSample(expd)
        >>> ex_ps2.add_variable_ranges(n_samp=5)
        >>> ex_ps2
        ParameterSample of scenarios:
         - rep0_range_0
         - rep0_range_1
         - rep0_range_2
         - rep0_range_3
         - rep0_range_4
        """
        if combmethod == 'product':
            x_combos = self.combine_product(**comb_kwargs)
        elif combmethod == 'orthogonal':
            x_combos = self.combine_orthogonal(**comb_kwargs)
        elif combmethod == 'random':
            x_combos = self.combine_random(**comb_kwargs)
        else:
            raise Exception("Invalid method: " + combmethod)
        if n_samp:
            rng = np.random.default_rng(self.seed)
            # Sample row indices so mixed parameter types are not coerced.
            indices = rng.choice(len(x_combos), n_samp)
            x_combos = [x_combos[i] for i in indices]

        self.add_variable_replicates(x_combos, name=name, **rep_kwargs)

    def combine_product(self, resolution=1, resolutions={}):
        """
        Find all combinations of possible range values.

        Parameters
        ----------
        resolution : float, optional
            Default resolution for the ranges. The default is 1.
        resolutions : dict, optional
            Resolution for each individual range if not default. The default is {}.

        Returns
        -------
        x_combos : list
            List of combinations of x.

        Examples
        --------
        >>> ex_ps = ParameterSample(expd, seed=1)
        >>> ex_ps.combine_product()
        [(1.0, np.int64(0)), (1.0, np.int64(1)), (1.0, np.int64(2)), (1.0, np.int64(3)), (1.0, np.int64(4)), (1.0, np.int64(5)), (1.0, np.int64(6)), (1.0, np.int64(7)), (1.0, np.int64(8)), (1.0, np.int64(9)), (1.0, np.int64(10)), (2.0, np.int64(0)), (2.0, np.int64(1)), (2.0, np.int64(2)), (2.0, np.int64(3)), (2.0, np.int64(4)), (2.0, np.int64(5)), (2.0, np.int64(6)), (2.0, np.int64(7)), (2.0, np.int64(8)), (2.0, np.int64(9)), (2.0, np.int64(10)), (3.0, np.int64(0)), (3.0, np.int64(1)), (3.0, np.int64(2)), (3.0, np.int64(3)), (3.0, np.int64(4)), (3.0, np.int64(5)), (3.0, np.int64(6)), (3.0, np.int64(7)), (3.0, np.int64(8)), (3.0, np.int64(9)), (3.0, np.int64(10)), (4.0, np.int64(0)), (4.0, np.int64(1)), (4.0, np.int64(2)), (4.0, np.int64(3)), (4.0, np.int64(4)), (4.0, np.int64(5)), (4.0, np.int64(6)), (4.0, np.int64(7)), (4.0, np.int64(8)), (4.0, np.int64(9)), (4.0, np.int64(10))]
        """
        var_iters = self.paramdomain.get_var_iters(resolution, resolutions=resolutions)
        x_combos = [*itertools.product(*var_iters.values())]
        return x_combos

    def combine_orthogonal(self, resolution=1, resolutions={}):
        """
        Create combinations of orthogonal arrays from the parameter domain.

        Parameters
        ----------
        resolution : float, optional
            Default resolution for the ranges. The default is 1.
        resolutions : dict, optional
            Resolution for each individual range if not default. The default is {}.

        Returns
        -------
        x_combos : list
            List of combinations of x.

        Examples
        --------
        >>> ex_ps = ParameterSample(expd, seed=1)
        >>> ex_ps.combine_orthogonal()
        [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [4.0, 1.0], [3.0, np.int64(0)], [3.0, np.int64(1)], [3.0, np.int64(2)], [3.0, np.int64(3)], [3.0, np.int64(4)], [3.0, np.int64(5)], [3.0, np.int64(6)], [3.0, np.int64(7)], [3.0, np.int64(8)], [3.0, np.int64(9)], [3.0, np.int64(10)]]
        """
        var_iters = self.paramdomain.get_var_iters(resolution, resolutions=resolutions)
        x_def = self.paramdomain.get_x_defaults()
        x_combos = combine_orthogonal(x_def, var_iters.values())
        return x_combos

    def combine_random(self, num_combos=1):
        """
        Create combinations of random variables from the parameter domain.

        Parameters
        ----------
        num_combos : int, optional
            Number of combinations. The default is 1.

        Returns
        -------
        x_combos : list
            List of list of combinations.

        Examples
        --------
        >>> ex_ps = ParameterSample(expd, seed=1)
        >>> ex_ps.combine_random(1)
        [[2.0, 9.504636963259353]]
        """
        ranges = self.paramdomain.variables.values()
        x_combos = combine_random(ranges, seed=self.seed, num_combos=num_combos)
        return x_combos


def combine_random(ranges, seed=None, num_combos=1):
    """
    Create random lists from the given ranges.

    Discrete choices retain their original values and types, including tuples.

    Parameters
    ----------
    ranges : list
        List of potential values (sets) or limits (tuples).
    seed : seed, optional
        Seed to sample with. The default is 0.
    num_combos : int, optional
        Number of combinations to sample. The default is 1.

    Returns
    -------
    x_combos : list
        List of potential combinations.

    Examples
    --------
    >>> x_comb = combine_random([{1,2,3}, (0, 1)])
    >>> x_comb[0][0] in {1, 2, 3}
    True
    >>> 0 <= x_comb[0][1] <= 1
    True
    """
    rng = np.random.default_rng(seed)
    x_combos = []
    for i in range(num_combos):
        x = []
        for ran in ranges:
            if type(ran) is set:
                # Choose an index so heterogeneous options are not coerced.
                options = list(ran)
                x.append(options[rng.choice(len(options))])
            elif type(ran) is tuple:
                x.append(rng.uniform(ran[0], ran[-1]))
            else:
                raise Exception("invalid range: " + str(ran))
        x_combos.append(x)
    return x_combos


class ParameterResultSample(ParameterSample):
    """
    Class for sampling parameters from Results.

    Parameters
    ----------
    vars : tuple
        Variables to sample from the Result.
    res_to_sample : Result
        Subset of input result associated with the variables/groups to sample.

    Examples
    --------
    >>> from fmdtools.define.container.parameter import ExampleParameter
    >>> expd = ParameterDomain(ExampleParameter)
    >>> expd.add_variables("y")
    >>> from fmdtools.analyze.result import Result
    >>> res = Result({'scen1.a.y': 1.0, 'scen2.a.y': 2.0})
    >>> prs = ParameterResultSample(res, 'a.y', paramdomain=expd)
    >>> prs.get_param_ins(rep=0)
    [1.0]
    >>> prs.get_param_ins(rep=1)
    [2.0]

    # prs.add_res_scenario can be used to add a given scenario from the result.
    >>> prs.add_res_scenario(rep=0)
    >>> prs.scenarios()
    [ParameterScenario(sequence={}, times=(), p={'y': 1.0}, r={}, sp={}, t={}, prob=1.0, inputparams={'comp_group': 'default', 'rep': 0}, rangeid='', name='res_0')]

    # prs.add_res_reps can be used to add replicate scenarios from the results.
    >>> prs.add_res_reps(reps='all')
    >>> prs
    ParameterSample of scenarios:
     - res_0
     - res_1
     - res_2
    """

    def __init__(self, res, *varnames, comp_groups={}, **kwargs):
        """
        Initialize the ParameterResultSample.

        Parameters
        ----------
        res : Result
            Result to sample from (usually, with multiple scenarios).
        *varnames : str
            Names of values to sample (e.g., 's.x', 's.y') in the order of the
            parameters in the input ParameterDomain
        comp_groups : dict, optional
            Groups to put the scenarios in (to sample differently). The default is {}.
        **kwargs : kwargs
            Input arguments to ParameterSample (e.g., the ParameterDomain).
        """
        ParameterSample.__init__(self, **kwargs)
        self.vars = varnames
        self.res_to_sample = res.get_comp_groups(*varnames, **comp_groups)

    def _get_repname(self, comp_group, rep):
        """
        Get the name of the nth replicate scenario in the comparison group.

        Parameters
        ----------
        comp_group : str
            Name of the comparison group.
        rep : str or int
            If str, the name of the replicate. If int, n, where n is the nth replicate
            to choose.

        Returns
        -------
        rep : str
            Name of the replicate.
        """
        if type(rep) is int:
            return [*self.res_to_sample[comp_group].nest(1).keys()][rep]
        elif type(rep) is str:
            return rep
        else:
            raise Exception("Invalid option for rep: "+str(rep))

    def _get_param(self, comp_group, rep, var, t=None):
        """
        Get the value of the parameter variable in the given group, replicate and time.

        Parameters
        ----------
        comp_group : str
            Name of the comparison group to get the value from.
        rep : str
            Name of the replicate scenario to get the value from.
        var : str
            Name of the variable to get.
        t : int/None, optional
            If a History, the time to get. The default is None.

        Returns
        -------
        param : value
            Variable value (to be used as the parameter).
        """
        if t is None:
            return self.res_to_sample[comp_group].get(rep).get(var)
        elif (isinstance(t, (int, np.integer))
              and not isinstance(t, (bool, np.bool_))):
            return self.res_to_sample[comp_group].get(rep).get(var)[t]
        else:
            raise TypeError("History index t must be an integer or None.")

    def _get_reps(self, comp_group, reps):
        """
        Get the replicates to sample in the comparison group.

        Parameters
        ----------
        comp_group : str
            Name of the comparison group.
        reps : int/str/list
            If int, the number of replicates to sample. If a list, the names of the
            replicate scenarios to sample. If 'all', all replicates in the group.

        Returns
        -------
        reps_to_sample : list
            List of names of replicates to sample.
        """
        reps_possible = [*self.res_to_sample[comp_group].nest().keys()]
        if reps == 'all':
            reps_to_sample = reps_possible
        elif type(reps) is int:
            reps_to_sample = reps_possible[:reps]
        elif type(reps) is list:
            reps_to_sample = reps
        else:
            raise Exception("Invalid option for reps: "+str(reps))
        return reps_to_sample

    def get_param_ins(self, comp_group='default', rep=1, t=None):
        """
        Get the parameter values at the given Result scenario.

        Parameters
        ----------
        comp_group : str
            Name of the comparison group to get the value from.
        rep : str
            Name of the replicate scenario to get the value from.
        t : int/None, optional
            If a History, the time to get. The default is None.

        Returns
        -------
        param_list : list
            List of variable values (self.vars) for the given group and replicate.
        """
        param_list = []
        rep = self._get_repname(comp_group, rep)
        for var in self.vars:
            param_list.append(self._get_param(comp_group, rep, var, t))
        return param_list

    def add_res_scenario(self, comp_group='default', rep=1, t=None,
                         name='res', **kwargs):
        """
        Add a scenario to the ParameterResultSample from the Result.

        Parameters
        ----------
        comp_group : str
            Name of the comparison group to get the value from.
        rep : str
            Name of the replicate scenario to get the value from.
        t : int/None, optional
            If a History, the time to get. The default is None.
        name : str, optional
            Name prefix for the scenario. The default is 'res'.
        **kwargs : kwargs
            Keyword arguments to ParameterSample.add_variable_scenario.
        """
        param_list = self.get_param_ins(comp_group, rep, t)
        if is_numeric(t):
            inputparams = {'comp_group': comp_group, 'rep': rep, 't': t}
        else:
            inputparams = {'comp_group': comp_group, 'rep': rep}
        self.add_variable_scenario(*param_list, name=name, inputparams=inputparams,
                                   **kwargs)

    def add_res_reps(self, comp_group='default', reps='all', name='res', ind_seeds=True,
                     **kwargs):
        """
        Add multiple scenario replicates from the Restul to the ParameterResultSample.

        Parameters
        ----------
        comp_group : str
            Name of the comparison group to get the value from.
        reps : int/str/list
            If int, the number of replicates to sample. If a list, the names of the
            replicate scenarios to sample. If 'all', all replicates in the group.
        name : str, optional
            Name prefix for the scenarios. The default is 'res'.
        ind_seeds : bool
            Whether to give replicates independent seeds. The default is True.
        **kwargs : kwargs
            Keyword arguments to ParameterScenario.add_res_scenario.
        """
        reps_to_sample = self._get_reps(comp_group, reps)
        if ind_seeds:
            seeds = self.seedsequence.generate_state(len(reps_to_sample))
        for i, rep in enumerate(reps_to_sample):
            if ind_seeds:
                self.add_res_scenario(comp_group, rep, name=name, seed=seeds[i],
                                      **kwargs)
            else:
                self.add_res_scenario(comp_group, rep, name=name, **kwargs)


class ParameterHistSample(ParameterResultSample):
    """
    Class for sampling parameters from Histories. Extends ParameterResultSample.

    Examples
    --------
    >>> from fmdtools.define.container.parameter import ExampleParameter
    >>> expd = ParameterDomain(ExampleParameter)
    >>> expd.add_variables("y")
    >>> from fmdtools.analyze.history import History
    >>> hist = History({'scen1.a.y': [1.0, 2.0, 3.0], 'scen1.time':[0,2,3], 'scen2.a.y': [10.0, 20.0, 30.0], 'scen2.time':[0,2,3]})
    >>> phs = ParameterHistSample(hist, 'a.y', paramdomain=expd)
    >>> phs.get_param_ins(rep=0, t=0)
    [1.0]
    >>> phs.get_param_ins(rep=1, t=1)
    [20.0]

    # Add scenarios to the sample
    >>> phs.add_hist_times('default', 'scen1')
    >>> [s.p for s in phs.scenarios()]
    [{'y': 1.0}, {'y': 2.0}, {'y': 3.0}]
    """

    def add_hist_scenario(self, comp_group='default', rep=1, t=1, name='hist',
                          **kwargs):
        """Add a scenario from a history (extends add_res_scenario)."""
        self.add_res_scenario(comp_group, rep, t, name, **kwargs)

    def _get_hist_times(self, comp_group, rep, ts):
        """
        Get the available times to sample in a given comparison group and replicate.

        Parameters
        ----------
        comp_group : str
            Name of the comparison group to get the value from.
        rep : str
            Name of the replicate scenario to get the value from.
        ts : int/list/tuple/'all'
            If 'all', returns all times. If int, returns a range of times with ts
            resolution. If a list (of ints), uses as ts_to_sample. IF a tuple, returns
            a range with the given input arguments.

        Returns
        -------
        ts_to_sample : list
            List of times to sample.
        """
        res = self.res_to_sample[comp_group].get(rep)
        if ts == 'all':
            ts_to_sample = [i for i, e in enumerate(res.time)]
        elif type(ts) is int:
            ts_to_sample = [*np.arange(0, len(res.time), ts)]
        elif type(ts) is list:
            ts_to_sample = ts
        elif type(ts) is tuple:
            ts_to_sample = [*np.arange(*ts)]
        else:
            raise Exception("Invalid option for ts: "+str(ts))
        return ts_to_sample

    def add_hist_times(self, comp_group, rep, ts='all', **kwargs):
        """
        Add scenarios in the scenario comp_group and replicate from the given times.

        Parameters
        ----------
        comp_group : str
            Name of the comparison group to get the value from.
        rep : str
            Name of the replicate scenario to get the value from.
        ts : int/list/tuple/'all'
            If 'all', returns all times. If int, returns a range of times with ts
            resolution. If a list (of ints), uses as ts_to_sample. IF a tuple, returns
            a range with the given input arguments.
        **kwargs : kwargs
            Keyword arguments to .add_hist_scenario
        """
        rep = self._get_repname(comp_group, rep)
        ts_to_sample = self._get_hist_times(comp_group, rep, ts)
        for t in ts_to_sample:
            self.add_hist_scenario(comp_group, rep, t, **kwargs)

    def add_hist_reps(self, comp_group, reps='all', ts='all', ind_seeds=True, **kwargs):
        """
        Add scenarios in the scenario comp_group over given replicates and times.

        Parameters
        ----------
        comp_group : str
            Name of the comparison group to get the value from.
        reps : int/str/list
            If int, the number of replicates to sample. If a list, the names of the
            replicate scenarios to sample. If 'all', all replicates in the group.
        ts : int/list/tuple/'all'
            If 'all', returns all times. If int, returns a range of times with ts
            resolution. If a list (of ints), uses as ts_to_sample. IF a tuple, returns
            a range with the given input arguments.
        ind_seeds : bool
            Whether to give replicates independent seeds. The default is True.
        **kwargs : kwargs
            Keyword arguments to .add_hist_scenario
        """
        reps_to_sample = self._get_reps(comp_group, reps)
        if ind_seeds:
            seeds = self.seedsequence.generate_state(len(reps_to_sample))
        for i, rep in enumerate(reps_to_sample):
            if ind_seeds:
                self.add_hist_times(comp_group, rep, ts, seed=seeds[i], **kwargs)
            else:
                self.add_hist_times(comp_group, rep, ts, **kwargs)

    def add_hist_groups(self, comp_groups=['default'], reps='all', ts='all', **kwargs):
        """
        Add scenarios in the comp_groups over given replicates and times.

        Parameters
        ----------
        comp_groups : list
            Names of the comparison group to get the values from.
        reps : int/str/list
            If int, the number of replicates to sample. If a list, the names of the
            replicate scenarios to sample. If 'all', all replicates in the group.
        ts : int/list/tuple/'all'
            If 'all', returns all times. If int, returns a range of times with ts
            resolution. If a list (of ints), uses as ts_to_sample. IF a tuple, returns
            a range with the given input arguments.
        **kwargs : kwargs
            Keyword arguments to .add_hist_scenario
        """
        for comp_group in comp_groups:
            self.add_hist_reps(comp_group, reps=reps, ts=ts, **kwargs)


def combine_orthogonal(defaults, ranges):
    """
    Create an orthogonal arrays (lists) over the given ranges.

    Parameters
    ----------
    defaults : tuple
        Default variables
    ranges : list
        List of lists of non-default values for each value

    Returns
    -------
    samples : list
        List of lists of orthogonal x.

    Examples
    --------
    >>> combine_orthogonal([1,1], [[0,2], [3,4]])
    [[0, 1], [2, 1], [1, 3], [1, 4]]
    """
    samples = []
    for i, ran in enumerate(ranges):
        for val in ran:
            samp = [*defaults]
            samp[i] = val
            samples.append(samp)
    return samples


exp_ps = ParameterSample(expd, seed=1)
exp_ps.add_variable_scenario(1, 2)
exp_ps.add_variable_ranges(replicates=10)

exp_ps_45 = ParameterSample(expd, seed=1)
exp_ps_45.add_variable_ranges()


if __name__ == "__main__":
    from fmdtools_examples.multirotor_drone.model_rural import Drone
    mdl = Drone()
    fd = FaultDomain(mdl)
    fd.add_fault("affect_dof.ca.comps.rf", "propwarp")
    # fd.add_faults(("affect_dof", "rf_propwarp"), ("affect_dof", "lf_propwarp"))
    # fd.add_all_modes("propwarp")

    fs = FaultSample(fd, phasemap=PhaseMap({"on": [0, 2], "off": [3, 5]}))
    fs.add_single_fault_scenario(("affect_dof.ca.comps.rf", "propwarp"), 5)
    fs.add_fault_times([1,2,3])
    fs.get_scen_groups("obj")
    fs.get_scen_groups("phase")

    s = SampleApproach(mdl)
    s.add_faultdomain("all_faults", "all")
    s.add_faultsample("start_times", "fault_times", "all_faults", [1,3,4])
    s.get_scen_groups("phase")

    import doctest
    doctest.testmod(verbose=True)
    # doctest.testmod()
