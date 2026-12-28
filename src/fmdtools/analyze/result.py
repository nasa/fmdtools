#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Defines how simulation results (histories) structured and processed.

Has classes:

- :class:`Result`: Class for defining simulation results

And functions:

- :func:`load`: Loads a given file to a Result/History

Private Methods:

- :func:`clean_resultdict_keys`: Legacy tuple key conversion
- :func:`get_dict_attr`: Gets attributes *attr from a given nested dict dict_in of class
  des_class
- :func:`fromdict`: Creates new history/result from given dictionary
- :func:`check_include_errors`: Helper function for Result Class, Cycles through
  `check_include_error`
- :func:`check_include_error`: Helper function to raise exceptions for errors
- :func:`get_sub_include`: Determines what attributes of att to include based on the
  provided dict/str/list/set to_include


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

from fmdtools.define.base import t_key, nest_dict, is_numeric, is_bool, is_iter
from fmdtools.define.base import round_float
from fmdtools.analyze.common import to_include_keys, create_indiv_filename
from fmdtools.analyze.common import calc_metric, calc_metric_ci, join_key
from fmdtools.analyze.common import get_sub_include, unpack_plot_values
from fmdtools.analyze.common import multiplot_legend_title, multiplot_helper
from fmdtools.analyze.common import set_empty_multiplots
from fmdtools.analyze.common import auto_filetype, file_check, load_folder

import numpy as np
import copy
import pandas as pd
import sys
import os
from collections import UserDict


def clean_resultdict_keys(resultdict_dirty):
    """Convert legacy tuples of strings to dotted paths without overwriting keys."""
    from ast import literal_eval

    resultdict = {}
    for key, value in resultdict_dirty.items():
        path = key
        if key.startswith("(") and key.endswith(")"):
            try:
                parts = literal_eval(key)
            except (SyntaxError, ValueError):
                parts = None
            if (isinstance(parts, tuple) and parts
                    and all(isinstance(part, str) for part in parts)):
                path = join_key(parts)
        if path in resultdict:
            raise ValueError(f"Multiple keys map to {path!r}. "
                             "Reload with legacy_tuple_keys=False to keep both.")
        resultdict[path] = value
    return resultdict


def get_dict_attr(dict_in, des_class, *attr):
    """Get attributes *attr from a given nested dict dict_in of class des_class."""
    sub_dict = dict_in[attr[0]]
    if len(attr) == 1:
        return sub_dict
    else:
        return get_dict_attr(des_class(sub_dict), des_class, *attr[1:])


def fromdict(resultclass, inputdict):
    """Create new history/result from given dictionary."""
    newhist = resultclass()
    for k, val in inputdict.items():
        if isinstance(val, dict):
            newhist[k] = resultclass.fromdict(val)
        else:
            newhist[k] = val
    return newhist


def check_include_errors(result, to_include):
    """Throw error if any keys aren't in the result."""
    if type(to_include) is not str:
        for k in to_include:
            check_include_error(result, k)
    else:
        check_include_error(result, to_include)


def check_include_error(result, to_include):
    """Throw error if key not in keys."""
    if to_include not in ('all', 'default') and to_include not in result:
        raise Exception("to_include key " + to_include +
                        " not in result keys: " + str(result.keys()))


def clean_to_return(to_return):
    """Clean the to_return dictionary."""
    to_return = copy.deepcopy(to_return)
    if not isinstance(to_return, dict) or any([k for k in to_return
                                               if not (is_numeric(k) or k == 'end')]):
        to_return = {"end": to_return}

    for k, v in to_return.items():
        if not isinstance(v, dict):
            if is_iter(v):
                to_return[k] = {i: None for i in v}
            else:
                to_return[k] = {v: None}
    return to_return


class Result(UserDict):
    """
    Result is a special type of dictionary for simulation results.

    The goal of the Result class is to make it convenient to store, access, and load
    results form a model/simulation. As a dictionary, it supports dict-based item
    assignment (e.g. r['x']=10) but also enables convenient access via __getattr__,
    e.g.,:

    >>> r = Result()
    >>> r['x'] = 10
    >>> r
    x:                                    10

    It also can return a flattened version of its nested structure via Result.flatten(),
    e.g.,:

    >>> r = Result(y=Result(z=1))
    >>> r
    y: 
    --z:                                   1
    >>> r.keys()
    dict_keys(['y'])
    >>> rf = r.flatten()
    >>> rf
    y.z:                                   1
    >>> rf['y.z']
    1
    >>> rf.keys()
    dict_keys(['y.z'])
    >>> Result({'a': 'b', 'c': {'d': 'e'}})
    a:                                     b
    c: 
    --d:                                   e

    It also enables saving and loading to files via r.save(), r.load(), and
    r.load_folder()
    """

    def __init__(self, mapping=None, **kwargs):
        """Initialize a new mapping with overrides, leaving the input keys intact."""
        if isinstance(mapping, dict):
            mapping = self.fromdict({**mapping, **kwargs})
        elif mapping is None:
            mapping = dict(**kwargs)
        elif isinstance(mapping, Result):
            mapping = {**mapping, **kwargs}
        else:
            raise Exception("Invalid mapping: "+str(mapping))
        super().__init__(mapping)

    def __repr__(self, ind=0):
        """Provide string representation for console."""
        str_rep = ""
        for k, val in self.items():
            if isinstance(val, np.ndarray) or isinstance(val, list):
                if type(k) is tuple:
                    k = str(k)
                val_rep = ind*"--"+k+": "
                if len(val_rep) > 40:
                    val_rep = val_rep[:20]
                form = '{:>'+str(40-len(val_rep))+'}'
                try:
                    lenstr = str(len(val))
                except TypeError:
                    lenstr = str(1)
                vv = form.format("array("+lenstr+")")
                str_rep = str_rep+val_rep+vv+'\n'
            elif isinstance(val, Result):
                res = val.__repr__(ind+1)
                if res:
                    val_rep = ind*"--"+k+": \n"+res
                    str_rep = str_rep+val_rep
            else:
                val_rep = ind*"--"+k+": "
                if len(val_rep) > 40:
                    val_rep = val_rep[:20]
                form = '{:>'+str(40-len(val_rep))+'}'
                vv = form.format(str(val))
                str_rep = str_rep+val_rep+vv+'\n'
        if str_rep.endswith('\n') and ind == 0:
            str_rep = str_rep[:-1]
        lines = str_rep.splitlines()
        if len(lines)>99:
            capped_lines = lines[:99]
            str_rep = "\n".join(capped_lines)+"\n ..."+str(len(lines))+" lines"
        return str_rep

    def all(self):
        return tuple(self.data.values())

    def __eq__(self, other):
        """
        Check that the two values of the dictionary are equal.

        Enables the syntax result1 == result2, which returns True/False depending on if
        the keys/values are the same. Array values must have the same shape and
        elements, without broadcasting or tolerances. NaN values remain unequal.

        Parameters
        ----------
        other : Result
            Result dictionary to compare against

        Returns
        -------
        equality : Bool
            Whether the results are equal

        Examples
        >>> a = Result({'a': 1})
        >>> a1 = Result({'a': 1})
        >>> a == a1
        True
        >>> az = Result({'a': 3})
        >>> a == az
        False
        >>> b = Result({'b': 3})
        >>> a == b
        False
        >>> az == b
        False
        >>> Result({'b': [1,2], 'c': [3,4]}) == Result({'b': [1,2], 'c': [3,4]})
        True
        >>> Result({'b': [1,2], 'c': [3,4]}) == Result({'b': [1,2], 'c': [1,2]})
        False
        >>> Result({'b': [1,2]}) == Result({'b': [1,2], 'c': [1,2]})
        False
        """
        if self.keys() != other.keys():
            return False
        else:
            return all(np.array_equal(v, other.data[k])
                       if isinstance(v, np.ndarray) or
                       isinstance(other.data[k], np.ndarray)
                       else v == other.data[k]
                       for k, v in self.data.items())

    def __sub__(self, other):
        """
        Magic subtraction methods for Results.

        Used to enable uses such as:
            result1 - result2 = result3, where result3 is the difference between
            result1 and result2

            If the values are numeric (e.g., 1.5 and 1.0), the value returned will
            be the numeric difference (e.g., 0.5). Otherwise the value returned
            is a true/false value corresponding to whether or not they are the same
            (e.g. "yes", "no" -> False)

        Parameters
        ----------
        other : Result/History
            Result to subtract from the given result

        Returns
        -------
        ret : Result/History
            Result with values correspnding to the difference between the two.

        Examples
        --------
        >>> Result({'a': 4, 'b': 5}) - Result({'a': 2, 'b': 4})
        a:                                     2
        b:                                     1
        >>> c = Result({'b': np.array([5, 4])}) - Result({'b': np.array([3,4])})
        >>> c['b']
        array([2, 0])
        """
        ret = self.__class__()
        # creates a dict where the values are the mathematical difference if the
        # values are
        ret.data = {k: np.subtract(self[k], other[k], dtype=np.int32)
                    if is_bool(self[k])
                    else self[k]-other[k] if is_numeric(self[k])
                    else self[k] != other[k] for k in self.keys()}
        return ret

    def get_different(self, other):
        """
        Find the values of two results which are different.

        Array-valued entries are retained when any element of their difference
        is nonzero; the full difference array is returned.

        Parameters
        ----------
        other : Result
            Result to compare against

        Returns
        -------
        different : Result
            Result with entries corresponding to the difference between the two
            Results.
        """
        diff = self-other
        different = self.__class__()
        different.data = {k: v for k, v in diff.items() if np.any(v)}
        return different

    def keys(self):
        """Get keys iterator (not nested)."""
        return self.data.keys()

    def items(self):
        """Get items iterator (not nested)."""
        return self.data.items()

    def values(self):
        """Get values iterato (not nested)r."""
        return self.data.values()

    def __reduce__(self):
        """Serialize Result userdict by its items."""
        return type(self), (), None, None, iter(self.items())

    def __getattr__(self, argstr):
        """Get attribute (custom method)."""
        try:
            args = argstr.split(".")
            if args[0] == 'faulty':
                obj = self.get_faulty()
                if len(args) > 1:
                    args = args[1:]
                    obj = obj.nest()
                else:
                    return obj
            else:
                obj = self
            return get_dict_attr(obj.data, self.__class__, *args)
        except KeyError:
            try:
                return self.all_with(argstr)
            except Exception:
                raise AttributeError("Not in dict: "+str(argstr))

    def __setattr__(self, key, val):
        """Set attribute (custom method)."""
        if key == "data":
            UserDict.__setattr__(self, key, val)
        else:
            self.data[key] = val

    def get(self, *argstr, default={}, **to_include):
        """
        Provide dict-like access to the history/result across a number of arguments.

        Parameters
        ----------
        *argstr : str
            keys to get directly (e.g. 'fxns.fxnname')
        default : dict or value
            default(s) to use if not in Result. May be a dict of keys {'k': val} or a
            default for all values to get. Default is {}.
        **to_include : dict/str/
            to_include dict for arguments to get (e.g., {'fxns':{'fxnname'}})

        Returns
        -------
        Result/History
            Result/History with the attributes (or single att)

        Examples
        --------
        >>> r=Result({'a': 'b', 'c': {'d': 'e'}})
        >>> r.get('a')
        'b'
        >>> r.get('c')
        d:                                     e
        >>> r.get('c.d')
        'e'
        """
        atts_to_get = argstr + to_include_keys(to_include)
        res = self.__class__()
        if not isinstance(default, dict):
            default = {at: default for at in atts_to_get}
        for at in atts_to_get:
            try:
                res[at] = self.__getattr__(at)
            except AttributeError:
                try:
                    res[at] = default[at]
                except KeyError:
                    raise Exception(at+" not in Result or defaults")
        if len(res) == 1 and at in res:
            return res[at]
        else:
            return res

    def all_with(self, attr):
        """Get all values with the attribute attr."""
        if attr in self:
            return self[attr]
        new = self.__class__()
        for k, v in self.items():
            if k.startswith(attr+'.'):
                new[k[len(attr)+1:]] = v
        if len(new) > 1:
            return new
        elif len(new) > 0:
            k = [*new.keys()][0]
            if k.endswith(attr):
                return new[k]
            else:
                return new
        else:
            raise Exception(attr+" not in Result keys: "+str(self.keys()))

    @classmethod
    def fromdict(cls, inputdict):
        """
        Set up new Result from dictionary.

        Examples
        --------
        >>> d = Result.fromdict({'a': 2, 'b': {'c': 4}})
        >>> d
        a:                                     2
        b: 
        --c:                                   4
        >>> d.b
        c:                                     4
        """
        return fromdict(Result, inputdict)

    @classmethod
    def load(cls, filename, filetype="", renest_dict=False, indiv=False, *,
             legacy_tuple_keys=False):
        """Load a result or history using :func:`load`."""
        return load(filename, filetype=filetype, renest_dict=renest_dict,
                    indiv=indiv, Rclass=cls, legacy_tuple_keys=legacy_tuple_keys)

    @classmethod
    def load_folder(cls, folder, filetype, renest_dict=False, *,
                    legacy_tuple_keys=False):
        """Load individual files with the same tuple key option as :func:`load`."""
        result = cls()
        for filename in load_folder(folder, filetype):
            item = cls.load(os.path.join(folder, filename), filetype,
                            renest_dict=renest_dict, indiv=True,
                            legacy_tuple_keys=legacy_tuple_keys)
            if legacy_tuple_keys and filetype in ("csv", "json"):
                for key in item:
                    if key in result:
                        raise ValueError(f"Duplicate key {key!r} loading {filename!r}. "
                                         "Check the individual scenario files.")
            result.update(item)
        if renest_dict == False:
            result = result.flatten()
        return result

    def get_vals(self, *values, prefix="", **val_kwargs):
        """
        Get *values from the dict and return as tuples.

        Named keyword values are paired with the first value by their shared path
        prefix; missing counterparts raise KeyError. External mappings follow the
        selected scenarios. Explicit arrays retain the caller's supplied order.

        Examples
        --------
        >>> r = Result({'a': 1, 'b': 3})
        >>> r.get_vals("a", c="b")
        ([1], [3])
        >>> r = Result({'x.a': 1, 'y.a': 3})
        >>> r.get_vals('a', c={'x': 4, 'y': 5})
        ([1, 3], [4, 5])
        """
        selected = [self.get_values(val, prefix=prefix) for val in values]
        get_vals = [list(value.values()) for value in selected]
        reference = selected[0] if selected else self
        k_vals = []
        for val in val_kwargs.values():
            if isinstance(val, str):
                named = self.get_values(val, prefix=prefix)
                if selected:
                    # Pair named rates/weights by path, not insertion order.
                    keys = [key.removesuffix(prefix + values[0]) + prefix + val
                            for key in reference]
                    k_vals.append([named[key] for key in keys])
                else:
                    k_vals.append(list(named.values()))
            elif isinstance(val, dict):
                k_vals.append(list(reference.align_external_dict(val).values()))
            else:
                k_vals.append(val)
        return tuple(get_vals+k_vals)

    def align_external_dict(self, ext_dict):
        """
        Align external dict with the order of the Result.

        Examples
        --------
        >>> r = Result({'t1.a': 0.5, 't1.b': 0.01, 't2.a': 0.0, 't2.b': 0.1})
        >>> r.align_external_dict({'t2': 1, 't1': 2})
        {'t1': 2, 't2': 1}
        """
        dict_key = [*ext_dict.keys()][0]
        nest_level = dict_key.count(".")
        nest_self = self.nest(skip=nest_level)
        return {k: ext_dict[k] for k in nest_self.keys()}

    def get_values(self, *values, prefix=""):
        """Select values by complete trailing attribute paths.

        Prefix and value are combined before matching. A leading dot requires
        a nested path; an empty selector retains all values. Partial component
        suffixes do not match, so x does not select xx or cost select totalcost.
        """
        h = self.__class__()
        flatself = self.flatten()
        k_vs = []
        for v in values:
            suffix = prefix + v
            boundary_suffix = suffix if suffix.startswith('.') else '.' + suffix
            ks = [k for k in flatself.keys()
                  if not suffix or k == suffix or k.endswith(boundary_suffix)]
            if not ks:
                raise Exception("Value "+v+" not in Result keys.")
            k_vs.extend(ks)

        for k in k_vs:
            h[k] = flatself[k]
        return h

    def get_scens(self, *scens):
        """Get a dictlike with all scenarios corresponding to the strings in *scens."""
        h = self.__class__()
        k_s = [k for k in self.keys()
               for s in scens if k.startswith(s+".") or '.'+s+'.' in k]
        for k in k_s:
            h[k] = self[k]
        return h

    def get_comp_groups(self, *values, time='time', **groups):
        """
        Get comparison groups of *values (i.e., aspects of the model) in groups
        **groups (sets of scenarios with structure )

        Parameters
        ----------
        *values : str
            Values to get (e.g. `fxns.fxnname.s.val`)
        **groups : list
            Sets of scenarios to group (e.g. set_1=['scen1', 'scen2'...]).
            Scenario names match at dot-separated path boundaries; selecting a
            parent scenario also includes its nested scenarios. Flattened, nested
            and mixed result storage produce the same groups of leaf paths.

        Returns
        -------
        group_hist : History
            Single-level history with structure {group:{scenname.valuename}}
        """
        flat = self.flatten()
        if not groups:
            groups = flat.get_default_comp_groups()
        if time not in values:
            values = values + (time, )
        group_hist = self.__class__()
        for group, scens in groups.items():
            if scens == 'default':
                scens = {k.split('.')[0] for k in flat.keys()}
            elif isinstance(scens, str):
                scens = [scens]
            k_vs = [k for k in flat.keys() for scen in scens for v in values
                    if k.startswith(scen+'.') and k.endswith(v) and '.t.' not in k]
            if len(k_vs) > 0 and (group not in group_hist):
                group_hist[group] = self.__class__()
            for k in k_vs:
                group_hist[group][k] = flat[k]
        # Sort into comparison groups
        if not group_hist:
            raise Exception("Invalid comp_groups: " + str(groups) +
                            ", resulting grouped result is empty")
        return group_hist

    def get_faulty(self):
        """Get fault scenarios without interpreting their names as access aliases.

        A single scenario loses its prefix, while multiple scenarios retain
        theirs. A scenario named 'faulty' is selected without recursive lookup.
        """
        faulty = self.get_default_comp_groups()['faulty']
        flat = self.flatten()
        selected = self.__class__()
        for scenario in faulty:
            prefix = scenario + '.'
            for key, value in flat.items():
                if key.startswith(prefix):
                    selected[key[len(prefix):] if len(faulty) == 1 else key] = value
        return selected

    def get_default_comp_groups(self):
        """
        Get nominal and faulty keys for single or nested scenario samples.

        Nested samples retain their parent prefix (e.g., ``sample.nominal``).
        Only a scenario named exactly ``nominal`` belongs to the nominal group.

        Returns
        -------
        comp_groups : dict
            Dict with structure {'nominal': [list of nominal scenarios], 'faulty': [list of faulty scenarios]}.
            If no nominal scenario is found, returns {'default': 'default'}.
        """
        flat = self.flatten()
        nest = flat.nest(1)
        nest2 = flat.nest(1, skip=1)
        if 'nominal' in nest.keys():
            comp_groups = {'nominal': 'nominal',
                           'faulty': [f for f in nest.keys() if f != 'nominal']}
        elif any(k.endswith('.nominal') for k in nest2):
            comp_groups = {'nominal': [f for f in nest2 if f.endswith('.nominal')],
                           'faulty': [f for f in nest2 if not f.endswith('.nominal')]}
        else:
            comp_groups = {'default': 'default'}
        return comp_groups

    def flatten(self, newhist=False, prevname="", to_include='all'):
        """
        Recursively create a flattened result of the given nested model history.

        Parameters
        ----------
        newhist : bool, default = False
        prevname : tuple, optional
            Current key of the flattened history (used when called recursively).
            The default is ().
        to_include : str/list/dict, optional
            What attributes to include in the dict. The default is 'all'. Can be of form
            - list e.g. ['att1', 'att2', 'att3'] to include the given attributes
            - dict e.g. fxnflowvals {'flow1':['att1', 'att2'],
                                     'fxn1':'all',
                                     'fxn2':['comp1':all, 'comp2':['att1']]}
            - str e.g. 'att1' for attribute 1 or 'all' for all attributes
        Returns
        -------
        newhist : dict
            Flattened model history of form: {(fxnflow, ..., attname):array(att)}
        """
        if newhist is False:
            newhist = self.__class__()

        check_include_errors(self, to_include)
        for att, val in self.items():
            if is_numeric(att):
                att = t_key(att)
            if prevname:
                newname = prevname+"."+att
            else:
                newname = att
            if isinstance(val, self.__class__):
                new_to_include = get_sub_include(att, to_include)
                if new_to_include:
                    val.flatten(newhist, newname, new_to_include)
            elif to_include in ('all', 'default') or att in to_include:
                if len(newname) == 1:
                    newhist[newname[0]] = val
                else:
                    newhist[newname] = val
        return newhist

    def is_flat(self):
        """
        Check if the history is flat.

        Examples
        --------
        >>> Result({'a': 'b', 'c': {'d': 'e'}}).is_flat()
        False
        >>> Result({'a': 'b', 'c.d': 'e'}).is_flat()
        True
        """
        for v in self.values():
            if isinstance(v, Result):
                return False
        return True

    def nest(self, levels=float('inf'), separator=".", skip=0):
        """Re-nest a flattened result."""
        return nest_dict(self, levels=levels, separator=separator, skip=skip)

    def get_memory(self):
        """
        Determine the memory usage of a given history and profiles.

        Returns
        -------
        mem_total : int
            Total memory usage of the history (in bytes)
        mem_profile : dict
            Memory usage of each construct of the model history (in bytes)
        """
        fhist = self.flatten()
        mem_total = 0
        mem_profile = dict.fromkeys(fhist.keys())
        for k, h in fhist.items():
            if (np.issubdtype(h.dtype, np.number) or
                   np.issubdtype(h.dtype, np.flexible) or
                   np.issubdtype(h.dtype, np.bool_)):
                mem = h.nbytes
            else:
                mem = 0
                for entry in h:
                    mem += sys.getsizeof(entry)
            mem_total += mem
            mem_profile[k] = mem
        return mem_total, mem_profile

    def save(self, filename, filetype="", overwrite=False, result_id=''):
        """
        Save a given result variable (result or history) to a file filename.

        Files can be saved as npz, csv, or json. JSON converts arrays to
        nested lists of Python values (or a scalar for zero-dimensional arrays).
        Array dtype and shape metadata are not stored in JSON.

        Parameters
        ----------
        filename : str
            File name for the file. Can be nested in a folder if desired.
        filetype : str, optional
            Format to write, overriding the filename extension when supplied.
            The default "" infers the format from the extension. The exact
            filename is used for all formats; no extension is appended.
        overwrite : bool, optional
            Whether to overwrite existing files with this name.
            The default is False.
        result_id : str, optional
            For individual results saving. Places an identifier for the result in the
            file. The default is ''.
        """
        import json
        import csv
        if result_id:
            filename = create_indiv_filename(filename, result_id, splitchar="/")

        file_check(filename, overwrite)

        variable = self
        filetype = auto_filetype(filename, filetype)
        if filetype == 'npz':
            with open(filename, 'wb') as file_handle:
                if result_id:
                    res_to_save = Result({result_id: self})
                else:
                    res_to_save = self
                res_to_save = res_to_save.flatten()
                np.savez(file_handle, **res_to_save)
        elif filetype == 'csv':
            # add support for nested dict mdlhist using flatten_hist?
            variable = variable.flatten()
            with open(filename, 'w', newline='') as file_handle:
                writer = csv.writer(file_handle)
                if result_id:
                    writer.writerow([result_id])
                writer.writerow(variable.keys())
                if isinstance([*variable.values()][0], np.ndarray):
                    writer.writerows(zip(*variable.values()))
                else:
                    writer.writerow([*variable.values()])
        elif filetype == 'json':
            with open(filename, 'w', encoding='utf8') as file_handle:
                variable = variable.flatten()
                new_variable = {}
                for key in variable:
                    if isinstance(variable[key], np.ndarray):
                        new_variable[str(key)] = variable[key].tolist()
                    else:
                        new_variable[str(key)] = variable[key]
                if result_id:
                    new_variable = {result_id: new_variable}
                strs = json.dumps(new_variable, indent=4, sort_keys=True,
                                  separators=(',', ': '), ensure_ascii=False)
                file_handle.write(str(strs))
        else:
            raise Exception("Invalid File Type")
        file_handle.close()

    def as_table(self):
        """Create a table corresponding to the current dict structure."""
        flatdict = self.flatten()
        newdict = {join_key(k): v for k, v in flatdict.items()}
        return pd.DataFrame.from_dict(newdict)

    def create_simple_fmea(self, *metrics):
        """Make a simple FMEA-stype table of the metrics in the end-state classification
        of a list of fault scenarios run. If metrics not provided, returns all"""
        nested = {k: {**v.tend.classify} for k, v in self.nest(levels=1).items()}
        tab = pd.DataFrame.from_dict(nested).transpose()
        if not metrics:
            return tab
        else:
            return tab.loc[:, metrics]

    def get_expected(self, app=[], with_nominal=False, difference_from_nominal=False,
                     round_value=True, res=1e-6, **kwargs):
        """
        Take the expectation of numeric metrics in the result over given scenarios.

        Without a nominal scenario, use the first scenario's numeric fields.
        A nominal reference is required only for differences from nominal.
        An empty result returns an empty result of the same type.
        Nested metrics are flattened before weighting so their numeric fields
        are retained regardless of the input storage layout.

        Parameters
        ----------
        app : SampleApproach, optional
            Approach to use for weights (via rates). The default is [].
        with_nominal : bool, optional
            Whether to include the scenario named exactly 'nominal' in the
            expectation. Other names containing 'nominal' remain included.
            The default is False.
        difference_from_nominal : bool, optional
            Whether to calculated the difference of the expectation from nominal.
            The default is False.
        **kwargs
            kwargs to round_float

        Returns
        -------
        expres : Result/History
            Result/History with values corresponding to the expectation of
            its quantities over the contained scenarios.
        """
        mh = self.flatten().nest(levels=1)

        if difference_from_nominal and 'nominal' not in mh:
            raise ValueError("A nominal scenario is required for nominal differences.")
        if not mh:
            return self.__class__()
        reference = mh['nominal'] if 'nominal' in mh else next(iter(mh.values()))
        nomhist = {k: v for k, v in reference.items() if is_numeric(v)}
        newhists = {k: hist for k, hist in mh.items()
                    if with_nominal or k != 'nominal'}
        if app:
            scenario_rates = {scen.name: scen.rate for scen in app.scenarios()}
            if with_nominal:
                scenario_rates['nominal'] = 1
            weights = [scenario_rates[name] for name in newhists]
        else:
            weights = [1 for k in newhists]

        expres = self.__class__()
        for k in nomhist.keys():
            if difference_from_nominal:
                value = np.average([nomhist[k]-hist[k] for hist in newhists.values()],
                                    axis=0, weights=weights)
            else:
                value = np.average([hist[k] for hist in newhists.values()],
                                   axis=0, weights=weights)
            if round_value:
                expres[k] = round_float(value, res=res, **kwargs)
            else:
                expres[k] = value
        return expres

    def get_metric(self, value, method=np.average, rates=None, weights=None, prefix="",
                   **kwargs):
        """
        Calculate a statistic of the value using a provided metric function.

        Parameters
        ----------
        value : str
            Value of the history to calculate the statistic over
        weights : str/array
            Keys to use for weights, if any. Default is None.
        rates : str/array
            Keys to use for rates, if any. Default is None.

        prefix : str
            Prefix to get values from. Default is "".
        **kwargs : kwargs
            Keyword arguments for calc_metric.

        Examples
        --------
        >>> r = Result({'t1.a': 0.5, 't1.b': 0.01, 't2.a': 0.0, 't2.b': 0.1})
        >>> r.get_metric("a", method=np.average, rates="b")
        np.float64(0.0025)
        >>> r.get_metric("a", method="total")
        np.int64(1)
        >>> r.get_metric("b", method="rate", rates="a")
        np.float64(0.5)
        >>> r.get_metric("b", method="expected", rates="a")
        np.float64(0.005)
        >>> r.get_metric("b", "expected", rates={"t1": 1, "t2": 2})
        np.float64(0.21)
        """
        vals, rates, weights = self.get_vals(value, prefix=prefix,
                                             rates=rates, weights=weights)
        return calc_metric(vals, method=method, weights=weights, rates=rates, **kwargs)

    def get_metric_ci(self, value, method=np.average, prefix=".",
                      rates=None, weights=None, **kwargs):
        """
        Get the confidence interval for the given value over the set of scenarios.

        Parameters
        ----------
        value : str
            Value of the history to calculate the statistic over
        **kwargs : kwargs
            kwargs to calc_metric_ci

        Returns
        -------
        statistic: number
            nominal statistic for the given metric
        lower bound : number
            lower bound of the statistic in the ci
        upper bound : number
            upper bound of the statistic in the ci

        Examples
        --------
        >>> r = Result({'a.a': 1, 'b.a': 3, "c.a": 2})
        >>> r.get_metric_ci("a")
        (np.float64(2.0), np.float64(1.0), np.float64(3.0))
        >>> r.get_metric_ci("a", rates=[0.5, 1.0, 0.5], r_norm=True, method=np.sum)
        (np.float64(2.25), np.float64(1.0), np.float64(4.5))
        """
        vals, rates, weights = self.get_vals(value, prefix=prefix,
                                             rates=rates, weights=weights)
        return calc_metric_ci(vals, method=method, rates=rates, weights=weights,
                              **kwargs)

    def get_metrics(self, *values, prefix=".", **kwargs):
        """
        Calculate a statistic of the values using a provided metric function.

        Parameters
        ----------
        *values : strs
            Values of the history to calculate the statistic over
            (if none provided, creates metric of all)
        **kwargs : kwargs
            Keyword arguments to get_metric.
        """
        if not values:
            values = self.keys()
            prefix = ""
        metrics = Result()
        for value in values:
            metrics[value] = self.get_metric(value, prefix=prefix, **kwargs)
        return metrics

    def total(self, metric, prefix="."):
        """
        Tabulates the total (non-weighted sum) of a metric over a number of runs.

        Parameters
        ----------
        metric: str
            metric to total

        Returns
        -------
        totalcost : Float
            The total metric of the scenarios.
        """
        return sum([e for e in self.get_values(metric, prefix=prefix).values()])

    def state_probabilities(self, prob_key='prob', class_key='classification',
                            prefix="."):
        """
        Tabulates the probabilities of different classifications in the result.

        Parameters
        ----------
        prob_key : str, optional
            string to use for rate/probability information. default is 'prob'
        class_key : str, optional
            string to use for the different classifications. default is 'classification'

        Returns
        -------
        probabilities : dict
            Dictionary of probabilities of different simulation classifications

        """
        classifications = self.get_values(class_key, prefix=prefix)
        class_len = len(prefix + class_key)
        probs = self.get_values(prob_key, prefix=prefix)
        probabilities = dict()
        for key, classif in classifications.items():
            prob = probs[key[:-class_len] + prefix + prob_key]
            if classif in probabilities:
                probabilities[classif] += prob
            else:
                probabilities[classif] = prob
        return probabilities

    def plot_metric_dist(self, *values, cols=2, comp_groups={}, bins=10, metric_bins={},
                         legend_loc=-1, xlabels={}, ylabel='count', title='', titles={},
                         figsize='default', v_padding=0.4, h_padding=0.05,
                         title_padding=0.1, legend=True, indiv_kwargs={},
                         fig=None, axs=None, **kwargs):
        """
        Plot histogram of given metric(s) over comparison groups of scenarios.

        Parameters
        ----------
        *values : str
            names of values to pull from the result (e.g., 'fxns.move_water.s.flowrate')
            Can also be specified as a dict (e.g. {'fxns':'move_water'}) to get all keys
            from a given fxn/flow/mode/etc.
        cols : int, optional
            columns to use in the figure. The default is 2.
        comp_groups : dict, optional
            Dictionary for comparison groups (if more than one).
            Has structure::
                {'group1': ('scen1', 'scen2'), 'group2': ('scen3', 'scen4')}.

            Default is {}, which compares nominal and faulty.
            If {'default': 'default'} is passed, all scenarios will be put in one group.
            If a legend is shown, group names are used as labels.
        bins : int
            Number of bins to use (for all plots). Default is None
        metric_bins : dict,
            Dictionary of number of bins to use for each metric.
            Has structure::
                {'metric':num}.

            Default is {}
        legend_loc : int, optional
            Specifies the plot to place the legend on, if runs are being compared.
            Default is -1 (the last plot)
            To remove the legend, give a value of False
        xlabels : dict, optional
            Label for the x-axes.
            Has structure::
                {'metric':'label'}

        ylabel : str, optional
            Label for the y-axes. Default is 'time'
        title : str, optional
            overall title for the plot. Default is ''
        indiv_kwargs : dict, optional
            dict of kwargs to differentiate the comparison groups.
            Has structure::
                {comp1: kwargs1, comp2: kwargs2}

            where kwargs is an individual dict of keyword arguments for the
            comparison group comp (or scenario, if not aggregated) which overrides
            the global kwargs (or default behavior).
        figsize : tuple (float,float)
            x-y size for the figure. The default is 'default', which dymanically gives
            3 for each column and 2 for each row
        v_padding : float
            vertical padding between subplots as a fraction of axis height.
        h_padding : float
            horizontal padding between subplots as a fraction of axis width.
        title_padding : float
            padding for title as a fraction of figure height.
        legend : bool, dict, optional
            Whether to show a legend/dict of kwargs to legend. The default is True.
        fig : matplotib figure
            Pre-existing figure (if any).
        axs : matplotlib axes
            Pre-existing axes (if any).
        **kwargs : kwargs
            keyword arguments to mpl.hist e.g. bins, etc.
        """
        # Sort into comparison groups
        plot_values = unpack_plot_values(values)
        fig, axs, cols, rows, titles = multiplot_helper(cols, *plot_values,
                                                        figsize=figsize,
                                                        titles=titles,
                                                        sharey=True, sharex=False,
                                                        fig=fig, axs=axs)
        groupmetrics = self.get_comp_groups(*plot_values, **comp_groups)
        num_bins = bins
        for i, plot_value in enumerate(plot_values):
            ax = axs[i]
            xlabel = xlabels.get(plot_value, plot_value)
            if isinstance(xlabel, str):
                ax.set_xlabel(xlabel)
            else:
                ax.set_xlabel(' '.join(xlabel))
            ax.grid(axis='y')
            fulldata = [i for endc in groupmetrics.values()
                        for i in [*endc.get_values(plot_value).values()]]
            bins = np.histogram(fulldata, metric_bins.get(plot_value, num_bins))[1]
            if not i % cols:
                ax.set_ylabel(ylabel)
            for group, results in groupmetrics.items():
                local_kwargs = {**kwargs, **indiv_kwargs.get(group, {})}
                x = [*results.get_values(plot_value).values()]
                ax.hist(x, bins, label=group, **local_kwargs)

        set_empty_multiplots(axs, len(plot_values), cols, xlab_ang=0, set_above=False)
        multiplot_legend_title(groupmetrics, axs, ax, legend_loc, title,
                               v_padding, h_padding, title_padding, legend=legend)
        return fig, axs


def load(filename, filetype="", renest_dict=True, indiv=False, Rclass=Result, *,
         legacy_tuple_keys=False):
    """
    Load a given (result or history) results dictionary from a (npz/csv/json) file.

    By default, CSV and JSON keys are read as written, even if they look like
    tuples. For a legacy export, use ``Result.load(path, legacy_tuple_keys=True)``.

    Parameters
    ----------
    filename : str
        Name of the file.
    filetype : str, optional
        Use to specify a filetype for the file (if not included in the filename).
        The default is "".
    renest_dict : bool, optional
        Keep the stored nesting. If False, flatten the loaded result or history.
    indiv : bool, optional
        Whether the result is an individual file
        (e.g., in a folder of results for a given simulation).
        The default is False.
    Rclass : class
        Class to return (Result, History, or dict).
    legacy_tuple_keys : bool, optional
        For trusted legacy CSV or JSON files, convert string tuples such as
        ``"('pump', 'cost')"`` to ``"pump.cost"``. Scenario IDs in individual
        files and NPZ keys stay literal. Defaults to False.

    Returns
    -------
    result : Result, History, or dict
        Data loaded from the file.

    Raises
    ------
    ValueError
        If two keys would map to the same path during legacy conversion.
    """
    if not os.path.exists(filename):
        raise Exception("File does not exist: "+filename)
    filetype = auto_filetype(filename, filetype)
    if filetype == 'npz':
        loaded = np.load(filename)
        resultdict = {k: v[()] for k, v in loaded.items()}
    elif filetype == 'csv':  # add support for nested dict mdlhist using flatten_hist?
        resultdict = load_csv(filename, indiv=indiv,
                              legacy_tuple_keys=legacy_tuple_keys)
    elif filetype == 'json':
        resultdict = load_json(filename, indiv=indiv,
                               legacy_tuple_keys=legacy_tuple_keys)
    else:
        raise Exception("Invalid File Type")
    if Rclass not in [dict, 'dict']:
        result = fromdict(Rclass, resultdict)
        if renest_dict == False:
            result = result.flatten()
    else:
        result = resultdict

    return result


def load_csv(filename, indiv=False, *, legacy_tuple_keys=False):
    """Load CSV with optional legacy key conversion as in :func:`load`."""
    import pandas
    if indiv:
        resulttab = pandas.read_csv(filename, skiprows=1)
    else:
        resulttab = pandas.read_csv(filename)
    resultdict = resulttab.to_dict("list")
    if legacy_tuple_keys:
        resultdict = clean_resultdict_keys(resultdict)
    for key in resultdict:
        if (len(resultdict[key]) == 1 and
                (isinstance(resultdict[key], list) or
                 isinstance(resultdict[key], tuple))):
            resultdict[key] = resultdict[key][0]
        else:
            resultdict[key] = np.array(resultdict[key])
    if indiv:
        scenname = [*pandas.read_csv(filename, nrows=0).columns][0]
        resultdict = {scenname: resultdict}
    return resultdict


def load_json(filename, indiv=False, *, legacy_tuple_keys=False):
    """Load JSON with optional legacy key conversion as in :func:`load`."""
    import json
    with open(filename, 'r', encoding='utf8') as file_handle:
        resultdict = json.load(file_handle)
    if indiv:
        scenario = next(iter(resultdict))
        resultdict = resultdict[scenario]
    if legacy_tuple_keys:
        resultdict = clean_resultdict_keys(resultdict)
    if indiv:
        resultdict = {scenario + "." + key: value
                      for key, value in resultdict.items()}
    return resultdict


if __name__ == "__main__":

    r = Result({'a': 1, 'b': 3})

    r = Result({'t1.a': 0.5, 't1.b': 0.01, 't2.a': 0.0, 't2.b': 0.1})
    r.get_metric("b", method="rate", rates="a")
    # r.c
    import doctest
    doctest.testmod(verbose=True)
