#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Module for representing environments with the :class:`Environment` class.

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

import numpy as np

from fmdtools.define.container.rand import Rand
from fmdtools.define.flow.commsflow import CommsFlow
from fmdtools.define.block.base import SimParam
from fmdtools.define.object.coords import Coords, ExampleCoords
from fmdtools.define.architecture.geom import GeomArchitecture, ExGeomArch, default_shape_getter


class Environment(CommsFlow):
    """
    Class for representing environments (in development).

    Environments are CommsFlows in order to readily enable perception as well as
    sending and recieving of information. In addition to having normal flow properties,
    they also contain the roles:

    TODO: Properly expand create_local, update, send, receive, etc to use ga and coords.

    Roles
    ---------------
    c: Coords
        Representation of gridworld properties
    r: Rand
        Representation of random variables/rng
    ga: GeomArch
        Representaion of shapes/forms

    Examples
    --------
    >>> class ExampleEnvironment(Environment):
    ...    coords_c = ExampleCoords
    ...    arch_ga = ExGeomArch
    >>> env = ExampleEnvironment('env')
    >>> env
    env ExampleEnvironment
    - r=Rand(seed=42)
    - c=ExampleCoords()
    - ga=ExGeomArch()
    >>> env.create_hist([1.0])
    c.r.probdens:                   array(1)
    c.st:                           array(1)
    ga.geoms.ex_point.s.occupied:   array(1)
    ga.geoms.ex_point.s.buffer_around: array(1)
    ga.geoms.ex_line.s.occupied:    array(1)
    ga.geoms.ex_line.s.buffer_around: array(1)
    ga.geoms.ex_poly.s.occupied:    array(1)
    ga.geoms.ex_poly.s.buffer_around: array(1)

    Copies should be identical but independent after copying, e.g.:

    >>> e = ExampleEnvironment("env")
    >>> e.ga.geoms['ex_point'].s.occupied = True
    >>> e.c.st[0, 0] = 1

    Given these changes, the copy should have the same states (and not default):

    >>> d = e.copy()
    >>> d.ga.geoms['ex_point'].s.occupied
    True
    >>> d.c.st[0, 0]
    np.float64(1.0)

    It should also be independent, meaning changes don't effect the original:

    >>> d.c.st[0, 1] = 1.0
    >>> e.c.st[0, 1]
    np.float64(0.0)
    >>> d.ga.geoms['ex_line'].s.occupied = True
    >>> e.ga.geoms['ex_line'].s.occupied
    False

    This should also be the case for contained local versions:

    >>> e = ExampleEnvironment("env")
    >>> hi = e.create_local("hi")
    >>> e.hi.ga.geoms['ex_point'].s.occupied=True
    >>> d = e.copy()
    >>> d.hi.ga.geoms['ex_point'].s.occupied
    True
    """

    __slots__ = ["c", "r", "ga"]
    container_r = Rand
    container_sp = SimParam
    default_sp = {}
    coords_c = Coords
    arch_ga = GeomArchitecture
    roletypes = ['container', 'coords', 'arch']
    default_track = ('s', 'i', 'c', 'ga')
    all_possible = ('s', 'i', 'c', 'r', 'ga')

    def __init__(self, name='', root='', glob=[], p={}, s={}, r={}, sp={}, t={}, c={},
                 ga={}, track='default', **kwargs):
        r = self.create_role("r", "container", obj_args=r)
        sp = self.create_role("sp", "container", obj_args=sp)
        r_kwargs = {'run_stochastic': r.run_stochastic, 'seed': r.seed}
        if isinstance(c, dict):
            if 'p' not in c and getattr(self.coords_c, 'container_p', None) == getattr(self, 'container_p', None):
                c = {**c, 'p': p}
            c = {**{'r': r_kwargs}, **c}
        if isinstance(ga, dict):
            if 'p' not in ga and getattr(self.arch_ga, 'container_p', None) == getattr(self, 'container_p', None):
                ga = {**ga, 'p': p}
            ga = {**{'r': r_kwargs, 'sp': sp.get_sub_kwargs()}, **ga}

        super().__init__(name=name, root=root, glob=glob, p=p, s=s, r=r, sp=sp,
                         c=c, ga=ga, track=track, **kwargs)

    def base_type(self):
        """Return fmdtools type of the model class."""
        return Environment

    def __repr__(self, rolenames=["s", "r", "c", "ga"], **kwargs):
        return self.create_repr(rolenames, **kwargs)

    def create_repr(self, rolenames=["s", "c", "ga"], **kwargs):
        """Add details to repr."""
        return super().create_repr(rolenames=rolenames, **kwargs)

    def reset(self):
        super().reset()
        self.r.reset()
        self.c = self.coords_c(**self._args_c)
        self.ga.reset()

    def return_probdens(self):
        return self.r.return_probdens() * self.c.r.return_probdens()

    def get_point_path_properties(self, x, y, **kwargs):
        """
        Get path-related properties from the Environment at the given point.

        Parameters
        ----------
        x : number
            x-location to get from.
        y : number
            y-location to get the properties from
        traversable : str, optional
            Property defining path traversability. The default is 'traversable'.
        cost : str, optional
            Property defining path cost. The default is 'cost'.
        goal_allowed : str, optional
            Property defining the ability for a point to be a goal. The default is 'goal_allowed'.

        Returns
        -------
        props : dict
            Path planning-related properties {traversable, cost, goal_allowed}.
        """
        results = []
        if hasattr(self, 'c'):
            results.append(self.c.get_point_path_properties(x, y, **kwargs))
        if hasattr(self, 'ga'):
            results.append(self.ga.get_point_path_properties(x, y, **kwargs))

        # Merge results
        if not results:
            return {"cost": 0.0, "traversable": np.True_, "goal_allowed": np._True_}

        total_cost = sum(r["cost"] for r in results if r["traversable"])
        traversable = all(r["traversable"] for r in results)
        goal_allowed = all(r["goal_allowed"] for r in results)

        if not traversable:
            total_cost = float('inf')

        return {"cost": float(total_cost), 
                "traversable": np.bool(traversable), 
                "goal_allowed": np.bool(goal_allowed)}

    def get_path_bounds(self, **kwargs):
        """
        Get path bounds for the environment.

        Defaults to Coords bounds, then GeomArch bounds.

        Parameters
        ----------
        **kwargs : kwargs
            kwargs to Coords.get_path_bounds and GeomArch.get_path_bounds.

        Returns
        -------
        minx : float
            Min x bound for the path.
        miny : float
            Min y bound for the path.
        maxx : float
            Max x bound for the path.
        maxy : float
            Max y bound for the path.
        """
        if hasattr(self, 'c'):
            return self.c.get_path_bounds(**kwargs)
        elif hasattr(self, 'ga'):
            return self.ga.get_path_bounds(**kwargs)
        else:
            raise Exception("No Coords/Geom provided to get bounds.")

    def check_shape_collision(self, query_shape, traversable='traversable', obj_getter=default_shape_getter):
        """
        Check for collision between the provided shape and environment properties.

        Parameters
        ----------
        query_shape : shapely shape
            Shape to check for collision with.
        traversable : str, optional
            Property to check for traversability. The default is 'traversable'.
        obj_getter : function, optional
            Method to call to get shapes. The default is default_shape_getter.

        Returns
        -------
        collision_info : dict
            Dictionary with form {is_traversable: bool, blocked_cells: [], blocked_geoms: [], out of bounds: bool}
        """
        collision_info = {"is_traversable": False, "blocked_cells": [], "blocked_geoms": []}

        if hasattr(self, 'ga'):
            #print("Entering geom collision check...")
            try:
                coli = self.ga.check_shape_collision(query_shape, obj_getter=obj_getter,
                                                     traversable=traversable)
                collision_info.update(coli)
                if not collision_info['is_traversable']:
                    return collision_info
            except Exception as e:
                raise Exception(f"Warning: Geometry collision check failed: {e}")

        # ===== GRID COLLISION CHECK =====
        if hasattr(self, 'c'):
            coli = self.c.check_shape_collision(query_shape, traversable=traversable)
            collision_info.update(coli)
            if not collision_info['is_traversable']:
                return collision_info
        return collision_info

    def check_segment_collision(self,x1, y1, x2, y2, traversable='traversable', obj_getter=default_shape_getter):
        """
        Check for collision between a given segment and environment properties.

        Parameters
        ----------
        x1 : numeric
            Initial x
        y1 : numeric
            Initial y
        x2 : numeric
            End x.
        y2 : numeric
            End y.
        traversable : str
            Property to check for traversability. Default is "traversable."
        obj_getter : function, optional
            Method to call to get shapes. The default is default_shape_getter.

        Returns
        -------
        traversable : bool
            Whether the path is traversable
        collision_points : list
            Collision points if not traversable.

        """
        if hasattr(self, 'c'):
            t, cp = self.c.check_segment_collision(x1, y1, x2, y2, traversable=traversable)
            if not t:
                return t, cp
        if hasattr(self, 'ga'):
            t, cp = self.ga.check_segment_collision(x1, y1, x2, y2,
                                                    traversable=traversable,
                                                    obj_getter=obj_getter)
            if not t:
                return t, cp
        return True, []

    def check_shape_properties(self, query_shape, obj_getter=default_shape_getter, **kwargs):
        """
        Get cost/traversability properties of the environment intersecting with the shape.

        Parameters
        ----------
        query_shape : shapely shape
            Shapely object to check against.
        traversable : str, optional
            Whether the current state is traversable. The default is 'traversable'.
        cost : str
            Attribute to use as the cost property. The default is 'cost'.
        obj_getter : function, optional
            Method defining what shapes to get. The default is default_shape_getter.

        Returns
        -------
        is_traversable: bool
            Whether the location is traversable.
        sample_cost : float
            Sample cost of traversing the shape.
        collision_info : dict
            Information related to any collision.
        cells_visited : list
            List of cells visited.
        """
        collision_info = {}
        cells_visited = []
        sample_cost = 0.0
        if hasattr(self, 'c'):
            t, c, coli, cells = self.c.check_shape_properties(query_shape, **kwargs)
            collision_info.update(coli)
            sample_cost += c
            cells_visited.extend(cells)
            if not t:
                return t, sample_cost, collision_info, cells_visited
        if hasattr(self, 'ga'):
            t, c, coli, cells = self.ga.check_shape_properties(query_shape, **kwargs)
            collision_info.update(coli)
            sample_cost += c
            cells_visited.extend(cells)
            if not t:
                return t, sample_cost, collision_info, cells_visited
        return t, sample_cost, collision_info, cells_visited


class ExampleEnvironment(Environment):
    """Example environment for testing."""

    coords_c = ExampleCoords
    arch_ga = ExGeomArch


if __name__ == "__main__":
    e = ExampleEnvironment("env")
    e.create_local("hi")
    e.hi.ga.geoms['ex_point'].s.occupied=True
    d = e.copy()
    d.hi.ga.geoms['ex_point'].s.occupied


    c = ExampleEnvironment(track=None)
    b = c.copy()
    b.ga.h
    import doctest
    doctest.testmod(verbose=True)
