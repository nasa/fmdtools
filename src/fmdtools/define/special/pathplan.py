#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Module for representing path planners with the :class:`BasePathPlanner` class.

Also contains functions:

- :function:`astar_planner`, for running a* for path planning.
- :function:`rrt_planner`, for running the rrt algorithm for path planning.
- :function:`rrt_star_planner` planner, for running the rrt* algorithm for path planning.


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

import math
import random
import heapq
from shapely.affinity import translate

from fmdtools.define.container.state import State
from fmdtools.define.container.parameter import Parameter
from fmdtools.define.object.coords import Coords, CoordsParam
from fmdtools.define.object.geom import GeomPoint, GeomParameter, default_shape_getter
from fmdtools.define.architecture.geom import GeomArchitecture
from fmdtools.define.object.base import BaseObject
from fmdtools.define.special.environment import Environment


class PathPlannerState(State):
    """
    Generic planner state.

    Fields
    ------
    - flightplan: tuple of (x,y) points
    - planned: whether the plan is valid
    - pt: current index within plan
    - last_valid_path: stores last validated path for recovery
    - replanning_triggered: flag indicating if replanning was needed
    """

    flightplan: tuple = ()
    planned: bool = False
    pt: int = 0
    last_valid_path: tuple = ()
    replanning_triggered: bool = False
    computation_history: list = []
    rejected_paths: list = []
    replan_reasons: list = []


class PathPlannerParameter(Parameter):
    """Static planner parameters (set at initialization)."""

    max_distance: float = 5.0
    blocksize: float = 2.5
    agent_radius: float = 0.0 # Optional - agent's circular radius
    planner = None
    
    # Validation parameters
    path_validation_enabled: bool = True
    replanning_enabled: bool = True
    max_replan_attempts: int = 3
    collision_check_resolution: float = 0.5

    traversable: str = 'traversable' # property to get for traversability
    cost: str = 'cost' # property to get for cost
    goal_allowed: str = 'goal_allowed' # property to get for goal_allowed


class BasePathPlanner(BaseObject):
    """
    Universal extensible path planner for Coords, GeomArchs, and Environments.

    Parameters
    ----------
    See: init_planner.

    Examples
    --------
    Typical usage would involve embedding this planner in a block of interest, e.g.:
    >>> class ExamplePlannerFunction(Function):
    ...    flow_env = ExampleHybrid
    ...    object_plan = BasePathPlanner
    ...    default_track = Function.default_track + ['plan']
    ...
    ...    def init_block(self, **kwargs):
    ...        self.plan.init_planner(self.env)

    >>> ExamplePlannerFunction()
    exampleplannerfunction ExamplePlannerFunction
    - t=Time(time=-0.1, timers={})
    - env=ExampleHybrid(c=(), ga=())
    - plan=BasePathPlanner(s=(flightplan=(), planned=False, pt=0, last_valid_path=(), replanning_triggered=False, computa...


    Note that this class relies on consistent interfaces from Coords/Environment/GeomArch:
    >>> ega = ExampleGeomArch()
    >>> # Inside the small circle at (8,8)
    >>> ega.get_point_path_properties(8,8)
    {'cost': inf, 'traversable': np.False_, 'goal_allowed': np.False_}
    >>> # Outside the circle
    >>> ega.get_point_path_properties(1,1)
    {'cost': 0.0, 'traversable': np.True_, 'goal_allowed': np.True_}

    >>> ec = ExampleGrid()
    >>> ec.get_point_path_properties(2,2)
    {'traversable': np.False_, 'cost': inf, 'goal_allowed': np.False_}
    >>> ec.get_point_path_properties(9,9)
    {'traversable': np.True_, 'cost': np.float64(1.0), 'goal_allowed': np.True_}
    """

    __slots__ = ('env', 'obj_getter',)

    container_s = PathPlannerState   # PathPlannerState
    container_p = PathPlannerParameter   # PathPlannerParameter
    default_track = {'s': ['flightplan', 'planned', 'pt', 'replanning_triggered']}

    def __init__(self, env = None, obj_getter=None, **kwargs):
        super().__init__(**kwargs)
        self.init_planner(env=env, obj_getter=obj_getter, warn_none=False)

# --- Environment initialization ---    
    def init_planner(self, env, obj_getter=None, warn_none=True):
        """
        Initialize with either Coords, Geom, or GeomArchitecture.

        Parameters
        ----------
        env : Environment, Coords, or GeomArch
            Environment object to plan over.
        obj_getter : function
            User-provided object getter for environments with GeomArchs in them.

        Examples
        --------
        >>> pp = BasePathPlanner()
        >>> pp.init_planner(None)
        Traceback (most recent call last):
            ...
        ValueError: Environment cannot be None.
        """
        if warn_none and env is None:
            raise ValueError("Environment cannot be None.")
        self.env = env

        if obj_getter is None:
            self.obj_getter = default_shape_getter
        else:
            self.obj_getter = obj_getter

    def query_point(self, x, y, **kwargs):
        """
        Unified hybrid environment point query.

        Supports: Coords only, Geom only, or BOTH simultaneously

        Examples
        --------
        >>> pp = BasePathPlanner()
        >>> pp.init_planner(ExampleGrid())
        >>> # Not traversable, not goal_allowed
        >>> pp.query_point(2,2)
        {'traversable': np.False_, 'cost': inf, 'goal_allowed': np.False_}
        >>> # Traversable region
        >>> pp.query_point(9,9)
        {'traversable': np.True_, 'cost': np.float64(1.0), 'goal_allowed': np.True_}
        >>> pp.init_planner(ExampleGeomArch())
        >>> # Inside the small circle at (8,8)
        >>> pp.query_point(8,8)
        {'cost': inf, 'traversable': np.False_, 'goal_allowed': np.False_}
        >>> # Outside the circle
        >>> pp.query_point(1,1)
        {'cost': 0.0, 'traversable': np.True_, 'goal_allowed': np.True_}
        >>> pp.init_planner(ExampleHybrid())
        >>> # Hybrid at (8,8): both grid and geom allow
        >>> pp.query_point(8,8)
        {'cost': inf, 'traversable': np.False_, 'goal_allowed': np.False_}
        >>> # Only grid (traversable/goal_allowed for grid)
        >>> pp.query_point(9,9)
        {'cost': 1.0, 'traversable': np.True_, 'goal_allowed': np.True_}
        >>> # Only grid at a restricted region
        >>> pp.query_point(2,2)
        {'cost': inf, 'traversable': np.False_, 'goal_allowed': np.False_}
        """
        kwargs = {'traversable': self.p.traversable,
                  'cost': self.p.cost,
                  'goal_allowed': self.p.goal_allowed}
        return self.env.get_point_path_properties(x, y, **kwargs)

    ## NOTE: Currently True means no collision (space free), this may be confusing for users
    def check_collision(self, x, y, geom=None, **kwargs):
        """
        Return True if traversable.

        - If shape is provided: acts as check_shape_collision.

        Examples
        --------
        >>> pp = BasePathPlanner()
        >>> pp.init_planner(ExampleGrid())
        >>> pp.check_collision(2,2)
        np.False_
        >>> pp.check_collision(9,9)
        np.True_
        >>> pp.init_planner(ExampleGeomArch())
        >>> pp.check_collision(8,8)
        np.False_
        >>> pp.check_collision(1,1)
        np.True_
        """
        if geom is None:
            return self.query_point(x, y)["traversable"]
        return self.check_shape_collision(x, y, geom, **kwargs)[0]

    def check_shape_collision(self, x, y, geom, shape_name="shape"):
        """
        Check if a given Geom moving to (x,y) collides with obstacles.
        
        Parameters
        ----------
        x, y : float
            Position to check
        geom : GeomPoint/GeomPoly/GeomLine
            The agent shape (Geom object)
        shape_name : str
            Name of agent shape

        Returns
        -------
        tuple (is_traversable, collision_info)
        """
        #print("check_shape_collision called")  # Already printing, so this works.
        if geom is None: # or self.p.agent_radius == 0.0:
            #print("Early return: no geom or zero radius")
            return self.query_point(x, y)["traversable"], {}
        shape = self.obj_getter(geom, shape_name=shape_name)
        if shape is None: # or self.p.agent_radius == 0.0:
            #print("Early return: failed to get buffered shape or zero radius")
            return self.query_point(x, y)["traversable"], {}

        try:
            query_shape = translate(shape, xoff=x, yoff=y)
            #print("Translated shape:", query_shape, query_shape.bounds)
        except Exception:
            #print(f"Warning: Could not translate shape: {e}")
            return self.query_point(x, y)["traversable"], {}
        coli = self.env.check_shape_collision(query_shape, obj_getter=self.obj_getter)
        return coli['is_traversable'], coli

# --- Segment-level collision ---
    def _query_segment_shape(self, x1, y1, x2, y2, geom, shape_name="shape",
                             resolution=None, **kwargs):
        """
        Sweep a shape along a segment, sampling at regular intervals.

        Returns traversability, total accumulated cost, and collision info.

        This is the shared logic used by both:
        - check_segment_collision (collision check only)
        - compute_path_cost (cost accumulation for shape agents)

        Parameters
        ----------
        x1, y1, x2, y2 : float
            Segment endpoints (center of the agent shape)
        geom : GeomPoint/GeomPoly/GeomLine
            The agent shape (Geom object)
        shape_name : str
            Name of agent shape
        resolution : float, optional
            Distance between sample points. If None, uses collision_check_resolution.

        Returns
        -------
        dict
            {
                "traversable": bool,
                "cost": float,          # total weighted cost along the segment
                "collision_info": dict,  # details if collision found
                "cells_visited": set,   # all (grid_x, grid_y) cells the shape overlapped
            }
        """
        if resolution is None:
            resolution = getattr(self.p, 'collision_check_resolution', 0.5)

        shape = self.obj_getter(geom, shape_name)
        if shape is None:
            # Fallback to point-based check
            is_free, collision_pts = self.check_segment_collision(x1, y1, x2, y2,
                                                                  shape_name=shape_name)
            if not is_free:
                return {"traversable": False, "cost": float('inf'),
                        "collision_info": {"blocked_cells": [], "blocked_geoms": []},
                        "cells_visited": set()}
            # Point fallback cost
            pt1 = self.query_point(x1, y1, **kwargs)
            pt2 = self.query_point(x2, y2, **kwargs)
            c1 = pt1["cost"] if pt1["cost"] > 0 else 1.0
            c2 = pt2["cost"] if pt2["cost"] > 0 else 1.0
            avg = 0.5 * (c1 + c2)
            segdist = math.hypot(x2 - x1, y2 - y1)
            return {"traversable": True, "cost": avg * segdist,
                    "collision_info": {}, "cells_visited": set()}

        distance = math.hypot(x2 - x1, y2 - y1)
        num_samples = max(2, int(distance / resolution) + 1)
        step_dist = distance / (num_samples - 1) if num_samples > 1 else 0.0

        total_cost = 0.0
        cells_visited = set()
        collision_info = {"blocked_cells": [], "blocked_geoms": []}

        for i in range(num_samples):
            t = i / (num_samples - 1) if num_samples > 1 else 0.0
            x = x1 + t * (x2 - x1)
            y = y1 + t * (y2 - y1)

            # Translate the agent shape to the sample position
            try:
                query_shape = translate(shape, xoff=x, yoff=y)
            except Exception:
                return {"traversable": False, "cost": float('inf'),
                        "collision_info": collision_info, "cells_visited": cells_visited}

            # --- Check grid cells (Coords / Hybrid) ---
            t, c, coli, cells = self.env.check_shape_properties(query_shape,
                                                                obj_getter=self.obj_getter,
                                                                **kwargs)
            if not t:
                return {"traversable": t, "cost": total_cost,
                        "collision_info": collision_info, "cells_visited": cells_visited}

            # Weight the sample cost by the step distance
            # Use 1.0 as baseline if sample_cost is 0 (free space has unit cost)
            effective_cost = c if c > 0 else 1.0
            total_cost += effective_cost * step_dist

        return {"traversable": True, "cost": total_cost,
                "collision_info": collision_info, "cells_visited": cells_visited}

    def check_segment_collision(self, x1, y1, x2, y2, geom=None, shape_name="shape",
                                resolution=None):
        """
        Check if a line segment from (x1, y1) to (x2, y2) is collision-free.
        
        If geom is provided, performs a swept-volume check (shape along segment).
        If geom is None, performs a point-based check.
        
        Parameters
        ----------
        x1, y1, x2, y2 : float
            Segment endpoints
        geom : GeomPoint/GeomPoly/GeomLine, optional
            The agent shape. If None, treats agent as a point.
        shape_name : str
            Name of agent shape
        resolution : float, optional
            Distance between sample points for shape checks.
            If None, uses collision_check_resolution.
        
        Returns
        -------
        tuple (is_free, collision_info)
            is_free : bool
            collision_info : list of collision points (point mode) or dict (shape mode)
        """
        if geom is not None:
            result = self._query_segment_shape(x1, y1, x2, y2, geom,
                                            shape_name=shape_name,
                                            resolution=resolution)
            return result["traversable"], result["collision_info"]
        else:
            return self.env.check_segment_collision(x1, y1, x2, y2, obj_getter=self.obj_getter)

    def check_goal_feasible(self, goal, geom=None, **kwargs):
        """
        Check whether goal is feasible for a shaped agent.
        
        Examples
        --------
        >>> pp = BasePathPlanner()
        >>> pp.init_planner(ExampleGrid())
        >>> # Not traversable (2,2) and not goal_allowed
        >>> pp.check_goal_feasible((2,2))['feasible']
        False
        >>> # Traversable and goal_allowed region!
        >>> pp.check_goal_feasible((9,9))['feasible']
        True
        >>> pp.init_planner(ExampleGeomArch())
        >>> # Inside the small circle at (8,8): not traversable and not goal_allowed
        >>> pp.check_goal_feasible((8,8))['feasible']
        False
        >>> # Outside circle: traversable, goal_allowed
        >>> pp.check_goal_feasible((1,1))['feasible']
        True
        """
        x, y = goal
        
        if geom is not None:
            # Use shape-aware collision
            is_free, collision_info = self.check_shape_collision(x, y, geom, **kwargs)
            if not is_free:
                return {"feasible": False,
                        "reason": "Goal position causes agent to collide with obstacles.",
                        "collision_info": collision_info}
        else:
            # Fallback to point query
            info = self.query_point(x, y)
            if not info["traversable"] or not info["goal_allowed"]:
                return {"feasible": False,
                        "reason": "Goal point is not in traversable/goal-allowed region.",
                        "point_info": info}
        
        return {"feasible": True, "reason": "Goal point is valid."}

    def validate_path(self, path, geom=None, use_shape_collision=False, **kwargs):
        """
        Validate that all segments are free of collisions.

        Examples
        --------
        >>> pp = BasePathPlanner()
        >>> pp.init_planner(ExampleGrid())
        >>> pp.validate_path([(1, 1)])
        (False, None, {'error': 'Path too short'})
        """
        if len(path) < 2:
            return False, None, {"error": "Path too short"}

        if geom is not None:
            # Check shape collision at waypoints
            for i, (x, y) in enumerate(path):
                free, info = self.check_shape_collision(x, y, geom, **kwargs)
                if not free:
                    return False, i, {"error": f"Shape collision at waypoint {i}", "info": info}

            # If swept-collision requested, check shape along segments
            if use_shape_collision:
                for i in range(len(path) - 1):
                    x1, y1 = path[i]
                    x2, y2 = path[i + 1]
                    free, info = self.check_segment_collision(x1, y1, x2, y2, geom=geom, **kwargs)
                    if not free:
                        return False, i, {"error": f"Shape collision along segment {i}", "info": info}

            return True, None, {}

        else:
            for i in range(len(path) - 1):
                (x1, y1), (x2, y2) = path[i], path[i+1]

                free, coll = self.check_segment_collision(x1, y1, x2, y2, **kwargs)
                if not free:
                    return False, i, {"invalid_segment": i, "collision_points": coll}

        return True, None, {}


# --- Cost/metrics ---
    ## TODO: need to fix this to use calc_metric
    def compute_path_cost(self, path, geom=None, shape_name="shape", cost_fn=None, **kwargs):
        """
        Compute path cost.

        If geom is None (point agent): uses the existing trapezoidal-average
        point-query model (avg endpoint cost × segment length).

        If geom is provided (shape agent): sweeps the shape along each segment,
        accumulating the cost of all cells/obstacles the agent overlaps.

        Parameters
        ----------
        path : list of (x, y) tuples
            The path waypoints.
        geom : GeomPoint/GeomPoly/GeomLine, optional
            The agent shape. If None, treat agent as a point.
        shape_name : str
            Name for shape lookup.
        cost_fn : callable, optional
            User-supplied cost function override, see PathPlanBase.cost_function.

        Returns
        -------
        float
            Total path cost. Returns inf if path is infeasible.

        Examples
        --------
        >>> pp = BasePathPlanner()
        >>> pp.init_planner(ExampleGrid())
        >>> pp.compute_path_cost([(1, 1)])
        inf
        """
        if len(path) < 2:
            return float('inf')

        segment_costs = []

        for i in range(len(path) - 1):
            x1, y1 = path[i]
            x2, y2 = path[i + 1]

            if geom is None:
                is_free, _ = self.check_segment_collision(x1, y1, x2, y2, **kwargs)
                if not is_free:
                    return float('inf')

                pt1 = self.query_point(x1, y1)
                pt2 = self.query_point(x2, y2)

                if not pt1["traversable"] or not pt2["traversable"]:
                    return float('inf')

                c1 = pt1["cost"]
                c2 = pt2["cost"]

                if c1 == float('inf') or c2 == float('inf'):
                    return float('inf')

                # Use average cost; default to 1.0 if cost is 0 (free space baseline)
                avg = 0.5 * ((c1 if c1 > 0 else 1.0) + (c2 if c2 > 0 else 1.0))
                segdist = math.hypot(x2 - x1, y2 - y1)
                segment_costs.append(avg * segdist)

            else:
                result = self._query_segment_shape(x1, y1, x2, y2, geom,
                                                shape_name=shape_name)
                if not result["traversable"]:
                    return float('inf')

                segment_costs.append(result["cost"])

        # Apply custom cost function if provided
        return self.cost_function(path, segment_costs, cost_fn=cost_fn, **kwargs)

    def cost_function(self, path, segment_costs, **kwargs):
        """
        User-definable/overridable cost function.

        Default behavior is to sum segment_costs or allow a custom-provided user cost
        function of the form:
            User-provided cost function of form:
                fn(path, planner)  -> float,
                fn(path)           -> float, or
                fn(segment_costs)  -> float

        Parameters
        ----------
        path : tuple
            Tuple of points for the path.
        segment_costs : list
            List of costs returned from "cost" attribute in the environment over the path.
        **kwargs: kwargs
            Keyword arguments to the cost function.

        Returns
        -------
        cost : float
            Total cost over the path.
        """
        if kwargs.get('cost_fn') is not None:
            fn = kwargs.get('cost_fn')
            try:
                return float(fn(path, self))
            except TypeError:
                pass
            try:
                return float(fn(path))
            except TypeError:
                pass
            try:
                return float(fn(segment_costs))
            except Exception as e:
                print(f"Warning: custom cost function failed: {e}")
        return sum(segment_costs)

    def compute_path_length(self, path):
        """
        Compute the total length of a path.
        
        Parameters
        ----------
        path : sequence of (x, y) tuples
            The path points
        
        Returns
        -------
        float
            Total length of the path (sum of segment distances)

        Examples
        --------
        >>> pp = BasePathPlanner()
        >>> round(pp.compute_path_length([(0,0), (3,4)]),2)
        5.0
        >>> pp.compute_path_length([(0,0)])
        0.0
        >>> round(pp.compute_path_length([(0,0), (0,5), (5,5)]), 2)
        10.0
        """
        if len(path) < 2:
            return 0.0
        
        total_length = 0.0
        for i in range(len(path) - 1):
            x1, y1 = path[i]
            x2, y2 = path[i + 1]
            dx = x2 - x1
            dy = y2 - y1
            total_length += math.hypot(dx, dy)
        
        return total_length

    def compute_number_path_steps(self, path):
        """
        Compute number of waypoints in a path.

        Examples
        --------
        >>> pp = BasePathPlanner()
        >>> pp.compute_number_path_steps([(0,0), (1,1), (2,2)])
        3
        >>> pp.compute_number_path_steps([])
        0
        """
        return len(path)


# --- Planning ---
    def compute_path(self, start, goal, planner=None, geom=None, **kwargs):
        """
        Use external planner to compute a path.

        Parameters
        ----------
        start : tuple
            Starting point.
        goal : tuple
            End point.
        planner : method
            Method to call of form func(start, end, path_planner, **kwargs)
        geom : str
            Name of geom to check buffers against for feasiblity.
        **kwargs
            Keyword arguments to planner.

        Examples
        --------
        >>> pp = BasePathPlanner()
        >>> pp.init_planner(ExampleGrid())
        >>> straight = lambda start, goal, planner, **kw: [start, goal]
        >>> path = pp.compute_path((2, 7), (9, 9), planner=straight)
        >>> path
        ((2, 7), (9, 9))
        >>> pp.s.planned
        True
        """
        goal_check = self.check_goal_feasible(goal, geom=geom)
        if not goal_check["feasible"]:
            self.s.replan_reasons.append(goal_check["reason"])
            self.s.flightplan = ()
            self.s.planned = False
            return ()

        planner = planner
        if planner is None:
            raise RuntimeError("No planner supplied.")

        path = planner(start, goal, self, **kwargs)

        self.s.computation_history.append({"start": start,
                                           "goal": goal,
                                           "path": path,
                                           "cost": self.compute_path_cost(path) if path else None,})

        self.s.flightplan = tuple(path) if path else ()
        self.s.pt = 0
        self.s.planned = bool(path)

        return self.s.flightplan

    def plan_and_validate(self, start, goal, planner=None, geom=None, use_shape_collision=False, **kwargs):
        """
        Plan, validate, and if needed replan.
        """
        attempts = 0
        max_attempts = getattr(self.p, "max_replan_attempts", 3)
        self.s.last_valid_path = ()

        while attempts < max_attempts:
            path = self.compute_path(start, goal, planner, geom=geom, **kwargs)

            if not path:
                attempts += 1
                self.s.replan_reasons.append("Planner returned empty path.")
                continue

            valid, bad_idx, details = self.validate_path(path, geom=geom, use_shape_collision=use_shape_collision)
            if valid:
                self.s.last_valid_path = tuple(path)
                self.s.replanning_triggered = False
                return path, attempts

            self.rejected_paths.s.append({"path": path,
                                          "invalid_segment": bad_idx,
                                          "details": details,
                                          "attempt": attempts,})

            self.s.replan_reasons.s.append(f"Invalid segment {bad_idx}")
            attempts += 1

        self.s.replanning_triggered = True
        return (), attempts
        #return getattr(self.s, "last_valid_path", ()), attempts

# --- Stepping / movement ---
    def next_position(self):
        """
        Return the next point in flightplan.

        Examples
        --------
        >>> pp = BasePathPlanner()
        >>> pp.s.flightplan = ((0, 0), (1, 1), (2, 2))
        >>> pp.s.planned = True
        >>> pp.s.pt = 0
        >>> pp.next_position()
        (0, 0)
        >>> pp.next_position()
        (1, 1)
        >>> pp.next_position()
        (2, 2)
        >>> pp.next_position() is None
        True
        """
        if not self.s.planned or not self.s.flightplan:
            return None

        if self.s.pt >= len(self.s.flightplan):
            return None

        wp = self.s.flightplan[self.s.pt]
        self.s.pt += 1
        return wp

    def get_environment_bounds(self, start=None, goal=None, pad=20.0):
        """
        Return (min_x, min_y, max_x, max_y) for sampling.
    
        Order is (min_x, min_y, max_x, max_y) — MUST match _sample_random_point.
    
        Grid / Hybrid : derived from grid x_size/y_size * blocksize.
        Pure Geom     : derived from the union of obstacle shape bounds.
        Fallback      : a padded box around start & goal.
        """
        return self.env.get_path_bounds(start=start, goal=goal, pad=pad,
                                        obj_getter=self.obj_getter)

# ==============================================================================
# SHARED HELPERS
# ==============================================================================
def _segment_free(path_planner, p1, p2, geom=None):
    """Return True if the segment p1->p2 is collision-free (unpacks the tuple)."""
    is_free, _info = path_planner.check_segment_collision(
        p1[0], p1[1], p2[0], p2[1], geom=geom)
    return is_free


def _goal_feasible(path_planner, goal, geom=None):
    """Return True if goal is feasible (reads the dict's 'feasible' key)."""
    return path_planner.check_goal_feasible(goal, geom=geom)["feasible"]





def _sample_random_point(bounds):
    min_x, min_y, max_x, max_y = bounds
    return (random.uniform(min_x, max_x), random.uniform(min_y, max_y))


def _sample_around_goal(goal, radius=50.0):
    angle = random.uniform(0, 2 * math.pi)
    dist = random.uniform(0, radius)
    return (goal[0] + dist * math.cos(angle), goal[1] + dist * math.sin(angle))


def _find_nearest_node(tree, point):
    nearest, min_dist = None, float('inf')
    for node in tree:
        d = math.hypot(node[0] - point[0], node[1] - point[1])
        if d < min_dist:
            min_dist, nearest = d, node
    return nearest


def _extend_towards(from_point, to_point, step_size):
    dx = to_point[0] - from_point[0]
    dy = to_point[1] - from_point[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-9:
        return from_point
    if dist <= step_size:
        return to_point
    scale = step_size / dist
    return (from_point[0] + dx * scale, from_point[1] + dy * scale)


def _sample_neighbors(pos, step_size):
    """8-directional neighbors for continuous / grid-agnostic A*."""
    x, y = pos
    return [
        (x + step_size, y), (x - step_size, y),
        (x, y + step_size), (x, y - step_size),
        (x + step_size, y + step_size), (x + step_size, y - step_size),
        (x - step_size, y + step_size), (x - step_size, y - step_size),
    ]


def _get_neighbors_astar(pos, path_planner, step_size):
    """
    Neighbor generator for A*.

    Uses Coords.get_neighbors() when available, else 8-directional sampling.
    """
    if isinstance(path_planner.env, Coords):
        coords = path_planner.env
    elif isinstance(path_planner.env, Environment) and hasattr(path_planner, 'c'):
        coords = path_planner.env.c
    else:
        return _sample_neighbors(pos, step_size)
    return list(coords.get_neighbors(pos[0], pos[1], direction="all"))


# ==============================================================================
# A* ALGORITHM
# ==============================================================================
def astar_planner(start, goal, path_planner, **kwargs):
    """A* integrated with BasePathPlanner."""
    max_iterations = kwargs.get("max_iterations", 5000)
    step_size = kwargs.get("step_size", getattr(path_planner.p, 'max_distance', 5.0))
    goal_tol = kwargs.get("goal_threshold", 0.5)
    geom = kwargs.get("geom", None)

    # Validate endpoints up front
    if not path_planner.query_point(start[0], start[1])["traversable"]:
        print(f"A*: Start {start} is not traversable")
        return []
    if not _goal_feasible(path_planner, goal, geom):      # FIX: use ['feasible']
        print(f"A*: Goal {goal} is not feasible")
        return []

    def heuristic(pos):
        return math.hypot(goal[0] - pos[0], goal[1] - pos[1])

    open_set = []
    counter = 0
    heapq.heappush(open_set, (heuristic(start), counter, start))
    counter += 1

    came_from = {start: None}
    g_score = {start: 0.0}
    closed_set = set()

    for _ in range(max_iterations):
        if not open_set:
            break
        _, _, current = heapq.heappop(open_set)

        if current in closed_set:
            continue

        # Goal reached AND final segment verified clear   # FIX: restore seg check
        if math.hypot(current[0] - goal[0], current[1] - goal[1]) < goal_tol:
            if _segment_free(path_planner, current, goal, geom):
                path = _reconstruct_path(came_from, current)
                if path[-1] != tuple(goal):
                    path.append(goal)
                return path

        closed_set.add(current)

        for neighbor in _get_neighbors_astar(current, path_planner, step_size):
            neighbor = tuple(neighbor)
            if neighbor in closed_set:
                continue
            if not _segment_free(path_planner, current, neighbor, geom):
                continue

            segment_cost = path_planner.compute_path_cost([current, neighbor], geom=geom)
            if segment_cost == float('inf'):              # FIX: skip blocked cost
                continue

            tentative_g = g_score[current] + segment_cost
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f = tentative_g + heuristic(neighbor)
                heapq.heappush(open_set, (f, counter, neighbor))
                counter += 1

    print("A*: No path found")
    return []


def _reconstruct_path(came_from, current):
    path = [current]
    while came_from.get(current) is not None:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


# ==============================================================================
# RRT ALGORITHM
# ==============================================================================
def rrt_planner(start, goal, path_planner, **kwargs):
    """RRT integrated with BasePathPlanner."""
    max_iterations = kwargs.get("max_iterations", 5000)
    step_size = kwargs.get("step_size", getattr(path_planner.p, 'max_distance', 5.0))
    goal_bias = kwargs.get("goal_bias", 0.1)
    goal_threshold = kwargs.get("goal_threshold", 1.0)
    geom = kwargs.get("geom", None)

    # Normalize to tuples so dictionary keys compare consistently
    start = tuple(start)
    goal = tuple(goal)

    if not path_planner.query_point(start[0], start[1])["traversable"]:
        print(f"RRT: Start {start} is not traversable")
        return []
    if not _goal_feasible(path_planner, goal, geom):
        print(f"RRT: Goal {goal} is not feasible")
        return []

    env_bounds = path_planner.get_environment_bounds(start=start, goal=goal)
    tree = {start: None}

    for iteration in range(max_iterations):
        # --- Sample ---
        if random.random() < goal_bias:
            rand_point = goal
        elif env_bounds:
            rand_point = _sample_random_point(env_bounds)
        else:
            rand_point = _sample_around_goal(goal)

        # --- Steer toward the sample ---
        nearest = _find_nearest_node(tree, rand_point)
        new_point = _extend_towards(nearest, rand_point, step_size)

        # --- Reject non-finite points (prevents runaway segment checks) ---
        if not all(math.isfinite(c) for c in new_point):
            continue

        # --- Edge case: new_point landed exactly on the goal ---
        if new_point == goal:
            if _segment_free(path_planner, nearest, goal, geom):
                if goal not in tree:
                    tree[goal] = nearest
                return _reconstruct_rrt_path(tree, goal)
            continue

        # --- Skip if this point is already a node (prevents parent cycles) ---
        if new_point in tree:
            continue

        # --- Collision check on the new edge ---
        if not _segment_free(path_planner, nearest, new_point, geom):
            continue

        # --- Register the new node ---
        tree[new_point] = nearest

        # --- Try to connect to the goal ---
        if math.hypot(new_point[0] - goal[0], new_point[1] - goal[1]) < goal_threshold:
            if _segment_free(path_planner, new_point, goal, geom):
                if goal not in tree:                 # don't overwrite an existing goal parent
                    tree[goal] = new_point
                return _reconstruct_rrt_path(tree, goal)

    print(f"RRT: No path found after {max_iterations} iterations")
    return []


def _reconstruct_rrt_path(tree, current):
    """Reconstruct RRT path from goal back to start via parent links."""
    path = [current]
    seen = {current}
    while current in tree and tree[current] is not None:
        current = tree[current]
        if current in seen:            # cycle detected — stop gracefully
            print("RRT: warning, cycle in tree during reconstruction")
            break
        seen.add(current)
        path.append(current)
    path.reverse()
    return path


# ==============================================================================
# RRT* ALGORITHM (RRT with rewiring)
# ==============================================================================
# ==============================================================================
# RRT* ALGORITHM (RRT with rewiring)
# ==============================================================================
def _is_descendant(candidate_idx, potential_ancestor_idx, parents):
    """
    Return True if `candidate_idx` is a descendant of `potential_ancestor_idx`
    (i.e., walking up candidate's parent chain reaches potential_ancestor_idx).

    Used to prevent rewiring from creating a cycle: we must never set a node's
    parent to one of its own descendants.
    """
    seen = set()
    cur = candidate_idx
    while cur is not None:
        if cur in seen:            # defensive: existing cycle, treat as descendant
            return True
        seen.add(cur)
        if cur == potential_ancestor_idx:
            return True
        cur = parents.get(cur)
    return False

def rrt_star_planner(start, goal, path_planner, **kwargs):
    """RRT* integrated with BasePathPlanner. Rewires the tree for lower-cost paths."""
    max_iterations = kwargs.get("max_iterations", 5000)
    step_size = kwargs.get("step_size", getattr(path_planner.p, 'max_distance', 5.0))
    goal_bias = kwargs.get("goal_bias", 0.15)
    rewire_radius = kwargs.get("rewire_radius", max(step_size * 2.0, 1.0))
    goal_threshold = kwargs.get("goal_threshold", 1.0)
    geom = kwargs.get("geom", None)

    start = tuple(start)
    goal = tuple(goal)

    if not path_planner.query_point(start[0], start[1])["traversable"]:
        print(f"RRT*: Start {start} is not traversable")
        return []
    if not _goal_feasible(path_planner, goal, geom):
        print(f"RRT*: Goal {goal} is not feasible")
        return []

    env_bounds = path_planner.get_environment_bounds(start=start, goal=goal)

    nodes = {0: start}
    parents = {0: None}
    costs = {0: 0.0}
    node_count = 1

    best_goal_cost = float('inf')
    best_goal_path = []

    for iteration in range(max_iterations):
        print(f"RRT* iter {iteration}, tree size {len(nodes)}")   # DEBUG: outer loop

        # 1. Sample
        if random.random() < goal_bias:
            rand_point = goal
        elif env_bounds:
            rand_point = _sample_random_point(env_bounds)
        else:
            rand_point = _sample_around_goal(goal)
        print(f"    [1] sampled {rand_point}")                     # DEBUG

        # 2. Find nearest existing node
        nearest_idx, nearest = None, None
        min_dist = float('inf')
        for idx, node in nodes.items():
            d = math.hypot(node[0] - rand_point[0], node[1] - rand_point[1])
            if d < min_dist:
                min_dist, nearest_idx, nearest = d, idx, node
        print(f"    [2] nearest_idx={nearest_idx}, nearest={nearest}")  # DEBUG

        # 3. Steer
        new_node = tuple(_extend_towards(nearest, rand_point, step_size))
        print(f"    [3] new_node={new_node}")                     # DEBUG

        if not all(math.isfinite(c) for c in new_node):
            print("    [3a] non-finite, skipping")               # DEBUG
            continue

        if any(existing == new_node for existing in nodes.values()):
            print("    [3b] duplicate node, skipping")           # DEBUG
            continue

        # 4. Traversable?
        if not path_planner.query_point(new_node[0], new_node[1])["traversable"]:
            print("    [4] not traversable, skipping")           # DEBUG
            continue

        # 5. Edge collision-free?
        print("    [5] checking edge from nearest...")           # DEBUG
        if not _segment_free(path_planner, nearest, new_node, geom):
            print("    [5] edge blocked, skipping")              # DEBUG
            continue
        print("    [5] edge OK")                                 # DEBUG

        # 6. Choose best parent
        print("    [6] choosing best parent...")                 # DEBUG
        best_parent_idx = nearest_idx
        best_parent_cost = costs[nearest_idx] + math.hypot(
            new_node[0] - nearest[0], new_node[1] - nearest[1])
        for cand_idx, cand in nodes.items():
            dist = math.hypot(new_node[0] - cand[0], new_node[1] - cand[1])
            if dist < rewire_radius:
                if not _segment_free(path_planner, cand, new_node, geom):
                    continue
                cand_cost = costs[cand_idx] + dist
                if cand_cost < best_parent_cost:
                    best_parent_cost = cand_cost
                    best_parent_idx = cand_idx
        print(f"    [6] best_parent_idx={best_parent_idx}")      # DEBUG

        # 7. Register
        this_idx = node_count
        nodes[this_idx] = new_node
        parents[this_idx] = best_parent_idx
        costs[this_idx] = best_parent_cost
        node_count += 1
        print(f"    [7] registered as idx {this_idx}")           # DEBUG

        # 8. Rewire
        print("    [8] rewiring...")                             # DEBUG
        for cand_idx, cand in list(nodes.items()):
            if cand_idx == this_idx:
                continue
            dist = math.hypot(new_node[0] - cand[0], new_node[1] - cand[1])
            if dist < rewire_radius:
                if _is_descendant(this_idx, cand_idx, parents):
                    print(f"    [8] skip rewire {cand_idx} (would cycle)")  # DEBUG
                    continue
                if not _segment_free(path_planner, new_node, cand, geom):
                    continue
                new_cost = costs[this_idx] + dist
                if new_cost < costs[cand_idx]:
                    parents[cand_idx] = this_idx
                    costs[cand_idx] = new_cost
        print("    [8] rewire done")                             # DEBUG

        # 9. Goal connection
        dist_to_goal = math.hypot(new_node[0] - goal[0], new_node[1] - goal[1])
        if dist_to_goal < goal_threshold:
            print("    [9] attempting goal connection...")       # DEBUG
            if _segment_free(path_planner, new_node, goal, geom):
                goal_cost = costs[this_idx] + dist_to_goal
                if goal_cost < best_goal_cost:
                    print("    [9] reconstructing path...")      # DEBUG
                    best_goal_cost = goal_cost
                    best_goal_path = _reconstruct_rrt_star_path(
                        this_idx, parents, nodes, goal)
                    print("    [9] reconstruction done")         # DEBUG

    if best_goal_path:
        return best_goal_path
    print(f"RRT*: No path found after {max_iterations} iterations")
    return []

def _reconstruct_rrt_star_path(end_idx, parents, nodes, goal):
    """Reconstruct RRT* path from root to goal using index-based parent links."""
    path = [goal]
    seen = set()
    current_idx = end_idx
    while current_idx is not None:
        if current_idx in seen:            # cycle guard — stop gracefully
            print("RRT*: warning, cycle in parent links during reconstruction")
            break
        seen.add(current_idx)
        path.append(nodes[current_idx])
        current_idx = parents[current_idx]
    path.reverse()
    return path


#################################################################################
# --- Dummy environment for testing ---

# Minimal State, Parameter for doc-test obstacles
class ExampleObstacleState(State):
    cost: float = 2.0
    traversable: bool = False
    goal_allowed: bool = False

class ExampleObstacleParam(GeomParameter):
    coordinates: tuple = (8.0, 8.0)   # Circle centered on (0,0)
    buffer_around: float = 0.5        # Small radius

class ExampleGeomPoint(GeomPoint):
    container_p = ExampleObstacleParam
    container_s = ExampleObstacleState

class ExampleGeomArch(GeomArchitecture):
    def init_architecture(self, **kwargs):
        self.add_geom("obstacle", ExampleGeomPoint)


# Minimal ExampleGrid for grid queries
class ExampleCoordsParam(CoordsParam):
    x_size: int = 10
    y_size: int = 10
    blocksize: float = 1.0

class ExampleGrid(Coords):
    container_p = ExampleCoordsParam
    feature_traversable = (bool, True)     
    feature_goal_allowed = (bool, True)
    feature_cost = (float, 1.0)
    def init_properties(self, **kwargs):
        self.set_range("traversable", False, xmin=0, xmax=5, ymin=0, ymax=5, inclusive=False)
        self.set_range("goal_allowed", False, xmin=0, xmax=5, ymin=0, ymax=5, inclusive=False)
        self.set_range("cost", float("inf"), xmin=0, xmax=5, ymin=0, ymax=5, inclusive=False)


# Hybrid
class ExampleHybrid(Environment):
    coords_c = ExampleGrid
    arch_ga = ExampleGeomArch


from fmdtools.define.block.function import Function

class ExamplePlannerFunction(Function):
    flow_env = ExampleHybrid
    object_plan = BasePathPlanner
    default_track = Function.default_track + ['plan']

    def init_block(self, **kwargs):
        self.plan.init_planner(self.env)



if __name__ == "__main__":
    ef = ExamplePlannerFunction()
    # hist = ef.plan.create_hist([1,2])
    import doctest
    doctest.testmod(verbose=True)