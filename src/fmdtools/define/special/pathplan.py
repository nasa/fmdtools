#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Module for representing path planners with the :class:`PathPlannerBase` class.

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
import traceback
from shapely.geometry import Point as ShapelyPoint              ## NOTE: maybe use GeomPoint instead
from shapely.geometry import LineString as ShapelyLineString    ## NOTE: maybe use GeomLine instead
from shapely.geometry import box as shapely_box
from shapely.affinity import translate

from fmdtools.define.container.state import State
from fmdtools.define.container.parameter import Parameter
from fmdtools.define.object.coords import Coords, CoordsParam
from fmdtools.define.object.coords import create_bresenham_line, create_dda_line
from fmdtools.define.object.geom import GeomPoint, GeomParameter, default_shape_getter
from fmdtools.define.architecture.geom import GeomArchitecture
from fmdtools.define.object.base import BaseObject
from fmdtools.define.special.environment import Environment


class PathPlannerState(State):
    """
    Generic planner state:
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


class PathPlannerParameter(Parameter):
    """
    Static planner parameters (set at initialization).
    """
    max_distance: float = 5.0
    blocksize: float = 2.5
    agent_radius: float = 0.0 # Optional - agent's circular radius
    planner = None
    
    # Validation parameters
    path_validation_enabled: bool = True
    replanning_enabled: bool = True
    max_replan_attempts: int = 3
    collision_check_resolution: float = 0.5



class PathPlannerBase(BaseObject):
    """
    Universal base path planner for both Coords (grid) and Geom/GeomArchitecture (continuous)
    environments.

    Users can supply a custom cost function via:
        planner.cost_function = fn

    where fn is one of:
        fn(path, planner)  -> float
        fn(path)           -> float
        fn(segment_costs)  -> float
    """

    __slots__ = ('env', 'cost_function',
                 'computation_history', 'rejected_paths', 'replan_reasons',)

    # Container references
    container_s = PathPlannerState   # PathPlannerState
    container_p = PathPlannerParameter   # PathPlannerParameter
    #container_m = None   # Mode

    def __init__(self, cost_function=None, **kwargs):
        super().__init__(**kwargs)
        self.env = None
        self.cost_function = None #have the user set externally

        self.computation_history = []
        self.rejected_paths = []
        self.replan_reasons = []


# --- Environment initialization ---    
    def init_environment(self, env):
        """
        Initialize with either Coords, Geom, or GeomArchitecture.

        Examples
        --------
        >>> pp = PathPlannerBase()
        >>> pp.init_environment(None)
        Traceback (most recent call last):
            ...
        ValueError: Environment cannot be None.
        """
        if env is None:
            raise ValueError("Environment cannot be None.")

        self.env = env

    @property
    def get_env(self):
        """
        Examples
        --------
        >>> pp = PathPlannerBase()
        >>> pp.get_env
        Traceback (most recent call last):
            ...
        RuntimeError: Environment not initialized. Call init_environment() first.
        """
        if self.env is None:
            raise RuntimeError("Environment not initialized. Call init_environment() first.")
        return self.env


# --- Environment type detection ---
    def is_coords(self):
        """
        Returns True if current environment is Coords.

        Examples
        --------
        >>> pp = PathPlannerBase()
        >>> pp.init_environment(ExampleGrid())
        >>> pp.is_coords()
        True
        >>> pp.init_environment(ExampleGeomArch())
        >>> pp.is_coords()
        False
        >>> pp.init_environment(ExampleHybrid())
        >>> pp.is_coords()
        False
        """
        return isinstance(self.env, Coords)

    def is_geom_arch(self):
        """
        Returns True if current environment is GeomArchitecture.

        Examples
        --------
        >>> pp = PathPlannerBase()
        >>> pp.init_environment(ExampleGeomArch())
        >>> pp.is_geom_arch()
        True
        >>> pp.init_environment(ExampleGrid())
        >>> pp.is_geom_arch()
        False
        >>> pp.init_environment(ExampleHybrid())
        >>> pp.is_geom_arch()
        False
        """
        return isinstance(self.env, GeomArchitecture)

    def is_hybrid(self):
        """
        Returns True if environment is hybrid (has both grid and geoms).

        Examples
        --------
        >>> pp = PathPlannerBase()
        >>> pp.init_environment(ExampleHybrid())
        >>> pp.is_hybrid()
        True
        >>> pp.init_environment(ExampleGrid())
        >>> pp.is_hybrid()
        False
        """
        return isinstance(self.env, Environment)

    def _get_geom_arch(self):
        """
        Get the GeomArchitecture from the environment.
        
        Returns
        -------
        GeomArchitecture or None
            The geometry architecture, or None if not available
        
        Examples
        --------
        >>> pp = PathPlannerBase()
        >>> pp.init_environment(ExampleGeomArch())
        >>> pp._get_geom_arch() is pp.env
        True
        >>> pp.init_environment(ExampleHybrid())
        >>> isinstance(pp._get_geom_arch(), ExampleGeomArch)
        True
        >>> pp.init_environment(ExampleGrid())
        >>> pp._get_geom_arch() is None
        True
        """
        if self.is_geom_arch():
            return self.env
        elif self.is_hybrid():
            return self.env.ga
        return None

# --- Point-based queries ---
    ## TODO: I want to generalize the feature dictionary so the user can put in names, colors, etc.
    def _query_coords_cell(self, x, y):
        """
        Aggregate obstacle behavior from CoordsParam attributes.

        Each feature in coords.p.<name> must be a dict:
            {cost, traversable, goal_allowed}

        Examples
        --------
        >>> pp = PathPlannerBase()
        >>> pp.init_environment(ExampleGrid())
        >>> pp._query_coords_cell(2,2)
        {'traversable': np.False_, 'cost': inf, 'goal_allowed': np.False_}
        >>> pp._query_coords_cell(9,9)
        {'traversable': np.True_, 'cost': np.float64(1.0), 'goal_allowed': np.True_}
        """
        grid_env = self.env.c if self.is_hybrid() else self.env
        return grid_env.get_point_path_properties(x, y)

    def _query_geom_point(self, x, y):
        """
        Query a point against all geometries using GeomArchitecture.all_at().

        Examples
        --------
        >>> pp = PathPlannerBase()
        >>> pp.init_environment(ExampleGeomArch())
        >>> # Inside the small circle at (8,8)
        >>> pp._query_geom_point(8,8)
        {'cost': inf, 'traversable': np.False_, 'goal_allowed': np.False_}
        >>> # Outside the circle
        >>> pp._query_geom_point(1,1)
        {'cost': 0.0, 'traversable': np.True_, 'goal_allowed': np.True_}
        """
        # Get the GeomArchitecture
        geom_arch = self._get_geom_arch()
        return geom_arch.get_point_path_properties(x, y)
    
    def query_point(self, x, y, **kwargs):
        """
        Unified hybrid environment point query.

        Supports: Coords only, Geom only, or BOTH simultaneously

        Examples
        --------
        >>> pp = PathPlannerBase()
        >>> pp.init_environment(ExampleGrid())
        >>> # Not traversable, not goal_allowed
        >>> pp.query_point(2,2)
        {'traversable': np.False_, 'cost': inf, 'goal_allowed': np.False_}
        >>> # Traversable region
        >>> pp.query_point(9,9)
        {'traversable': np.True_, 'cost': np.float64(1.0), 'goal_allowed': np.True_}
        >>> pp.init_environment(ExampleGeomArch())
        >>> # Inside the small circle at (8,8)
        >>> pp.query_point(8,8)
        {'cost': inf, 'traversable': np.False_, 'goal_allowed': np.False_}
        >>> # Outside the circle
        >>> pp.query_point(1,1)
        {'cost': 0.0, 'traversable': np.True_, 'goal_allowed': np.True_}
        >>> pp.init_environment(ExampleHybrid())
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
        return self.env.get_point_path_properties(x, y, **kwargs)

    ## NOTE: Currently True means no collision (space free), this may be confusing for users
    def check_collision(self, x, y, geom=None, traversable='traversable', **kwargs):
        """
        Return True if traversable.

        - If shape is provided: acts as check_shape_collision.

        Examples
        --------
        >>> pp = PathPlannerBase()
        >>> pp.init_environment(ExampleGrid())
        >>> pp.check_collision(2,2)
        np.False_
        >>> pp.check_collision(9,9)
        np.True_
        >>> pp.init_environment(ExampleGeomArch())
        >>> pp.check_collision(8,8)
        np.False_
        >>> pp.check_collision(1,1)
        np.True_
        """
        if geom is None:
            return self.query_point(x, y, traversable=traversable)["traversable"]
        return self.check_shape_collision(x, y, geom, **kwargs)[0]

    def check_shape_collision(self, x, y, geom, shape_name="shape",
                              obj_getter=default_shape_getter, traversable='traversable'):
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
        obj_getter : function
            Function to call to get the correct buffers for a given object.
        
        Returns
        -------
        tuple (is_traversable, collision_info)
        """
        #print("check_shape_collision called")  # Already printing, so this works.
        if geom is None: # or self.p.agent_radius == 0.0:
            #print("Early return: no geom or zero radius")
            return self.query_point(x, y, traversable=traversable)["traversable"], {}
        shape = obj_getter(geom, shape_name=shape_name)
        if shape is None: # or self.p.agent_radius == 0.0:
            #print("Early return: failed to get buffered shape or zero radius")
            return self.query_point(x, y, traversable=traversable)["traversable"], {}

        try:
            query_shape = translate(shape, xoff=x, yoff=y)
            #print("Translated shape:", query_shape, query_shape.bounds)
        except Exception as e:
            #print(f"Warning: Could not translate shape: {e}")
            return self.query_point(x, y, traversable=traversable)["traversable"], {}
        coli = self.env.check_shape_collision(query_shape, obj_getter=obj_getter,
                                              traversable=traversable)
        return coli['is_traversable'], coli



# --- Segment-level collision ---
    def _query_segment_shape(self, x1, y1, x2, y2, geom, shape_name="shape",
                             obj_getter=default_shape_getter, resolution=None,
                             **kwargs):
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
        obj_getter : function
            Function to call to get the correct buffers for a given object.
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

        shape = obj_getter(geom, shape_name)
        if shape is None:
            # Fallback to point-based check
            is_free, collision_pts = self.check_segment_collision(x1, y1, x2, y2, shape_name=shape_name, obj_getter=obj_getter)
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
            t, c, coli, cells = self.env.check_shape_properties(query_shape, obj_getter=obj_getter, **kwargs)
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
                                obj_getter=default_shape_getter, resolution=None,
                                traversable='traversable'):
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
        obj_getter : function
            Function to call to get the correct buffers for a given object.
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
            return self.env.check_segment_collision(x1, y1, x2, y2,
                                                    traversable=traversable,
                                                    obj_getter=obj_getter)

    def check_goal_feasible(self, goal, geom=None, **kwargs):
        """
        Check whether goal is feasible for a shaped agent.
        
        Examples
        --------
        >>> pp = PathPlannerBase()
        >>> pp.init_environment(ExampleGrid())
        >>> # Not traversable (2,2) and not goal_allowed
        >>> pp.check_goal_feasible((2,2))['feasible']
        False
        >>> # Traversable and goal_allowed region!
        >>> pp.check_goal_feasible((9,9))['feasible']
        True
        >>> pp.init_environment(ExampleGeomArch())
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
        >>> pp = PathPlannerBase()
        >>> pp.init_environment(ExampleGrid())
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
            Name for get_buffered_shape lookup.
        cost_fn : callable, optional
            User-supplied cost function override.

        Returns
        -------
        float
            Total path cost. Returns inf if path is infeasible.

        Examples
        --------
        >>> pp = PathPlannerBase()
        >>> pp.init_environment(ExampleGrid())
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
        if cost_fn is not None:
            self.cost_function = cost_fn

        if self.cost_function is not None:
            fn = self.cost_function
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

        # Default: sum of segment costs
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
        >>> pp = PathPlannerBase()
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
        >>> pp = PathPlannerBase()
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

        Examples
        --------
        >>> pp = PathPlannerBase()
        >>> pp.init_environment(ExampleGrid())
        >>> straight = lambda start, goal, planner, **kw: [start, goal]
        >>> path = pp.compute_path((9, 9), (9, 9), planner=straight)
        >>> pp.s.planned
        True
        """
        goal_check = self.check_goal_feasible(goal, geom=geom)
        if not goal_check["feasible"]:
            self.replan_reasons.append(goal_check["reason"])
            self.s.flightplan = ()
            self.s.planned = False
            return ()

        planner = planner
        if planner is None:
            raise RuntimeError("No planner supplied.")

        path = planner(start, goal, self, **kwargs)

        self.computation_history.append({"start": start,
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
                self.replan_reasons.append("Planner returned empty path.")
                continue

            valid, bad_idx, details = self.validate_path(path, geom=geom, use_shape_collision=use_shape_collision)
            if valid:
                self.s.last_valid_path = tuple(path)
                self.s.replanning_triggered = False
                return path, attempts

            self.rejected_paths.append({"path": path,
                                        "invalid_segment": bad_idx,
                                        "details": details,
                                        "attempt": attempts,})

            self.replan_reasons.append(f"Invalid segment {bad_idx}")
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
        >>> pp = PathPlannerBase()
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


if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=True)