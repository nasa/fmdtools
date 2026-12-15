#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Defines :class:`GeomArchitecture` class for representing multiple geometries in a
:class:`Environment`.

Classes
-------
:class:`GeomArchitecture`: Architecture of multiple geometries.
:class:`ExGeomArch`: Example GeomArchitecture.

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
from shapely.geometry import LineString as ShapelyLineString

from fmdtools.define.architecture.base import Architecture
from fmdtools.define.container.parameter import Parameter
from fmdtools.analyze.common import setup_plot, handle_legend
from fmdtools.define.object.geom import BaseGeom, GeomJSON, default_shape_getter, extract_intersection_point
from fmdtools.define.object.geom import ExPoint, ExLine, ExPoly
from fmdtools.define.block.base import Block


class GeomArchitecture(Architecture):
    """
    Agglomeration of multiple geoms/shapes.

    Architecture is defined using add_shape method in user-defined init_shapes method.

    Examples
    --------
    for an architecture with the geoms already defined:

    >>> class ExGeomArch(GeomArchitecture):
    ...    def init_architecture(self, **kwargs):
    ...        self.add_geom("ex_point", ExPoint)
    ...        self.add_geom("ex_line", ExLine)
    ...        self.add_geom("ex_poly", ExPoly)
    ...        self.add_geom("ex_geom", p={'geojson': '{"type": "Point","coordinates": [1, 2]}'})
    ...    def dynamic_behavior(self):
    ...        if self.t.time >= 1.0:
    ...            self.geoms["ex_point"].s.buffer_around = self.t.time
    ...    def static_behavior(self):
    ...        self.geoms["ex_line"].s.buffer_around = self.geoms["ex_point"].s.buffer_around

    This can then be used in containing classes (e.g., environments) that need multiple
    geoms. We can then access the individual geoms in the geoms dict, e.g.,:

    >>> ega = ExGeomArch()
    >>> ega
    exgeomarch ExGeomArch
    - t=Time(time=-0.1, timers={})
    GEOMS:
    - ex_point=ExPoint(s=(occupied=False, buffer_around=1.0))
    - ex_line=ExLine(s=(occupied=False, buffer_around=1.0))
    - ex_poly=ExPoly(s=(occupied=False, buffer_around=1.0))
    - ex_geom=GeomJSON()
    >>> ega.geoms['ex_point'].s
    ExGeomState(occupied=False, buffer_around=1.0)
    >>> ega.h
    time:                         array(101)
    geoms.ex_point.s.occupied:    array(101)
    geoms.ex_point.s.buffer_around: array(101)
    geoms.ex_line.s.occupied:     array(101)
    geoms.ex_line.s.buffer_around: array(101)
    geoms.ex_poly.s.occupied:     array(101)
    geoms.ex_poly.s.buffer_around: array(101)
    >>> ega.return_mutables()
    ((), (False, 1.0), (False, 1.0), (False, 1.0), (np.float64(-0.1), np.int32(0), np.False_, np.False_, np.False_))

    GeomArchitectures are also simulable provided dynamic_behavior and static_behavior
    methods as shown below. Note that this behavior must be called externally,
    such as from a function, to have meaning in a broader modelling context.

    >>> ega(time=2.0)
    >>> ega
    exgeomarch ExGeomArch
    - t=Time(time=2.0, timers={})
    GEOMS:
    - ex_point=ExPoint(s=(occupied=False, buffer_around=2.0))
    - ex_line=ExLine(s=(occupied=False, buffer_around=2.0))
    - ex_poly=ExPoly(s=(occupied=False, buffer_around=1.0))
    - ex_geom=GeomJSON()
    >>> ExGeomArch.fromjson(ega.tojson(), name="fromjson")
    fromjson ExGeomArch
    - t=Time(time=2.0, timers={})
    GEOMS:
    - ex_point=ExPoint(s=(occupied=False, buffer_around=2.0))
    - ex_line=ExLine(s=(occupied=False, buffer_around=2.0))
    - ex_poly=ExPoly(s=(occupied=False, buffer_around=1.0))
    - ex_geom=GeomJSON()

    They should also copy independently:
    >>> ega2 = ega.copy()
    >>> ega2
    exgeomarch ExGeomArch
    - t=Time(time=2.0, timers={})
    GEOMS:
    - ex_point=ExPoint(s=(occupied=False, buffer_around=2.0))
    - ex_line=ExLine(s=(occupied=False, buffer_around=2.0))
    - ex_poly=ExPoly(s=(occupied=False, buffer_around=1.0))
    - ex_geom=GeomJSON()
    >>> ExGeomArch.fromjson(ega.tojson(), name="fromjson")
    fromjson ExGeomArch
    - t=Time(time=2.0, timers={})
    GEOMS:
    - ex_point=ExPoint(s=(occupied=False, buffer_around=2.0))
    - ex_line=ExLine(s=(occupied=False, buffer_around=2.0))
    - ex_poly=ExPoly(s=(occupied=False, buffer_around=1.0))
    - ex_geom=GeomJSON()
    >>> ega2.geoms['ex_point'].s.buffer_around = 4.0
    >>> ega.geoms['ex_point'].s.buffer_around
    2.0
    """

    container_p = Parameter
    __slots__= ("geoms",)
    default_track = ['geoms']
    all_possible = ['geoms']
    flexible_roles = ['geom']
    rolename = 'ga'

    def base_type(self):
        """Return fmdtools type of the model class."""
        return GeomArchitecture

    def init_architecture(self, **kwargs):
        """Use this placeholder method to define custom architectures."""
        pass

    def check_timestep(self):
        """Override default timestep checking since t is not used (but inherited)."""
        pass

    def check_geom_class(self, gclass, baseclass):
        """Check that geom class/object inherits from given base class."""
        try:
            if not issubclass(gclass, baseclass):
                raise Exception("gclass "+gclass+" not a "+baseclass.__name__)
        except TypeError:
            if not isinstance(gclass, baseclass):
                raise Exception("gclass "+gclass+" not a "+baseclass.__name__)

    def add_geom(self, name, gclass=GeomJSON, **kwargs):
        """
        Add/instantiate an individual geom to the architecture.

        By default the geom is a GeomJSON, which matches provided geomjson.
        Can also use a custom class like GeomPoint/GeomLine/GeomPoly.

        Parameters
        ----------
        name : str
            Name for the geom.
        gclass : BaseGeom, optional
            Class to instantiate. The default is GeomJSON.
        **kwargs : kwargs
            Keyword arguments to the class.
        """
        self.check_geom_class(gclass, BaseGeom)
        self.add_flex_role_obj("geoms", name, objclass=gclass, **kwargs)

    def all_at(self, *pt):
        """
        Find all geoms (and buffers) a given is at.

        Parameters
        ----------
        *pt : x,y
            x, y, z location to check.

        Returns
        -------
        all_at : dict
            Names of geoms where the point is at (and their properties)

        Examples
        --------
        >>> exga = ExGeomArch()
        >>> exga.all_at(1.0, 1.0)
        {'ex_point': ['shape', 'on', 'around'], 'ex_line': ['shape', 'on', 'around'], 'ex_poly': ['shape', 'around']}
        >>> exga.all_at(0.0, 0.0)
        {'ex_line': ['shape', 'on', 'around'], 'ex_poly': ['shape', 'around']}
        >>> exga.all_at(0.4, 0.3)
        {'ex_point': ['on', 'around'], 'ex_line': ['on', 'around'], 'ex_poly': ['around']}
        """
        all_at = {}
        for geomname, geom in self.geoms.items():
            at_geom = geom.all_at(*pt)
            if at_geom:
                all_at[geomname] = at_geom
        return all_at

    def show(self, geoms={'all': {}}, fig=None, ax=None, figsize=(4, 4), z=False,
             legend=True, **kwargs):
        """
        Show the shapes of a GeomArchitecture all on one plot.

        Parameters
        ----------
        geoms : dict, optional
            Individual shapes to plot and their corresponding kwargs.
            The default is {'all': {}}.
        fig : matplotlib.figure, optional
            Existing Figure. The default is None.
        ax : matplotlib.axis, optional
            Existing axis. The default is None.
        figsize : tuple, optional
            Size for figure (if instantiating). The default is (4, 4).
        z : bool/number, optional
            If plotting on a 3d axis, set z to a number which will be the z-level.
            The default is False.
        legend : bool, dict, optional
            Whether to show a legend/dict of kwargs to legend. The default is True.
        **kwargs : kwargs
            Overall kwargs to show.geom for all geoms.

        Returns
        -------
        fig : figure
            Matplotlib figure object
        ax : axis
            Corresponding matplotlib axis
        """
        if not ax:
            fig, ax = setup_plot(z=z, figsize=figsize)
        if 'all' in geoms:
            geoms = {g: {'shapes': 'all'} for g in self.geoms}

        for geomname, geom_kwargs in geoms.items():
            local_kwargs = {**kwargs, 'geomlabel': geomname, **geom_kwargs}
            fig, ax = self.geoms[geomname].show(ax=ax, fig=fig, z=z, **local_kwargs)
        handle_legend(ax, legend=legend)
        return fig, ax

    def show_from(self, hist, t, **kwargs):
        """
        Show the GeomArch at the given time in the provided history.

        Parameters
        ----------
        hist : History
            History of states for the GeomArchitecture.
        t : int
            Time in the history to show the state of the GeomArchitecture at.
        **kwargs : kwargs
            Keyword arguments to GeomArchitecture.show().

        Returns
        -------
        fig : figure
            Matplotlib figure object
        ax : axis
            Corresponding matplotlib axis
        """
        for flex_role in self.flexible_roles:
            for geomname, geom in self.get_flex_role_objs(flex_role).items():
                geom.assign_from(hist.get(flex_role+"s."+geomname), t)
        return self.show(**kwargs)

    def prop_static(self):
        """Since geoms are not connected, just run in sequence."""
        Block.update_arch_behaviors(self, "static")

    def build(self, construct_graph=False, **kwargs):
        """Build the action graph."""
        super().build(construct_graph=construct_graph, **kwargs)

    def copy(self, flex_to_copy=["geom"], **kwargs):
        return super().copy(flex_to_copy=flex_to_copy, **kwargs)

    def get_point_path_properties(self, x, y, traversable='traversable', cost='cost', goal_allowed='goal_allowed'):
        """
        Get path-related properties from the Coords object at the given point.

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
        total_cost = 0.0
        all_traversable = True
        all_goal_allowed = True

        geoms_at_point = self.all_at(x, y)
        # Process all geoms that contain this point
        for geom_name in geoms_at_point:
            geom_obj = self.geoms.get(geom_name)
            
            if geom_obj is None or not hasattr(geom_obj, 's'):
                continue
            
            # Extract properties from state
            c_prop = getattr(geom_obj.s, cost, 0.0)
            t_prop = getattr(geom_obj.s, traversable, np.True_)
            g_prop = getattr(geom_obj.s, goal_allowed, np.True_)

            # Update aggregate values
            if not t_prop:
                all_traversable = False
                total_cost = np.inf
            if not g_prop:
                all_goal_allowed = False
            if t_prop:
                total_cost += c_prop

        return {"cost": total_cost,
                "traversable": np.bool(all_traversable),
                "goal_allowed": np.bool(all_goal_allowed)}

    def get_path_bounds(self, start=None, goal=None, pad=20.0,
                        obj_getter=default_shape_getter):
        """
        Get path bounds for navigating the architecture.

        Gets a padded area around the various shapes in the GeomArch.

        If not locations provided, gets a padded area between the start and goal

        Parameters
        ----------
        start : tuple, optional
            x,y start position. The default is None.
        goal : tuple, optional
            x, y end position. The default is None.
        pad : float, optional
            Padding around the scene. The default is 20.0.
        obj_getter : function, optional
            Shape getter for the scene shapes. The default is default_shape_getter.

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
        minx = miny = float('inf')
        maxx = maxy = float('-inf')
        for geom_obj in self.geoms.values():
            shape = obj_getter(geom_obj)
            if shape is None:
                continue
            bx0, by0, bx1, by1 = shape.bounds
            minx, miny = min(minx, bx0), min(miny, by0)
            maxx, maxy = max(maxx, bx1), max(maxy, by1)
        if minx != float('inf'):
            # Pad so start/goal outside the obstacle cluster are reachable
            return (minx - pad, miny - pad, maxx + pad, maxy + pad)
        if start is not None and goal is not None:
            xs = [start[0], goal[0]]
            ys = [start[1], goal[1]]
            return (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)

    def check_shape_collision(self, shape, traversable='traversable', obj_getter=default_shape_getter):
        """
        Check a given shapely shape (not geom) against colliding with a geom.

        Parameters
        ----------
        shape : shape
            Shapely shape.
        traversable : str, optional
            Property to check for traversability. The default is 'traversable'.
        obj_getter : method, optional
            What shape to check from the geom. The default is default_shape_getter.

        Returns
        -------
        collision_info : dict
            Dictionary with form {is_traversable: bool, blocked_geoms: []}
        """
        collision_info = {'is_traversable': True, 'blocked_geoms': []}
        for geom_name in self.geoms:
            geom_obj = self.geoms[geom_name]
            
            # Skip if not a proper geometry object
            if not hasattr(geom_obj, 's'):
                continue
            
            # Get traversability from state
            is_traversable = getattr(geom_obj.s, traversable, True)
            if not is_traversable:
                obstacle_shape = obj_getter(geom_obj)
                if obstacle_shape is None:
                    #continue
                    print(f"Warning: could not build shape for obstacle '{geom_name}'; "
                      f"treating as collision (fail-closed).")
                    collision_info['blocked_geoms'].append(geom_name)
                    collision_info['is_traversable'] = False
                    return collision_info
                if shape.intersects(obstacle_shape):
                    collision_info['blocked_geoms'].append(geom_name)
                    collision_info['is_traversable'] = False
                    return collision_info
        return collision_info

    def check_segment_collision(self, x1, y1, x2, y2,
                                traversable='traversable',
                                obj_getter=default_shape_getter):
        """
        Check that a segment does/does not colide with shapes.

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
        traversable : str, optional
            Property defining traversablility. The default is 'traversable'.
        obj_getter : method, optional
            Method defining what shape to get. The default is default_shape_getter.

        Returns
        -------
        is_traversable : bool
            Whether or not the segment is traversable.
        collision_points : list
            List of points the segment collides with.
        """
        collision_points = []
        segment = ShapelyLineString([(x1, y1), (x2, y2)])
        for geom_name, geom_obj in self.geoms.items():
            if not hasattr(geom_obj, 's'):
                continue

            is_traversable = getattr(geom_obj.s, traversable, True)
            if is_traversable:
                continue

            shape = obj_getter(geom_obj)
            if shape is None:
                continue

            if segment.intersects(shape):
                intersection = segment.intersection(shape)
                collision_pt = extract_intersection_point(intersection)
                if collision_pt:
                    collision_points.append(collision_pt)
                return False, collision_points
        return True, collision_points

    def check_shape_properties(self, query_shape, traversable='traversable', cost='cost',
                               obj_getter=default_shape_getter):
        """
        Get cost/traversability properties of geometries intersecting with the shape.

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
            List of cells visited (empty since GeomArchs don't have cells).
        """
        sample_cost = 0.0
        cells_visited = []
        collision_info = {'blocked_geoms': []}
        for geom_name, geom_obj in self.geoms.items():
            if not hasattr(geom_obj, 's'):
                continue
            is_traversable = getattr(geom_obj.s, traversable, True)
            if is_traversable:
                # Could still have a cost associated
                obs_shape = obj_getter(geom_obj)
                if obs_shape is not None and query_shape.intersects(obs_shape):
                    obs_cost = getattr(geom_obj.s, cost, 0.0)
                    if obs_cost > 0:
                        sample_cost += obs_cost
                continue

            # Non-traversable obstacle
            obs_shape = obj_getter(geom_obj)
            if obs_shape is not None and query_shape.intersects(obs_shape):
                collision_info["blocked_geoms"].append(geom_name)
                return False, float('inf'), collision_info, cells_visited 
        return True, sample_cost, collision_info, cells_visited

class ExGeomArch(GeomArchitecture):
    """Example Geometric Architecture for testing etc."""

    def init_architecture(self, **kwargs):
        """Initialize example geoms."""
        self.add_geom("ex_point", ExPoint)
        self.add_geom("ex_line", ExLine)
        self.add_geom("ex_poly", ExPoly)
        self.add_geom("ex_geom", p={'geojson': '{"type": "Point","coordinates": [1, 2]}'})

    def dynamic_behavior(self):
        """Example dynamic behavior demonstrating dynamic buffers."""
        if self.t.time >= 0.0:
            self.geoms["ex_point"].s.buffer_around = self.t.time

    def static_behavior(self):
        self.geoms["ex_line"].s.buffer_around = self.geoms["ex_point"].s.buffer_around


if __name__ == "__main__":
    ega = ExGeomArch()
    ega2 = ega.copy()
    ega2.geoms['ex_point'].s.buffer_around = 3.0
    import doctest
    doctest.testmod(verbose=True)
    
