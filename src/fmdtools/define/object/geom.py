#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Defines geometry classes using the shapely library.

For now, this includes static Geoms, with properties tied to parameters and states
representing allocations.

In the future we hope to include Dynamic Geoms, with properties tied to states

Has classes:

- :class:`BaseGeom`: Base class for defining Geom subclasses
- :class:`Geom`: Base geometry class
- :class: `GeomParameter`: Parameter for `Geom` and subclasses.
- :class:`GeomPoint`: Class defining points..
- :class:`GeomLine`: Class defining lines.
- :class:`GeomPoly`: Class defining polygons.
- :class:`GeomJSON`: Class defining geometries from JSON.
- :class:`GeomJSONParameter`: Input parameter for GeomJSON.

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

from typing import ClassVar

from recordclass import astuple
import numpy as np
from shapely import LineString, Point, Polygon, from_geojson, centroid
from shapely.ops import nearest_points
from shapely.plotting import plot_polygon

from fmdtools.define.base import filter_kwargs, load_json
from fmdtools.define.object.base import BaseObject
from fmdtools.define.container.parameter import Parameter
from fmdtools.define.container.state import State
from fmdtools.analyze.common import setup_plot, handle_legend, add_title_xylabs


class BaseGeom(BaseObject):
    """
    Base class for defining geometries.

    Geometry objects are essentially interfaces for various shapely classes used to
    convey the spacial properties of a model.
    """

    __slots__ = ('shapes',)
    immutable_roles = BaseObject.immutable_roles + ['buffer']

    def create_shape(self, shape='shape', base_shape=None):
        """
        Create the shapely object defining the class and buffers.

        Parameters
        ----------
        shape : str, optional
            Name of the shape. The default is 'shape', which produces the base shape,
            other names return the buffer shapes for that shape.

        Returns
        -------
        shapely.geometry
            Shapely object for the shape.
        """
        if base_shape is None:
            base_shape = self.shapely_class(*self.get_shapely_args())
        if shape == 'shape':
            return base_shape
        else:
            argname = 'buffer_'+shape
            if hasattr(self.p, argname):
                arg = self.p[argname]
            elif hasattr(self.s, argname):
                arg = self.s[argname]
            else:
                raise Exception(argname+" not in "+"Geom's "+str(self.s.__class__)
                                + " or "+str(self.p.__class__))
            if isinstance(arg, tuple):
                if isinstance(arg[1], tuple):
                    return base_shape.buffer(arg[0], **dict(arg[1]))
                else:
                    return base_shape.buffer(*arg)
            else:
                return base_shape.buffer(arg)

    def at(self, pt, shape='shape'):
        """
        Determine whether the point x, y is within the buffer 'shape'.

        Parameters
        ----------
        *pt : tuple
            Locations of x, y, z coordinates.
        shape : str
            Name of buffer property

        Returns
        -------
        at : bool
            Whether x,y is within the buffer.
        """
        shap = self.get_shape(shape)
        return shap.covers(Point(*pt))

    def all_at(self, *pt):
        """
        Find all geom attributes (shape, buffers, etc.) containing the point.

        Parameters
        ----------
        *pt : x,y,z
            Locations of x, y, z coordinates.

        Returns
        -------
        all_at : list
            Buffer/shape containing the pt.

        Examples
        --------
        >>> exp = ExPoint()
        >>> exp.all_at(1.0, 1.0)
        ['shape', 'on', 'around']
        >>> exp.all_at(1.0, 0.1)
        ['on', 'around']
        >>> exp.all_at(0.0, 0.0)
        []
        """
        all_at = []
        for bname in self.shapes:
            if self.at(pt, bname):
                all_at.append(bname)
        return all_at

    def reset(self):
        """Reset the Geom to initial state."""
        self.s = self.container_s(**self._args_s)

    def return_mutables(self):
        if hasattr(self, 's'):
            return astuple(self.s)
        else:
            return ()

    def vect_to_shape(self, pt, shape='shape'):
        """
        Get the vector (x, y) to a given shape.

        Parameters
        ----------
        pt : tuple/list
            Point to get vector from
        shape : str
            Name of shape/buffer. Default is 'shape'.

        Examples
        --------
        >>> e = ExPoint()
        >>> e.vect_to_shape((0,0))
        array([[1.],
               [1.]])
        >>> e.vect_to_shape((2,0))
        array([[-1.],
               [ 1.]])
        >>> e.vect_to_shape((1,1))
        array([[0.],
               [0.]])
        """
        shap = self.get_shape(shape)
        geom_pt = Point(pt)
        geom_c, close_pt = nearest_points(geom_pt, shap)
        vect_to_shape = np.array(close_pt.xy) - np.array(geom_pt.xy)
        return vect_to_shape

    def vect_at_shape(self, pt, shape='shape', dist_forward=0.1):
        """
        Get the vector (x, y) at a given shape (e.g., direction of a line at pt).

        Parameters
        ----------
        pt : tuple/lost
            Point closest to shape
        shape : str
            Name of shape/buffer. Default is 'shape'.
        dist_forward : float
            Distance forward along line segment to project. Give a negative number to
            reverse directions.

        Examples
        --------
        >>> e=ExLine(p={'coordinates':(((0,0),(1,1), (1,0)),)})
        >>> e.vect_at_shape((0,0))
        array([[0.07071068],
               [0.07071068]])
        >>> e.vect_at_shape((1.5,0.5))
        array([[ 0. ],
               [-0.1]])
        """
        shap = self.get_shape(shape)
        geom_pt = Point(pt)
        geom_c, close_pt = nearest_points(geom_pt, shap)
        line_dist = shap.line_locate_point(geom_pt)
        next_pt = shap.line_interpolate_point(line_dist + dist_forward)
        vect_at_shape = np.array(next_pt.xy) - np.array(close_pt.xy)
        return vect_at_shape

    def show(self, shapes={'all': {}}, fig=None, ax=None, figsize=(4, 4), z=False,
             geomlabel='', legend=True, **kwargs):
        """
        Show a Geom (shape and buffers) as lines on a plot.

        Parameters
        ----------
        shapes : dict, optional
            Aspects of the Geom to plot and their corresponding plot kwargs.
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
        geomlabel : str, optional
            Overall label for the geom (if desired). The default is ''.
        legend : bool, dict, optional
            Whether to show a legend/dict of kwargs to legend. The default is True.
        **kwargs : kwargs
            overall kwargs for plt.plot (and/or add_title_xylabs)
            for all shapes.

        Returns
        -------
        fig : figure
            Matplotlib figure object
        ax : axis
            Corresponding matplotlib axis
        """
        if not ax:
            fig, ax = setup_plot(z=z, figsize=figsize)
        if 'all' in shapes:
            shapes = {s: {} for s in self.shapes}
        t_kw = filter_kwargs(add_title_xylabs, **kwargs)
        plot_kwargs = {k: v for k, v in kwargs.items() if k not in t_kw}
        if type(z) in (int, float):
            plot_kwargs = {'zs': z, 'zdir': 'z', **plot_kwargs}

        for shapename, shape_kwargs in shapes.items():
            if geomlabel:
                shape_label = geomlabel + "." + shapename
            else:
                shape_label = shapename
            local_kwargs = {**plot_kwargs, 'label': shape_label, **shape_kwargs}
            shape = self.get_shape(shapename)
            add_shapes_to_plot(ax, shape, **local_kwargs)
        ax.axis('equal')
        handle_legend(ax, legend=legend)
        add_title_xylabs(ax, **t_kw)
        return fig, ax

    def assign_from(self, hist, t, *states):
        """Update Geom state from a given history and time."""
        self.s.assign(hist.s.get_slice(t), *states)


def add_shapes_to_plot(ax, shape, **local_kwargs):
    """Plot arbitrary shapely classes (including GeometryCollection)."""
    if hasattr(shape, 'geoms'):
        for geom in shape.geoms:
            add_shape_to_plot(ax, geom, **local_kwargs)
    else:
        add_shape_to_plot(ax, shape, **local_kwargs)


def add_shape_to_plot(ax, shape, fill=False, overlay_label={}, **local_kwargs):
    """Add an individual shape plot to the axis ax."""
    if 'label' in local_kwargs and (overlay_label=='label' 
                                    or (isinstance(overlay_label, dict)
                                        and overlay_label.get('label', '')=='label')):
        overlay_label = {'label': local_kwargs.pop('label')}
    if isinstance(shape, Point):
        ax.scatter(shape.x, shape.y, **local_kwargs)
    elif isinstance(shape, LineString):
        linecoords = np.array([*shape.coords])
        ax.plot(linecoords[:, 0], linecoords[:, 1], **local_kwargs)
    elif isinstance(shape, Polygon):
        if fill:
            plot_polygon(shape, ax=ax, add_points=False, **local_kwargs)
        else:
            ax.plot(*shape.exterior.xy, **local_kwargs)
    else:
        raise TypeError("Invalid shape type: "+str(shape.__class__))
    if overlay_label:
        loc = centroid(shape)
        kw = dict(horizontalalignment='center', verticalalignment='center')
        if isinstance(overlay_label, str):
            ax.text(loc.x, loc.y, overlay_label, **kw)
        else:
            ax.text(loc.x, loc.y, overlay_label['label'], **{**kw, **overlay_label})
        


class GeomJSONParameter(Parameter):
    """
    Parameter defining GeomJSON objects that use external information.

    Holds the json as a string so it can be instantiated from shapely.form_json.
    """

    geojson: str = ""

    def create_shape(self):
        """Create base shape from provided json (extensible)."""
        return from_geojson(self.geojson)

    def save(self, filename, **kwargs):
        """Save file as geojson."""
        if filename.endswith(".geojson"):
            with open(filename, 'w') as f:
                f.write(self.geojson)
        else:
            super().save(filename, **kwargs)

    @classmethod
    def load(cls, filename, delete=False, **kwargs):
        """Load from geojson."""
        if filename.endswith(".geojson"):
            return cls(geojson=load_json(filename, delete=delete, load_dict=False),
                       **kwargs)
        else:
            return super().load(filename, delete=delete, **kwargs)


class GeomJSON(BaseGeom):
    """
    Geom object that is created from external geojson.

    Examples
    --------
    >>> import os
    >>> gj = GeomJSON(p={'geojson': '{"type": "Point","coordinates": [1, 2]}'})
    >>> gj.at([1,2])
    True
    >>> gj.at([1,3])
    False
    >>> gj.p.save("ex.geojson")
    >>> gj = GeomJSON(p="ex.geojson")
    >>> gj.at([1,2])
    True
    >>> gj.at([1,3])
    False
    >>> os.remove("ex.geojson")
    """

    container_p = GeomJSONParameter

    def __init__(self, *args, s={}, p={}, track='default', **kwargs):
        super().__init__(s=s, p=p, track=[], **kwargs)
        base_shape =  self.p.create_shape()
        shapes = {shape: self.create_shape(shape, base_shape=base_shape)
                  for shape in self.p.get_pref_attrs('buffer')}
        self.shapes = {'shape': base_shape, **shapes}
        self.init_track(track=track)

    def get_shape(self, shape="shape"):
        """Get the shapely shape defining the class (and defined buffers)."""
        return self.shapes[shape]


class GeomParameter(Parameter):
    """
    Parameter defining dynamically simulable Geoms.

    Give GeomParameter coordinates to define default coordinates for shapely' default
    classes.
    Otherwise, GeomParameter can hold geojson.

    Extend with 'buffer_att' to create buffer shapes. The field buffer_att may be
    a float defining the buffer distance or a tuple of the form (distance, ((kw, arg),))
    where kw is the name of a keyword argument to shapely.buffer

    Examples
    --------
    A point with ends at (0.0, 0.0) and (1.0, 1.0) and radius of 1.0 defining
    whether something is on the line would be defined by the parameter:

    >>> class ExLineParam(GeomParameter):
    ...     coordinates: tuple = ((0.0, 0.0), (1.0, 1.0))
    ...     buffer_on: float = 1.0
    >>> ExLineParam()
    ExLineParam(coordinates=((0.0, 0.0), (1.0, 1.0)), buffer_on=1.0)
    """

    coordinates: ClassVar[tuple] = ()


class Geom(BaseGeom):
    """
    Base Geom object for geometries that are capable of moving/changing.

    Roles
    -----
    s : State
        State defining mutable properties (e.g., allocations, shapely class inputs)
    p : Param
        Parameter defining immutable properties (e.g., shapely inputs, buffer)
    """

    default_track = ['s']
    all_possible = ['s']
    container_s = State
    container_p = GeomParameter

    def __init__(self, *args, s={}, p={}, track='default', **kwargs):
        super().__init__(s=s, p=p, track=[], **kwargs)
        self.shapes = ['shape',
                       *self.p.get_pref_attrs('buffer'),
                       *self.s.get_pref_attrs('buffer')]
        self.init_track(track=track)

    def get_shapely_args(self):
        """
        Get arguments for the given Shapely class.

        Return positional constructor arguments. Override when the geometry uses
        named fields instead of a single``coordinates`` argument tuple.
        State values take precedence over parameter values.
        """
        return {**self.p.asdict(), **self.s.asdict()}['coordinates']

    def get_shape(self, shape='shape', **kwargs):
        """
        Get the shapely object defining the class (and defined buffers).

        Parameters
        ----------
        shape : str, optional
            Name of the shape. The default is 'shape', which produces the base shape,
            other names return the buffer shapes for that shape.

        Returns
        -------
        shapely.geometry
            Shapely object for the shape.
        """
        return self.create_shape(shape, **kwargs)


class GeomPoint(Geom):
    """
    Point geometry representing x-y coordinate and buffers.

    Defined by parameter (x, y and buffer(s)) as well as states (properties of
    of point).

    Examples
    --------
    >>> class ExPoint(GeomPoint):
    ...    container_p = ExPointParam
    ...    container_s = ExGeomState
    >>> exp = ExPoint()
    >>> exp.at((1.0, 1.0), "on")
    True
    >>> exp.at((0.0, 0.0), "on")
    False
    >>> exp.at((1.0, 0.1), "on")
    True

    Additionally, note the underlying shapely attributes returned by get_shape:

    >>> type(exp.get_shape())
    <class 'shapely.geometry.point.Point'>

    as well as the buffer (on):

    >>> type(exp.get_shape('on'))
    <class 'shapely.geometry.polygon.Polygon'>

    Finally, note how geom characteristics defined as states can change:

    >>> exp.at((3.0, 1.0), 'around') # outside the default area of `around` buffer
    False
    >>> exp.s.buffer_around = 2.0 # set to a larger radius to capture the point
    >>> exp.at((3.0, 1.0), 'around')
    True

    >>> exp = ExPoint()
    >>> exp.get_shapely_args()
    (1.0, 1.0)
    """

    shapely_class = Point


class ExGeomState(State):
    """
    Example Geom state for testing.

    Has 'occupied' property defining whether something is at the geom or not.
    """

    occupied: bool = False
    buffer_around: float = 1.0


class ExPointParam(GeomParameter):
    """
    Example point parameter for testing.

    Has a default center at (1.0, 1.0) and radius defining "on" of 1.0.
    """

    coordinates: tuple = (1.0, 1.0)
    buffer_on: float = 1.0


class ExPoint(GeomPoint):
    """Example point for testing."""

    container_p = ExPointParam
    container_s = ExGeomState


class ExLineParam(GeomParameter):
    """Example parameter defining a line with a given buffer 'on'."""

    coordinates: tuple = ((0.0, 0.0), (1.0, 1.0))
    buffer_on: float = 1.0


class GeomLine(Geom):
    """Line geometry representing a coordinate sequence and possible buffers.

    GeomLine is a wrapper for the LineString class where the Coordinates parameter passed
    to that class is defined in the underlying Parameter or State, with States taking
    precedence.

    Examples
    --------
    >>> class ExLine(GeomLine):
    ...    container_p = ExLineParam
    ...    container_s = ExGeomState
    >>> exl = ExLine()
    >>> exl
    exline ExLine
    - s=ExGeomState(occupied=False, buffer_around=1.0)
    >>> exl.at((1.0, 1.0), "on")
    True
    >>> exl.at((0.0, 0.0), "on")
    True
    >>> exl.at((2.0, 2.0), "on")
    False

    Additionally, note the underlying shapely objects returned by get_shape():

    >>> type(exl.get_shape())
    <class 'shapely.geometry.linestring.LineString'>

    As well as the buffer (on):

    >>> type(exl.get_shape('on'))
    <class 'shapely.geometry.polygon.Polygon'>

    >>> exl = ExLine()
    >>> exl.get_shapely_args()
    (((0.0, 0.0), (1.0, 1.0)),)
    """

    shapely_class = LineString

    def get_shapely_args(self):
        """Format coordinates to avoid LineString input errors."""
        coordinates = super().get_shapely_args()
        if len(coordinates) == 1:
            return coordinates
        return (coordinates,)


class ExLine(GeomLine):
    """Example GeomLine to use in testing."""

    container_p = ExLineParam
    container_s = ExGeomState


class PolyParam(Parameter):
    """
    Parameter defining polygons. May be extended with buffers.

    Fields
    ------
    shell : tuple
        tuple of points ((x1, y1), ...) defining outer shell.
    holes : tuple
        tuple of points defining holes.

    Examples
    --------
    The following PolyParam defines a hollow right triangle:

    >>> class ExPolyParam(PolyParam):
    ...    shell: tuple = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0))
    ...    holes: tuple = (((0.3, 0.2), (0.6, 0.2), (0.6, 0.5)), )
    >>> ExPolyParam()
    ExPolyParam(shell=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)), holes=(((0.3, 0.2), (0.6, 0.2), (0.6, 0.5)),))
    """

    shell: ClassVar[tuple] = ()
    holes: ClassVar[tuple] = ()


class ExPolyParam(PolyParam):
    shell: tuple = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0))
    holes: tuple = (((0.3, 0.2), (0.6, 0.2), (0.6, 0.5)), )

class ExPolyParamCoords(PolyParam):
    """Example polygon parameter defining a basic triangle for use in testing."""

    coordinates: tuple = (((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)), (((0.3, 0.2), (0.6, 0.2), (0.6, 0.5)), ))


class GeomPoly(Geom):
    """
    Polygon geometry defining shape and possible buffers.

    Define ``shell`` and optional ``holes`` in parameters or states or an overall
    coordinates parameter defining the inputs to the Polygon shapely class..
    State fields take precedence over parameters. Other states may describe status
    (e.g., occupied).

    Examples
    --------
    >>> class ExPoly(GeomPoly):
    ...    container_p = ExPolyParam
    ...    container_s = ExGeomState
    >>> egp = ExPoly()
    >>> egp
    expoly ExPoly
    - s=ExGeomState(occupied=False, buffer_around=1.0)
    >>> egp.at((0.1, 0.05))
    True
    >>> egp.at((0.4, 0.3))
    False

    Additionally, note the underlying shapely objects returned by get_shape():

    >>> type(egp.get_shape())
    <class 'shapely.geometry.polygon.Polygon'>

    >>> ExPoly().get_shapely_args()
    (((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)), (((0.3, 0.2), (0.6, 0.2), (0.6, 0.5)),))

    which should be equivalent to the case where Coordinates arguments were defined
    instead:

    >>> class ExPolyCoords(GeomPoly):
    ...    container_p = ExPolyParamCoords
    ...    container_s = ExGeomState
    >>> ExPolyCoords().get_shapely_args()
    (((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)), (((0.3, 0.2), (0.6, 0.2), (0.6, 0.5)),))
    """

    shapely_class = Polygon

    def get_shapely_args(self):
        """Read shell and optional holes, with states overriding parameters."""
        values = {**self.p.asdict(), **self.s.asdict()}
        if "coordinates" in values and ("shell" in values or "holes" in values):
            raise Exception("Invalid specification of "+self.__class__.__name__+": "+
                            "Coordinates and shells/holes defined for class.")
        elif "coordinates" in values:
            return values['coordinates']
        else:
            return (values.get('shell', ()), values.get('holes', ()))


class ExPoly(GeomPoly):
    """Example Polygon for use in testing."""

    container_p = ExPolyParam
    container_s = ExGeomState

class ExPolyCoords(GeomPoly):
    """Another example polygon for testing of coordinates parameter/argument."""

    container_p = ExPolyParamCoords
    container_s = ExGeomState


def default_shape_getter(geom, shapename='shape', **kwargs):
    """Default shape getter for path planning."""
    try:
        return geom.get_shape(shapename, **kwargs)
    except:
        return geom.get_shape(shapename)


def extract_intersection_point(intersection):
    """
    Extract a representative point from a shapely geometry intersection.

    Handles Point, LineString, Polygon, and MultiPart geometries.

    Examples
    --------
    >>> from shapely.geometry import Point, LineString
    >>> pp = PathPlannerBase()
    >>> extract_intersection_point(Point(3, 4))
    (3.0, 4.0)
    >>> extract_intersection_point(LineString([(0, 0), (2, 2)]))
    (0.0, 0.0)
    """
    # Try coords attribute (Point or LineString)
    try:
        if hasattr(intersection, 'coords'):
            coords = list(intersection.coords)
            if coords:
                return coords[0]
    except (NotImplementedError, AttributeError):
        pass
    
    # Try exterior (Polygon)
    try:
        if hasattr(intersection, 'exterior'):
            coords = list(intersection.exterior.coords)
            if coords:
                return coords[0]
    except (NotImplementedError, AttributeError):
        pass
    
    # Try geoms (MultiPoint, MultiLineString, MultiPolygon)
    try:
        if hasattr(intersection, 'geoms'):
            geoms = list(intersection.geoms)
            if geoms:
                # Recursively extract from first sub-geometry
                return extract_intersection_point(geoms[0])
    except (NotImplementedError, AttributeError):
        pass
    
    # Fallback: use centroid
    try:
        if hasattr(intersection, 'centroid'):
            centroid = intersection.centroid
            return (centroid.x, centroid.y)
    except Exception:
        pass
    
    return (0.0, 0.0)



if __name__ == "__main__":
    gj = GeomJSON(p={'geojson': '{"type": "Point","coordinates": [1, 2]}'})

    e=ExLine(p={'xys':((0,0),(1,1), (1,0))})
    e.copy()
    import doctest
    doctest.testmod(verbose=True)
    exp = ExPoint()
    exp.show(title="hi")

    import json
    js = json.dumps({"type": "LineString", "coordinates": [[30.0, 10.0], [10.0, 30.0], [40.0, 40.0]]})


