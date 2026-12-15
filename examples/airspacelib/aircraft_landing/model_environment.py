# -*- coding: utf-8 -*-
"""
Model of the airport environment.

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

import json, re

import numpy as np
from pyproj import Transformer
from shapely import from_geojson, distance, intersects, Point
from shapely.ops import transform

from fmdtools.define.object.geom import GeomJSON, GeomJSONParameter, GeomParameter, GeomPoint
from fmdtools.define.architecture.geom import GeomArchitecture
from fmdtools.define.base import load_json
from fmdtools.define.special.environment import Environment
from fmdtools.define.block.function import Function
from fmdtools.define.container.mode import Mode
from fmdtools.define.container.parameter import Parameter



bay_area_transformer = Transformer.from_crs("EPSG:4326", "EPSG:26943", always_xy=True)


class LocalJSONParameter(GeomJSONParameter):

    def create_shape(self):
        return transform(bay_area_transformer.transform, from_geojson(self.geojson))

class LocalGeomJSON(GeomJSON):

    container_p = LocalJSONParameter


class RunwayParameter(LocalJSONParameter):
    buffer_edge: tuple = (100.0*0.3048, (('cap_style', 'flat'), ))


class RunwayGeom(GeomJSON):
    container_p = RunwayParameter


class TaxiwayParameter(LocalJSONParameter):
    buffer_edge: tuple = (37.5*0.3048, (('cap_style', 'flat'), ))


class TaxiwayGeom(GeomJSON):
    container_p = TaxiwayParameter


def get_name(jsondict):
    if 'name' in jsondict['properties']:
        name = jsondict['properties']['name']
    elif 'ref' in jsondict['properties']:
        name = jsondict['properties']['ref']
    else:
        name = jsondict['id']
    name = re.sub(r'[-\.\s]+', '_', name)
    return name.lower()



class ObstacleParameter(GeomParameter):
    exists: float = False
    coordinates: tuple = (1862526.11, 603955.85)
    buffer_envelope: float = 2.0
    buffer_close: float = 15.0

# 100 ft down runway: 1862428.05, 604206.90
# 100 m down runway: 1862453.34, 604142.14

class Obstacle(GeomPoint):
    container_p = ObstacleParameter


class MoffettFieldParameter(Parameter):
    obstacle: ObstacleParameter = ObstacleParameter()
    json: str = 'moffett_overpass_aeroway_data.geojson'

class MoffettField(GeomArchitecture):
    container_p = MoffettFieldParameter

    def init_architecture(self, **kwargs):
        all_feats = load_json(self.p.json)
        for feat in all_feats['features']:
            p={'geojson': json.dumps(feat)}
            if feat['properties']['aeroway'] == 'runway':
                self.add_geom("runway_"+get_name(feat), RunwayGeom, p=p)
            elif feat['properties']['aeroway'] == 'taxiway':
                self.add_geom("taxiway_"+get_name(feat), TaxiwayGeom, p=p)
            elif feat['properties']['aeroway'] == 'taxilane':
                self.add_geom("taxilane_"+get_name(feat), LocalGeomJSON, p=p)
            elif feat['properties']['aeroway'] == 'apron':
                self.add_geom("apron_"+get_name(feat), LocalGeomJSON, p=p)
            elif feat['properties']['aeroway'] == 'helipad':
                self.add_geom("helipad_"+get_name(feat), LocalGeomJSON, p=p)
            elif 'building' in feat['properties']:
                self.add_geom("building_"+get_name(feat), LocalGeomJSON, p=p)
            elif feat['properties']['aeroway'] == 'holding_position':
                self.add_geom("hp_"+get_name(feat), LocalGeomJSON, p=p)
            elif 'name' in feat['properties']:
                self.add_geom(get_name(feat), LocalGeomJSON, p=p)
        if self.p.obstacle.exists:
            self.add_geom("obstacle", gclass=Obstacle, p=self.p.obstacle)

    def show_infrastructure(self, overlay_labels=True, title = "Moffett Field", **kwargs):
        taxiways = {name: {'shapes': {'shape': {'label': 'taxiway', 'color': 'red'}, 'edge': {'fill': True, 'color': 'gray', 'label': ''}}}
                    for name in self.geoms if name.startswith('taxiway_')}
        runways = {name: {'shapes': {'shape': {'label': 'runway', 'color': 'blue', 'overlay_label': name}, 'edge': {'fill': True, 'color': 'gray', 'label': ''}}}
                   for name in self.geoms if name.startswith('runway_')}
        aprons = {name: {'shapes': {'shape': {'label': 'apron', 'color': 'pink', 'fill': True}}}
                   for name in self.geoms if name.startswith('apron_')}
        helipads = {name: {'shapes': {'shape': {'label': 'helipad', 'color': 'purple', 'fill': True, 'overlay_label': 'helipad'}}}
                   for name in self.geoms if name.startswith('helipad_')}
        buildings = {name: {'shapes': {'shape': {'label': 'building', 'color': 'darkorange', 'fill': True, 'overlay_label': name}}}
                   for name in self.geoms if name.startswith('building_')}
        hps = {name: {'shapes': {'shape': {'label': 'holding_position', 'color': 'black'}}}
                   for name in self.geoms if name.startswith('hp_')}
        taxilanes = {name: {'shapes': {'shape': {'label': 'taxilane', 'color': 'red', 'linestyle': '--'}}}
                   for name in self.geoms if name.startswith('taxilane_')}
        geoms={**taxiways, **runways, **aprons, **helipads, **buildings, **hps, **taxilanes}
        if self.p.obstacle.exists:
            obstacles = {'obstacle': {'shapes': {'shape': {'label': 'obstacle', 'color': 'orange', 'marker': "*"}}}}
            geoms = {**geoms, **obstacles}
        if not overlay_labels:
            for geom in geoms:
                geoms[geom]['shapes']['shape'].pop("overlay_label", "")
        return self.show(geoms=geoms, xlabel="meters", ylabel="meters", title=title, **kwargs)

    def show_as_one_color(self, title = "Moffett Field", geoms='all', **kwargs):
        if geoms == 'all':
            geoms = self.geoms
        geoms = {name: {'shapes': {'shape': {'label': 'airport', "color": "gray"}}} for name in geoms}
        return self.show(geoms=geoms, xlabel="meters", ylabel="meters", title=title, **kwargs)

    def show_obstacle(self, **kwargs):
        non_obstacles = [n for n in self.geoms if n != 'obstacle']
        fig, ax = self.show_as_one_color(geoms=non_obstacles,  **kwargs)
        if self.p.obstacle.exists:
            obstacles = {'obstacle': {'shapes': {'shape': {'label': 'obstacle', 'color': 'orange', 'marker': "*"}}}}
            fig, ax = self.show(geoms=obstacles, fig=fig, ax=ax)
        return fig, ax

    def obstacle_on_way(self, obstacle='obstacle', shape='envelope', way='runway_14l/32r'):
        """
        Determine intersection and distance between obstacle and way (e.g., runway).

        Parameters
        ----------
        obstacle : str, optional
            Name of obstacle. The default is 'obstacle'.
        shape : str, optional
            Obstacle shape to use (e.g., 'shape', 'close'). The default is 'envelope'.
        way : str, optional
            Way to check for obstacles. The default is 'runway_14l/32r'.

        Returns
        -------
        on_way : np.bool
            Whether or not the obstacle is on the way.
        distance : np.float64
            Distance between obstacle and way.
        """
        way_area = self.geoms[way].get_shape('edge')
        if self.p.obstacle.exists:
            obstacle_area = self.geoms[obstacle].get_shape(shape)
            return intersects(way_area, obstacle_area), distance(way_area, obstacle_area)
        else:
            return np.False_, np.nan

    def obstacle_on_pt(self, pt, obstacle='obstacle', shape='envelope'):
        if self.p.obstacle.exists:
            obstacle_area = self.geoms[obstacle].get_shape(shape)
            pts = Point(*pt)
            return intersects(pts, obstacle_area), distance(pts, obstacle_area)
        else:
            return False, np.nan


# from feature collection


class AirportEnvironment(Environment):
    arch_ga = MoffettField



class RunwayMode(Mode):
    fault_object = ()

class ModifyEnvironment(Function):
    flow_environment = Environment
    container_m = RunwayMode

    #def dynamic_behavior(self):
    #    if self.m.has_fault("object"):
            



if __name__ == "__main__":
    js = load_json('moffett_overpass_aeroway_data.geojson', load_dict=False)
    r = GeomJSON(p='moffett_overpass_aeroway_data.geojson')
    # fig, ax = r.show(shapes={'shape': {'color': 'red', 'label': 'airport'}})


    all_feats = json.loads(r.p.geojson)
    all_feats['features'][11]

    wg = RunwayGeom(p={"geojson": json.dumps(all_feats['features'][11]),
                       "obstacle": {'exists': True}})
    wg.show()

    mf = MoffettField(p={'obstacle': {'exists': True}})
    
    # mf.show(figsize=(10,10))
    
    # mf.show(figsize=(10,10), z=True)
    mf.show_infrastructure(figsize=(10,10))
    mf.show_as_one_color(legend=dict(bbox_to_anchor = (0.5,1)))
    mf.show_obstacle()

    ae = AirportEnvironment(ga={'p': {'obstacle': {'exists': True}}})
    mf.obstacle_on_pt([1,3])
    mf.obstacle_on_pt(mf.p.obstacle.coordinates)