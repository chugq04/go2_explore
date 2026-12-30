"""Scripted, collidable MuJoCo traffic, isolated from the navigation process.

The actor is a rigid upright pedestrian proxy. It moves on simulation time,
after a simulator-only tripwire, including when the robot stops. Only simulated
rays and physical contact reach the robot. Distance is a post-run metric.
"""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from run_office import ROOT
from .sim_layout import xml


def position(case, t):
    if case not in ('cross', 'block'):
        raise ValueError(case)
    # Travel from the wall side of the aisle to the opposite side or stop
    # part way across. No robot pose, control or planner state in the script.
    end = -2.65 if case == 'cross' else -3.12
    return (-2.04, min(end, -4.11 + .64 * max(t, 0.)), 0.)


def traffic_xml(layout, case):
    if layout == 'office':
        scene = ET.parse(ROOT/'scene.xml').getroot()
        scene.find('include').set('file', str(ROOT/'robot/go2.xml'))
        scene.find('compiler').set('meshdir', str(ROOT/'robot/assets'))
        scene.remove(scene.findall('include')[1])
        office = ET.parse(ROOT/'office.xml').getroot()
        for asset in office.findall('.//*[@file]'):
            asset.set('file', str(ROOT/asset.get('file')))
        scene.extend(office)
    else:
        scene = ET.fromstring(xml(layout))
    body = ET.SubElement(scene.find('worldbody'), 'body', name='traffic',
                         mocap='true', pos=' '.join(map(str, position(case, 0))))
    for name,x,lo,hi,r,color in (
            ('left',-.10,.08,.85,.075,'.21 .27 .32'),
            ('right',.10,.08,.85,.075,'.21 .27 .32'),
            ('torso',0.,.84,1.36,.18,'.81 .37 .12'),
            ('head',0.,1.56,1.63,.115,'.63 .43 .31')):
        ET.SubElement(body,'geom',name='walker_'+name, type='capsule', size=str(r),
                      fromto=f'{x} 0 {lo} {x} 0 {hi}', rgba=color+' 1',
                      group='0',contype='1',conaffinity='1')
    return ET.tostring(scene, encoding='unicode')


class Traffic:
    def __init__(self, layout, case, receipt):
        source = traffic_xml(layout,case)
        self.case = case
        m = self.model = mj.MjModel.from_xml_string(source)
        d = self.data = mj.MjData(m)
        mj.mj_resetDataKeyframe(m,d,m.key('home').id)
        self.trigger = None
        self.index = m.body('traffic').mocapid[0]
        self.move()
        mj.mj_forward(m,d)
        actor = np.flatnonzero(m.geom_bodyid == m.body('traffic').id)
        robot = np.flatnonzero((m.geom_group == 3) & ((m.geom_contype | m.geom_conaffinity) != 0))
        if len(actor) != 4 or not len(robot):
            raise ValueError('Missing physical collision geometry')
        self.pairs = [(int(i),int(j)) for i in actor for j in robot]
        self.closest = None
        if receipt:
            Path(receipt).write_text(json.dumps(dict(layout=layout,traffic=case,
                xml_sha256=hashlib.sha256(source.encode()).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                mujoco=mj.__version__,geoms=m.ngeom),indent=2)+'\n')

    def move(self):
        # Match the encounter across runs with different planner latency.
        if self.trigger is None and self.data.qpos[0] >= -3.12:
            self.trigger = float(self.data.time)
        elapsed = 0. if self.trigger is None else self.data.time-self.trigger
        self.data.mocap_pos[self.index] = position(self.case,elapsed)

    def measure(self):
        d = self.data
        gap = min(mj.mj_geomDistance(self.model,d,i,j,30.,None) for i,j in self.pairs)
        if self.closest is None or gap < self.closest['clearance_m']:
            self.closest = dict(clearance_m=gap,sim_s=float(d.time),sample_period_s=.01,trigger_s=self.trigger)
