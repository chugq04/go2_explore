"""MuJoCo fixtures for cross-layout testing. Never imported by exploration."""
import hashlib
import json
from math import cos, sin, radians
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
from run_office import ROOT, load


def xml(layout):
    """Change the interior only. Keep floor, shell, robot and sensor rig."""
    if layout not in ('islands', 'oblique'):
        raise ValueError(layout)
    scene = ET.parse(ROOT/'scene.xml').getroot()
    scene.find('include').set('file', str(ROOT/'robot/go2.xml'))
    scene.find('compiler').set('meshdir', str(ROOT/'robot/assets'))
    scene.remove(scene.findall('include')[1])
    office = ET.parse(ROOT/'office.xml').getroot()
    for asset in office.findall('.//*[@file]'):
        asset.set('file', str(ROOT/asset.get('file')))
    world = office.find('worldbody')
    for body in world.findall('body'):
        name = body.get('name', '')
        if layout == 'oblique' and name == 'desk_0':
            angle = radians(29)
            body.set('pos', f'{-2.88*cos(angle)} {-2.88*sin(angle)} 0')
            body.set('quat', f'{cos(angle/2)} 0 0 {sin(angle/2)}')
        elif name.startswith(('desk_', 'chair_')):
            world.remove(body)
    # Boxes are solid, static and visible to both ray sensors.
    obstacles = ([(1.4, -1.35, .48, .95, 1.38, -24),
                  (-1.75, -.25, .85, .42, .94, 33),
                  (.25, 2., 1.06, .44, 1.65, 6)] if layout == 'islands'
                 else [(-2.15, 1.7, .56, .43, 1.3, 14)])
    for i, (x,y,a,b,h,deg) in enumerate(obstacles):
        ET.SubElement(world, 'geom', name=f'fixture_{i}', type='box',
                      pos=f'{x} {y} {h/2}', size=f'{a} {b} {h/2}',
                      euler=f'0 0 {radians(deg)}', rgba='.31 .44 .49 1',
                      group='0', contype='1', conaffinity='1')
    scene.extend(office)
    return ET.tostring(scene, encoding='unicode')


def load_layout(layout, receipt=None):
    if layout == 'office':
        model, data = load()
        source = (ROOT/'scene.xml').read_bytes() + (ROOT/'office.xml').read_bytes()
    else:
        source = xml(layout).encode()
        model = mj.MjModel.from_xml_string(source.decode())
        data = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, data, model.key('home').id)
        mj.mj_forward(model, data)
    if receipt:
        digest = hashlib.sha256(source).hexdigest()
        Path(receipt).write_text(json.dumps(dict(layout=layout, xml_sha256=digest,
            mujoco=mj.__version__, geoms=model.ngeom), indent=2)+'\n')
    return model, data
