"""Simulator-only scene invariants. No planning or runtime truth interface."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from mapping.sim_layout import load_layout,xml
from mapping.camera_sensor import CameraSensor,base_optical_transform
from run_office import ROOT


class Fixtures(unittest.TestCase):
    def test_same_robot_rig_and_floor(self):
        m,d=load_layout('office')
        for name in ('islands','oblique'):
            other,state=load_layout(name)
            self.assertEqual(m.opt.timestep,other.opt.timestep)
            self.assertEqual(m.nu,other.nu)
            np.testing.assert_allclose(d.qpos,state.qpos)
            np.testing.assert_allclose(base_optical_transform(m,d),base_optical_transform(other,state))
            np.testing.assert_allclose(d.site('lidar').xpos,state.site('lidar').xpos)
            np.testing.assert_allclose(d.site('lidar').xmat,state.site('lidar').xmat)
            np.testing.assert_allclose(m.geom('floor').size,other.geom('floor').size)
            np.testing.assert_allclose(CameraSensor(m,d).K,CameraSensor(other,state).K)

    def test_layout_receipt_and_solid_obstacles(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'mapping_output') as tmp:
            for name,count in (('islands',3),('oblique',1)):
                path=Path(tmp)/(name+'.json')
                m,d=load_layout(name,path)
                spec=json.loads(path.read_text())
                self.assertEqual(spec['layout'],name)
                self.assertEqual(spec['xml_sha256'],hashlib.sha256(xml(name).encode()).hexdigest())
                desks=[m.body(i).name for i in range(m.nbody) if m.body(i).name.startswith('desk_')]
                self.assertEqual(desks,[] if name=='islands' else ['desk_0'])
                for i in range(count):
                    idx=m.geom('fixture_%d'%i).id
                    self.assertEqual(m.geom_group[idx],0)
                    self.assertTrue(m.geom_contype[idx] and m.geom_conaffinity[idx])
                if desks:
                    self.assertGreater(abs(d.body('desk_0').xmat[1]),.2)

    def test_reject_arbitrary_files(self):
        with self.assertRaises(ValueError):
            load_layout('../example.xml')
