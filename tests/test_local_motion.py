import unittest
from types import SimpleNamespace

import numpy as np

from exploration.local_motion import MotionGuard, changes, ZERO
from exploration.voxel import VoxelMap


def sample():
    return VoxelMap((-3,-3,-.2),.05,(120,120,54))


def column(x,y):
    z = np.linspace(.14,1.35,18)
    return np.column_stack((z*0+x,z*0+y,z))


def explorer():
    return SimpleNamespace(pose=np.zeros(3),map=SimpleNamespace(radius=.57),corners=None,
                           valid=lambda p,q: True, follower=SimpleNamespace(horizon=1.12))


class MotionTests(unittest.TestCase):
    def test_unknown_and_static_are_not_motion(self):
        m = sample()
        sensor = np.array([0.,0.,.4])
        p = column(1.,0.)
        self.assertFalse(changes(m,p,sensor))
        m.free_scan_counts.fill(4)
        self.assertEqual(len(changes(m,p,sensor)),1)
        m.raw_hit_history[tuple(m.world_to_grid(p).T)] = 4
        self.assertFalse(changes(m,p,sensor))

    def test_sensor_to_hold_and_mask(self):
        m = sample()
        m.free_scan_counts.fill(8)
        guard = MotionGuard()
        for i in range(5):
            p = column(1.,-.85+i*.08)
            guard.observe(m,p,np.array([0.,0.,.4]),i*.1)
        self.assertEqual(len(guard.tracks),1)
        self.assertTrue(guard.tracks[0].moving)
        self.assertEqual(guard.filter(explorer(),(.5,0.,0.),.4,.48),ZERO)
        self.assertEqual(guard.status,'yield')
        self.assertFalse(guard.camera_mask(p,.4).any())
        self.assertTrue(guard.camera_mask(column(1.7,0.),.4).all())
        guard.observe(m,np.empty((0,3)),np.zeros(3),1.1)
        self.assertFalse(guard.tracks)
        self.assertEqual(guard.filter(explorer(),(.5,0.,0.),1.1,1.2),(.5,0.,0.))

    def test_stationary_and_association(self):
        guard=MotionGuard()
        for i in range(8):
            rows=[(np.array([1.,.5]),.26),(np.array([1.+.07*i,-.5]),.26)]
            guard.associate(rows[::1 if i%2 else -1],i*.1)
        self.assertEqual(len(guard.tracks),2)
        self.assertEqual(sum(a.moving for a in guard.tracks),1)

    def test_stale_never_releases(self):
        guard=MotionGuard()
        guard.last=.4
        for t,clock in ((.4,.90),(.7,.7),(.2,.25)):
            self.assertEqual(guard.filter(explorer(),(0.,0.,.2),t,clock),ZERO)
            self.assertEqual(guard.status,'stale_stop')

    def test_slow_requires_independent_sweep(self):
        guard=MotionGuard()
        guard.last=.5
        guard.conflict=lambda e,c: 1 if c[0]>.15 else None
        e=explorer()
        self.assertEqual(guard.filter(e,(.5,0.,0.),.5,.5),(.15,0.,0.))
        e.valid=lambda p,q: False
        self.assertEqual(guard.filter(e,(.5,0.,0.),.5,.5),ZERO)
        guard.conflict=lambda e,c: None
        self.assertEqual(guard.filter(e,(.15,0.,0.),.6,.6),ZERO)
