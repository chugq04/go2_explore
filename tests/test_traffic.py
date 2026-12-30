"""MuJoCo sensor and physical proxy tests. No ROS or explorer imports."""
import unittest
import numpy as np
import mujoco as mj
from mapping.traffic import Traffic,position
from run_office import WORLD


class TestTraffic(unittest.TestCase):
    def test_hit_and_clear(self):
        actor=Traffic('office','cross',None)
        m,d=actor.model,actor.data
        p=np.array([-3.72,-3.12,.45])
        v=np.array([1.,0.,0.])
        actor.trigger=20.55
        for t,expected in ((19.,False),(22.1,True),(25.,False)):
            d.time=t
            actor.move()
            mj.mj_forward(m,d)
            h=np.empty(1,np.int32)
            self.assertGreater(mj.mj_ray(m,d,p,v,WORLD,1,-1,h),0)
            self.assertEqual(m.geom(h[0]).name.startswith('walker_'),expected)
            actor.measure()
        self.assertGreater(actor.closest['clearance_m'],.5)
        self.assertEqual(m.nu,12)
        self.assertTrue(all(m.geom_contype[a] and m.geom_conaffinity[a] for a,_ in actor.pairs))

    def test_no_robot_state_input(self):
        self.assertEqual(position('cross',.5),position('block',.5))
        self.assertGreater(position('cross',26.)[1],position('block',26.)[1])
        with self.assertRaises(ValueError):
            position('bad',1.)
