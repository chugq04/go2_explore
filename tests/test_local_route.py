import unittest
import numpy as np
from exploration.async_select import snapshot
from exploration.local_route import reconnect, regularize, reserve, schedule, worker
from tests.test_adaptive_route import fixture
from tests.test_forward_handoffs import forward, result


def sample():
    e = fixture(extent=10.)
    e.cfg.update(local_navigation=True,async_selection=True)
    e.goal=np.array([3.6,0.,0.])
    e.follower.set_path([tuple(e.pose),tuple(e.goal)])
    e.last_plan_info=dict(search_space='forward_corridor')
    return e


def obstruction(e):
    m=e.map
    i,j,k=m.world_to_grid([1.45,0.,.25])
    m.hits[i-2:i+3,j-2:j+3,k]=1
    e.grid=m.query_2d()


class LocalRoutes(unittest.TestCase):
    def test_stationary_box_reconnect_and_live_rejection(self):
        e=sample()
        self.assertFalse(schedule(e))
        obstruction(e)
        goal=e.goal.copy()
        e.now += .4
        self.assertTrue(schedule(e))
        self.assertIsNone(e.goal)
        self.assertIsNone(e._prefetched_result)
        s=snapshot(e)
        worker(s)
        path=s.follower.path
        self.assertTrue(path,s.last_plan_info)
        self.assertTrue(forward(path))
        self.assertTrue(reserve(e,path))
        np.testing.assert_allclose(path[-1],goal)
        self.assertTrue(any(abs(p[1])>.5 for p in path))
        r=result(e,path,'repair')
        r['info']=s.last_plan_info
        cell=e.map.world_to_grid([*max(path,key=lambda p:abs(p[1]))[:2],.25])
        e.map.hits[tuple(cell)]=1
        e.grid=e.map.query_2d()
        self.assertFalse(e._apply_selection_result(r))
        self.assertIsNone(e.goal)
        self.assertFalse(e.camera_coverage.records)

    def test_unknown_barrier(self):
        e=sample()
        i,_,k=e.map.world_to_grid([1.45,0.,.25])
        e.map.free[i,:,k]=0
        e.grid=e.map.query_2d()
        path,_=reconnect(e,e.goal)
        self.assertFalse(path)

    def test_no_portal_or_manual_continuation(self):
        e=sample()
        obstruction(e)
        e.last_plan_info['portal']=True
        self.assertFalse(schedule(e))
        e.last_plan_info['portal']=False
        self.assertTrue(schedule(e))
        e.invalidate_route()
        self.assertIsNone(e._repair_goal)

    def test_smoothing_is_only_a_hint(self):
        q=regularize([[0.,0.],[1.,1.],[2.,0.]])
        np.testing.assert_allclose([q[0],q[-1]],[[0.,0.],[2.,0.]])
        self.assertLess(max(p[1] for p in q),1.)


class LocalFillet(unittest.TestCase):
    def make(self):
        import math
        e=sample()
        e.pose=np.array([-.70,0.,0.])
        e.goal=np.array([0.,2.,math.pi/2])
        e.follower.set_path([(-2.,0.,0.),(0.,0.,0.),(0.,0.,math.pi/2),tuple(e.goal)])
        e.last_plan_info=dict(search_space='local_reconnection')
        e.corners.slow_since=e.now-1.
        return e

    def test_internal_fillet_rejoins_measured_pose(self):
        from exploration.curve import arc_pose
        e=self.make()
        original=e.goal.copy()
        self.assertEqual(e.corners.command(e),(.12,0.,.18))
        e.now+=8.5
        e.pose=np.array(arc_pose(e.pose,.18,8.5))
        self.assertEqual(e.corners.command(e),(.15,0.,0.))
        np.testing.assert_allclose(e.goal,original)
        np.testing.assert_allclose(e.follower.path[0],e.pose)
        np.testing.assert_allclose(e.follower.path[-1],original)
        self.assertIsNone(e.corners.active)

    def test_no_unseen_curve(self):
        e=self.make()
        e.map.free[tuple(e.map.world_to_grid([-.14,.42,.3]))]=0
        e.grid=e.map.query_2d()
        self.assertNotEqual(e.corners.command(e),(.12,0.,.18))
        self.assertIsNone(e.corners.active)
