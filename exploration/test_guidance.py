import unittest
import numpy as np
from .guidance import verify_guide,route_with_start_connectors
from .test_planner import config
from .planner import Explorer


class GuidanceTests(unittest.TestCase):
    def test_clear_staircase_is_shortened_only_after_swept_checks(self):
        calls=[]
        def valid(a,b):calls.append((a,b));return True
        positions=[(0,0),(.2,0),(.2,.2),(.4,.2),(.4,.4),(.6,.4)]
        path,info=verify_guide((0,0,0),(.6,.4,None),positions,valid)
        self.assertTrue(path,info)
        self.assertGreater(info['verified_shortcuts'],0)
        self.assertLess(len(path),len(positions))
        self.assertTrue(all((a,b) in calls for a,b in zip(path,path[1:])))

    def test_shortcut_cannot_cut_through_obstacle(self):
        rejected=[]
        def valid(a,b):
            alpha=np.linspace(0,1,100)
            xy=np.asarray(a[:2])[None,:]+alpha[:,None]*(np.asarray(b[:2])-a[:2])
            hit=((abs(xy[:,0])<.21)&(abs(xy[:,1])<.31)).any()
            if hit:rejected.append((a,b))
            return not hit
        route=[(-.8,0),(-.5,0),(-.5,.6),(.5,.6),(.8,.6),(.8,0)]
        path,info=verify_guide((-.8,0,0),(.8,0,None),route,valid)
        self.assertTrue(path,info);self.assertTrue(rejected)
        self.assertTrue(all(valid(a,b) for a,b in zip(path,path[1:])))

    def test_connector_can_leave_a_turn_constrained_start_without_relaxing_checks(self):
        cfg=config();e=Explorer(cfg,(0,0,0));e.map.free.fill(1);e.map.support_hits.fill(3);e.grid=e.map.query_2d()
        calls=[]
        def valid(a,b):
            # In this fixture turning at x<.25 is forbidden, but a straight
            # prefix is safe. Every output primitive must have passed this gate.
            good=not (abs(a[2]-b[2])>1e-9 and min(a[0],b[0])<.25)
            if good:calls.append((tuple(a),tuple(b)))
            return good
        old=e.pose.copy()
        path,info=route_with_start_connectors(e.map,e.grid,e.pose,(0.,.8,None),
            np.full(e.map.shape[:2],2.),valid,max_wall_s=3.,offsets=(0.,.6))
        self.assertTrue(path,info);self.assertEqual(info['start_connector_m'],.6)
        self.assertTrue(all((tuple(a),tuple(b)) in calls for a,b in zip(path,path[1:])))
        np.testing.assert_array_equal(e.pose,old)

    def test_unknown_prefix_is_not_assumed_safe(self):
        cfg=config();e=Explorer(cfg,(0,0,0));e.map.free.fill(1);e.map.support_hits.fill(3);e.grid=e.map.query_2d()
        path,info=route_with_start_connectors(e.map,e.grid,e.pose,(0.,.8,None),
            np.full(e.map.shape[:2],2.),lambda a,b:False,max_wall_s=1.,offsets=(0.,.6,-.6))
        self.assertFalse(path)

    def test_budget_never_returns_unverified_route(self):
        path,info=verify_guide((0,0,0),(1,0,None),[(0,0),(1,0)],lambda a,b:True,max_wall_s=0)
        self.assertFalse(path);self.assertEqual(info['reason'],'guide_verification_budget')


if __name__=='__main__':unittest.main()
