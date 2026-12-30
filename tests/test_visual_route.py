"""Strict first returns, typed path reward and handoffs. No simulator or ROS."""
import math
import unittest
from unittest.mock import patch

import numpy as np

from exploration.async_select import snapshot
from exploration.visual_route import (trace, predict, deficits, target_keys,
                                      path_samples, choose_route)
from tests.test_camera_objective import fixture
from tests.test_forward_handoffs import result


class RayTraversal(unittest.TestCase):
    def setUp(self):
        self.e=fixture()
        self.m=self.e.map
        self.m.free.fill(1)
        self.a=np.array([.021,.021,.421])
        self.m.hits[tuple(self.m.world_to_grid([.901,.021,.421]))]=1

    def ray(self, direction=(1.,0.,0.), origin=None, far=5.):
        u=np.array(direction)/np.linalg.norm(direction)
        return trace(self.m,self.a if origin is None else origin,u[None,:],.2,far)

    def test_below_min_range_still_blocks(self):
        rows,points,floor=self.ray()
        self.assertEqual(rows.tolist(),[0])
        self.assertFalse(floor[0])
        self.assertAlmostEqual(points[0,0],.925)
        ix=tuple(self.m.world_to_grid([.101,.021,.421]))
        self.m.free[ix]=0
        self.assertFalse(len(self.ray()[0]))
        self.m.hits[ix]=1
        self.assertFalse(len(self.ray()[0]))

    def test_negative_axis_and_limits(self):
        self.assertFalse(len(self.ray(far=.8)[0]))
        self.assertTrue(len(self.ray((-1,0,0),np.array([1.5,.021,.421]))[0]))
        self.assertFalse(len(self.ray((-1,0,0),np.array([2.1,.021,.421]))[0]))
        self.assertFalse(len(self.ray((0,1,0))[0]))

    def test_brief_corner_crossing_blocks_wall(self):
        self.m.hits.fill(0)
        self.m.hits[self.m.world_to_grid([.9,0,0])[0],:,:]=1
        self.assertTrue(len(self.ray((1,.9999,0))[0]))
        # Enters x=.10 just before y=.10, crossing a tiny positive interval.
        ix=tuple(self.m.world_to_grid([.125,.075,.425]))
        self.m.free[ix]=0
        self.assertFalse(len(self.ray((1,.9999,0))[0]))
        self.assertTrue(len(self.ray((1,1,0))[0]))

    def test_floor_requires_support_and_unbroken_visibility(self):
        self.m.support_hits.fill(2)
        self.assertFalse(len(self.ray((1,0,-.3))[0]))
        self.m.support_hits.fill(3)
        rows,xyz,floor=self.ray((1,0,-.3))
        self.assertTrue(floor[0])
        self.assertAlmostEqual(xyz[0,2],0.)
        self.m.free[:,:,self.m.world_to_grid([0,0,.025])[2]]=0
        self.assertFalse(len(self.ray((1,0,-.3))[0]))

    def test_calibrated_pose_and_batch_equivalence(self):
        self.m.hits.fill(0)
        self.m.support_hits.fill(3)
        poses=[(-.92,0.,0.),(-.92,0.,math.pi),(.65,0.,math.pi)]
        batch=predict(self.e,poses)
        self.assertEqual(batch,[predict(self.e,[p])[0] for p in poses])
        self.assertTrue(batch[0])
        self.assertFalse(batch[1])
        self.assertTrue(all(x>=0 and z==-1 for x,y,z in batch[0]))
        self.assertEqual(self.e.camera_coverage.frames,0)


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.e=e=fixture()
        e.cfg['camera_route']='closed'
        e.map.free.fill(1)
        e.map.support_hits.fill(3)
        e.grid=e.map.query_2d()
        e.now=120.
        e.began=0.
        self.items=[(.1,.8,(.8,0.),0.,1.)]
        self.novelty=np.ones(e.map.shape[:2])
        self.floor=(5,0,-1)
        self.wall=(5,0,7)

    def test_distinct_types_no_vote_merging(self):
        ledger=self.e.camera_coverage
        ledger.records[(5,0,0)]=6
        ledger.floor_records[(5,0,-1)]=2
        ledger.floor_records[(5,0,0)]=2
        ledger.nonfloor_records[(5,0,0)]=3
        self.assertEqual(deficits(ledger,[self.floor,self.floor,(5,0,0)]),{self.floor:1})
        ledger.floor_records[(5,0,-1)]=3
        self.assertFalse(deficits(ledger,[self.floor]))

    def test_snapshot_target_gate_and_no_alias(self):
        e=self.e
        s=snapshot(e)
        e.camera_objective.targets.fill(False)
        self.assertIsNone(s.camera_objective)
        keys={self.floor,self.wall,(5,0,0),(-200,-200,0),(200,200,73)}
        self.assertEqual(target_keys(s,keys),{self.floor,self.wall})
        self.assertFalse(target_keys(e,keys))

    def test_shortest_wrapped_turn_in_path_samples(self):
        path=[(0.,0.,math.pi-.30),(0.,0.,-math.pi+.30),(-.9,0.,-math.pi+.30)]
        poses=path_samples(path)
        self.assertTrue(all(abs(p[2])>2.8 for p in poses))
        self.assertEqual(len(poses),4)
        np.testing.assert_allclose(poses[-1],path[-1])

    def test_union_and_all_edges_verified(self):
        e=self.e
        with patch('exploration.visual_route.predict',side_effect=lambda e,p,stride:[{self.floor,self.wall}]*len(p)):
            with patch.object(e,'valid',return_value=True) as valid:
                path,gain,info=choose_route(e,self.items,self.novelty)
                for a,b in zip(path,path[1:]):
                    valid.assert_any_call(a,b)
            self.assertEqual(gain,6.)
            self.assertEqual(info['visual_route']['nonfloor'],1)
            self.assertEqual(info['visual_route']['floor'],1)
            with patch.object(e,'valid',return_value=False):
                self.assertIsNone(choose_route(e,self.items,self.novelty))
        self.assertFalse(e.camera_coverage.records)

    def test_prefetch_discount_is_not_an_observation(self):
        e=self.e
        e.follower.set_path([(-.5,0.,0.),tuple(e.pose)])
        e._physical_pose=(-.5,0.,0.)
        e._prefetch_anchor=e.pose.copy()
        with patch('exploration.visual_route.predict',side_effect=lambda e,p,stride:[{self.wall}]*len(p)):
            self.assertIsNone(choose_route(e,self.items,self.novelty))
        self.assertEqual(e.camera_coverage.frames,0)
        self.assertEqual(target_keys(e,{self.wall}),{self.wall})

    def test_no_collinear_merge_during_terminal_pivot(self):
        e=self.e
        e.last_plan_info={'search_space':'forward_corridor'}
        e.follower.set_path([(0.,0.,-.05),tuple(e.pose)])
        e.goal=e.pose.copy()
        r=result(e,[tuple(e.pose),(.8,0.,0.)],'prefetch')
        r['info']=dict(e.last_plan_info)
        self.assertFalse(e._extend_straight(r))


class EscapeTests(unittest.TestCase):
    def setUp(self):
        from tests.test_camera_gain import CameraGainTests
        e=self.e=CameraGainTests().make()
        e.map.free.fill(1)
        e.map.support_hits.fill(3)
        e.grid=e.map.query_2d()
        e.cfg.update(camera_route='closed',allow_reverse=False)
        e.pose=np.array([-1.5,0.,0.])
        e.map.current_pose=(*e.pose,0.)
        e.history=[[0.,*e.pose]]
        e.selection_stats={}
        e.now=80.
        e.began=0.
        self.clear=np.ones(e.map.shape[:2])

    def test_bypass_validates_entire_path_without_voting(self):
        from exploration.visual_route import bypass
        from tests.test_forward_handoffs import forward
        e=self.e
        with patch.object(e,'valid',wraps=e.valid) as valid:
            path,gain,info=bypass(e,self.clear)
            self.assertEqual(info['search_space'],'verified_camera_bypass')
            self.assertEqual(len(path),5)
            self.assertTrue(forward(path))
            for a,b in zip(path,path[1:]):
                valid.assert_any_call(a,b)
        self.assertEqual(e.camera_coverage.frames,0)

    def test_bypass_cannot_cross_unknown_or_overhead(self):
        from exploration.visual_route import bypass
        e=self.e
        e.map.free.fill(0)
        self.assertIsNone(bypass(e,self.clear))
        e.map.free.fill(1)
        e.grid['overhead'].fill(True)
        self.assertIsNone(bypass(e,self.clear))

    def test_inspection_turn_requires_gain_and_sweep(self):
        from exploration.visual_route import inspect_turn
        e=self.e
        self.assertIsNone(inspect_turn(e))
        def sample(e,poses,stride):
            return [{(i,0,1) for i in range(15)}]*len(poses)
        with patch('exploration.visual_route.predict',side_effect=sample):
            e.camera_objective.targets.fill(True)
            with patch.object(e,'valid',return_value=False):
                self.assertIsNone(inspect_turn(e))
            path,gain,info=inspect_turn(e)
            self.assertEqual(gain,45.)
            self.assertEqual(info['probe_action'],'turn')
            self.assertEqual(path[0][:2],path[-1][:2])
            e._probe_streak=1
            self.assertIsNone(inspect_turn(e))
            self.assertIsNotNone(inspect_turn(e,after_forward=True))
            e._prefetch_anchor=e.pose
            self.assertIsNone(inspect_turn(e,after_forward=True))
            self.assertFalse(e.camera_coverage.records)


class ProgressTests(unittest.TestCase):
    setUp=RouteTests.setUp

    def test_geometry_only_changes_order_never_votes(self):
        e=self.e
        e.cfg.update(prefer_observed_overhead_corridors=False,global_home_field=False)
        e.last_interior=-100.
        before=e.camera_objective.targets.copy()
        def proposal(name):
            return [tuple(e.pose),(.8,0.,0.)],3.,dict(search_space=name)
        with patch('exploration.planner.choose_sweep',return_value=proposal('forward_corridor')), \
             patch('exploration.gap_views.inspection',return_value=proposal('interior_camera_gap')):
            e.geometry_diagnostic={'fraction':.55}
            e._select()
            self.assertEqual(e.last_plan_info['search_space'],'forward_corridor')
            e.geometry_diagnostic={'fraction':1.}
            e._select()
            self.assertEqual(e.last_plan_info['search_space'],'interior_camera_gap')
        np.testing.assert_array_equal(e.camera_objective.targets,before)
        self.assertIsNone(e.camera_objective.result)
        self.assertEqual(e.camera_coverage.frames,0)

    def test_many_unseen_surfaces_do_not_override_a_repeated_corridor(self):
        from exploration.visual_route import route_candidates
        self.novelty.fill(.1)
        self.assertEqual(list(route_candidates(self.e,self.items,self.novelty)),[])
        self.assertIsNone(choose_route(self.e,self.items,self.novelty))

    def test_terminal_turn_needs_a_supported_exit_and_sweep(self):
        from exploration.visual_route import route_candidates
        e=self.e
        e.grid['supported'].fill(False)
        self.assertEqual(len(list(route_candidates(e,self.items,self.novelty))),1)
        e.grid['supported'].fill(True)
        e.camera_objective.targets.fill(True)
        self.assertEqual(len(list(route_candidates(e,self.items,self.novelty))),3)
        def beams(e,poses,stride):
            return [{(x,y,1) for x in range(10) for y in range(10)} if abs(yaw)>1 else {self.wall}
                    for _,_,yaw in poses]
        def no_exit(a,b):
            return abs(b[1])<.05
        with patch('exploration.visual_route.predict',side_effect=beams):
            with patch.object(e,'valid',return_value=True):
                path,_,_=choose_route(e,self.items,self.novelty)
                self.assertGreater(abs(path[-1][2]),1.)
            with patch.object(e,'valid',side_effect=no_exit):
                path,_,_=choose_route(e,self.items,self.novelty)
                self.assertEqual(path[-1][2],0.)

    def test_detour_cost_ablation_changes_ranking_only(self):
        from types import SimpleNamespace
        e=self.e
        e._home_cost=0.
        e._home_field=SimpleNamespace(estimate=lambda xy:2.)
        with patch('exploration.visual_route.predict',side_effect=lambda e,p,stride:[{self.wall}]*len(p)):
            with patch.object(e,'valid',return_value=True):
                a=choose_route(e,self.items,self.novelty)
                e.cfg['camera_route']='local'
                b=choose_route(e,self.items,self.novelty)
        self.assertEqual(a[:2],b[:2])
        self.assertLess(a[2]['rank'],b[2]['rank'])
        self.assertEqual(b[2]['visual_route']['detour_m'],0.)
        self.assertFalse(e.camera_coverage.frames)


class RoofViewTests(unittest.TestCase):
    def setUp(self):
        self.e=e=fixture()
        e.map.free.fill(1)
        e.map.support_hits.fill(3)
        e.grid=e.map.query_2d()
        e.grid['overhead'].fill(True)
        e.camera_objective.targets.fill(True)
        e.cfg['camera_route']='roof'
        self.keys={(i,j,-1) for i in range(6) for j in range(6)}

    def test_only_unconfirmed_roof_floor_outside_current_frustum(self):
        from exploration.roof_views import propose,still_useful
        e=self.e
        def sample(e,poses):
            return [self.keys if yaw>.4 else set() for x,y,yaw in poses]
        with patch('exploration.roof_views.predict',side_effect=sample):
            path,gain,info=propose(e)
            self.assertEqual(gain,36.)
            self.assertEqual(path[0][:2],path[-1][:2])
            self.assertTrue(still_useful(e,path))
            self.assertTrue(info['roof_turn'])
            self.assertEqual(e.camera_coverage.frames,0)
            e.grid['overhead'].fill(False)
            self.assertIsNone(propose(e))
            e.grid['overhead'].fill(True)
            e.camera_coverage.floor_records=dict.fromkeys(self.keys,3)
            self.assertFalse(still_useful(e,path))
            self.assertIsNone(propose(e))

    def test_known_view_and_unsafe_pivot_do_not_qualify(self):
        from exploration.roof_views import propose
        with patch('exploration.roof_views.predict',side_effect=lambda e,p:[self.keys]*len(p)):
            self.assertIsNone(propose(self.e))
        with patch('exploration.roof_views.predict',side_effect=lambda e,p:[set()]+[self.keys]*(len(p)-1)):
            with patch.object(self.e,'valid',return_value=False):
                self.assertIsNone(propose(self.e))

    def test_live_recheck_can_cancel_stale_turn(self):
        e=self.e
        path=[tuple(e.pose),(0.,0.,math.pi/2)]
        r=result(e,path)
        r['info']=dict(search_space='interior_camera_gap',roof_turn=True)
        with patch('exploration.roof_views.still_useful',return_value=False):
            self.assertFalse(e._apply_selection_result(r))
            self.assertEqual(e.selection_stats['status'],'ROOF_TURN_STALE_OR_BLOCKED')
        self.assertIsNone(e.goal)
        self.assertEqual(e.camera_coverage.frames,0)

    def test_live_recheck_does_not_replace_motion_validation(self):
        e=self.e
        path=[tuple(e.pose),(0.,0.,math.pi/2)]
        r=result(e,path)
        r['info']=dict(search_space='interior_camera_gap',roof_turn=True)
        with patch('exploration.roof_views.still_useful',return_value=True):
            with patch.object(e,'valid',return_value=False):
                self.assertFalse(e._apply_selection_result(r))
        self.assertEqual(e.selection_stats['status'],'LATEST_MAP_RECHECK_FAILED')
        self.assertIsNone(e.goal)
