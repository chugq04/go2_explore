"""Synthetic partial overhead observations. No simulation or reference routes."""
from unittest.mock import patch
import unittest
import math
import numpy as np
from scipy import ndimage as ndi

from exploration import row_route, aisle
from tests.test_curve import setup
from tests.test_forward_handoffs import result


def fixture(rotated=False,mirror=False):
    e=setup()
    e.cfg.update(camera_route='glide',row_sweeps=True)
    e.now=65.
    e._prefetched_result=None
    e.inferred_bounds=(-3.,3.,-3.,3.)
    e.start_region=None
    e.selection_stats={}
    m=e.map
    m.origin[0]=-3.
    grid=m.grid_to_world(np.indices(m.shape[:2]).transpose(1,2,0))
    x,y=grid[:,:,0],grid[:,:,1]
    if rotated:x,y=y,x
    sign=-1 if mirror else 1
    e.grid['overhead']=(abs(x)<1.42)&(abs(abs(y)-1.14)<.36)
    e.start=np.array([-2.23*sign,-2.1,0.])
    e.pose=np.array([2.1*sign,-2.05,0. if sign==1 else math.pi])
    if rotated:
        e.start[:2]=e.start[1::-1]
        e.pose[:2]=e.pose[1::-1]
        e.pose[2]=math.pi/2-e.pose[2]
    e.map.current_pose=(*e.pose,0.)
    e.history=[[5.,*e.start],[65.,*e.pose]]
    clear=ndi.distance_transform_edt(~e.grid['overhead'])*m.resolution
    return e,clear


class RowRoute(unittest.TestCase):
    def propose(self,e,clear,n=25):
        with patch('exploration.residual_views.route_gains',return_value=[(n,0,0,0)]*3):
            return row_route.propose(e,clear)

    def test_from_sensor_rows_in_both_axes_and_directions(self):
        for rot in (False,True):
            for mirror in (False,True):
                e,clear=fixture(rot,mirror)
                pair=row_route.rows(e)
                self.assertIsNotNone(pair)
                axis=pair[0]
                self.assertAlmostEqual(axis[int(rot)],-1 if mirror else 1)
                leg,_,info=self.propose(e,clear)
                self.assertEqual(info['row_pass']['stage'],'connector')
                self.assertTrue(aisle.open_leg(e,leg))
                e.pose=np.array(leg[-1])
                e.map.current_pose=(*e.pose,0.)
                leg,_,info=self.propose(e,clear)
                self.assertEqual(info['row_pass']['stage'],'middle')
                self.assertGreater((e.pose[:2]-leg[-1][:2])@axis,2.)
                self.assertTrue(aisle.open_leg(e,leg))
                self.assertFalse(e.camera_coverage.records)

    def test_requires_two_observed_rows_and_new_views(self):
        e,clear=fixture()
        self.assertIsNone(self.propose(e,clear,n=0))
        e.grid['overhead'][:,:e.map.shape[1]//2]=False
        self.assertIsNone(row_route.rows(e))
        self.assertIsNone(self.propose(e,clear))

    def test_single_row_after_shallow_approach_is_only_a_probe(self):
        e,clear=fixture()
        e.grid['overhead'][:,e.map.shape[1]//2:]=False
        e.last_plan_info['shallow_entry']={'predicted_targets':60}
        self.assertIsNone(row_route.rows(e))
        self.assertIsNone(self.propose(e,clear,n=0))
        path,_,info=self.propose(e,clear,n=140)
        self.assertEqual(info['row_pass']['stage'],'edge_probe')
        self.assertIsNone(info['row_pass']['estimated_gap_m'])
        self.assertTrue(aisle.open_leg(e,path))
        self.assertTrue(all(e.valid(a,b) for a,b in zip(path,path[1:])))
        e.map.free.fill(0)
        e.plan_free=None
        self.assertIsNone(self.propose(e,clear,n=140))
        self.assertFalse(e.camera_coverage.records)

    def test_turn_and_exit_still_require_full_swept_clearance(self):
        e,clear=fixture()
        self.assertIsNotNone(self.propose(e,clear))
        old=e.valid
        e.valid=lambda a,b: b[0]>1.5 and old(a,b)
        self.assertIsNone(self.propose(e,clear))
        e.valid=old
        e.map.free.fill(0)
        e.plan_free=None
        self.assertIsNone(self.propose(e,clear))

    def test_overshoot_is_cut_only_before_arrival_and_with_live_reserve(self):
        e,clear=fixture()
        e.pose=np.array([2.1,-1.60,math.pi/2])
        e.goal=np.array([2.1,.78,math.pi/2])
        e.follower.set_path([tuple(e.pose),tuple(e.goal)])
        e.map.current_pose=(*e.pose,0.)
        self.assertTrue(row_route.approaching_gap(e))
        from exploration.async_select import snapshot
        trial=snapshot(e,e.goal)
        path,_,info=self.propose(trial,clear)
        self.assertGreater(info['earlier_bend_m'],.6)
        self.assertEqual(info['row_pass']['stage'],'middle')
        np.testing.assert_array_equal(e.goal,info['original_vertex'])
        accepted=dict(result(e,path,'prefetch'),info=info)
        e.last_command[0]=.5
        e.pose[1]=-.58
        self.assertFalse(aisle.adopt_bend(e,accepted))
        self.assertEqual(accepted['bend_check']['reason'],'braking_reserve')
        e.pose[1]=-1.2
        self.assertTrue(aisle.adopt_bend(e,accepted))
        np.testing.assert_allclose(e.goal,path[0])
        e.cfg['row_sweeps']=False
        self.assertFalse(row_route.approaching_gap(e))

    def test_near_end_requires_forward_trace_and_open_onward_view(self):
        for rotated in (False,True):
            e,clear=fixture(rotated)
            u,v,*_=row_route.rows(e)
            yaw=math.atan2(-u[1],-u[0])
            e.pose=np.array([*(-2.12*u),yaw])
            e.map.current_pose=(*e.pose,0.)
            self.assertIsNone(self.propose(e,clear,n=200))
            e.history.extend([[70+i,*(x*u),yaw] for i,x in enumerate(np.linspace(1.25,-1.25,21))])
            e.now=105.
            path,_,info=self.propose(e,clear,n=200)
            self.assertEqual(info['row_pass']['stage'],'near_end')
            self.assertGreater(np.dot(path[-1][:2],v),2.)
            self.assertTrue(aisle.open_leg(e,path))
            self.assertIsNone(self.propose(e,clear,n=0))
            with patch('exploration.aisle.pair_clear',return_value=False):
                self.assertIsNone(self.propose(e,clear,n=200))
            e.history=e.history[::-1]
            self.assertIsNone(self.propose(e,clear,n=200))

    def test_edge_probe_extension_aligns_and_requires_real_exit(self):
        e,clear=fixture()
        e.pose=np.array([2.1,-.53,math.pi/2])
        e.map.current_pose=(*e.pose,0.)
        e.last_plan_info['row_pass']={'stage':'edge_probe'}
        path,_,info=self.propose(e,clear,n=90)
        self.assertEqual(len(path),2)
        self.assertEqual(info['row_pass']['stage'],'connector')
        self.assertAlmostEqual(path[-1][1],info['row_pass']['center'])
        self.assertAlmostEqual(path[-1][2],path[0][2])
        e.valid=lambda p,q:q[0]>1.9
        self.assertIsNone(self.propose(e,clear,n=90))

    def test_occluded_corner_requires_safe_observation_and_reentry(self):
        e,clear=fixture()
        e.pose=np.array([-2.15,0.,math.pi])
        e.map.current_pose=(*e.pose,0.)
        e.history.extend([[70+i,x,0.,math.pi] for i,x in enumerate(np.linspace(1.3,-1.3,24))])
        e.now=100.
        old=e.valid
        e.valid=lambda a,b: b[1]<1.98 and old(a,b)
        leg,_,info=self.propose(e,clear,n=200)
        self.assertEqual(info['row_pass']['stage'],'near_probe')
        self.assertTrue(all(e.valid(a,b) for a,b in zip(leg,leg[1:])))
        self.assertTrue(aisle.pair_clear(e,leg,dict(end=leg[0][:2])))
        e.valid=lambda a,b: a[1]-b[1]<.7 and b[1]<1.98 and old(a,b)
        self.assertIsNone(self.propose(e,clear,n=200))

    def test_stale_generic_preview_does_not_merge_past_observation(self):
        from types import SimpleNamespace
        e,_=fixture()
        e.pose=np.array([2.1,-1.85,math.pi/2])
        e.goal=np.array([2.1,-.6,math.pi/2])
        e.last_plan_info['row_pass']={'stage':'edge_probe'}
        e.follower.set_path([tuple(e.pose),tuple(e.goal)])
        info={'search_space':'forward_corridor'}
        r=dict(result(e,[tuple(e.goal),(2.1,1.95,math.pi/2)],'prefetch'),info=info)
        e._selector=SimpleNamespace(poll=lambda:r,last_error=None)
        e._poll_selection()
        self.assertAlmostEqual(e.goal[1],-.6)
        self.assertIsNone(e._prefetched_result)
        self.assertEqual(e.selection_events[-1]['status'],'ROW_REOBSERVE')
        for flag in ('row_pass','portal','survey_exit','survey_followup'):
            self.assertFalse(row_route.refresh_probe(e,dict(info,**{flag:True})))
        self.assertFalse(row_route.refresh_probe(e,{'search_space':'residual_camera_sweep'}))
        e.cfg['row_sweeps']=False
        self.assertFalse(row_route.refresh_probe(e,info))

    def test_unlabelled_route_can_pass_same_sensed_gap(self):
        e,clear=fixture()
        e.pose=np.array([2.1,-1.85,math.pi/2])
        e.goal=np.array([2.1,.72,math.pi/2])
        e.follower.set_path([tuple(e.pose),tuple(e.goal)])
        info={'search_space':'forward_corridor'}
        self.assertTrue(row_route.refresh_probe(e,info))
        self.assertFalse(row_route.refresh_probe(e,dict(info,portal={'axis':'y'})))
        with patch.object(e,'boundary_trusted',False):
            self.assertFalse(row_route.refresh_probe(e,info))
        e.goal[2]=-math.pi/2
        self.assertFalse(row_route.refresh_probe(e,info))
        e.goal[2]=math.pi/2
        e.grid['overhead'].fill(False)
        self.assertFalse(row_route.refresh_probe(e,info))

    def test_back_view_needs_measured_aisle_and_full_way_out(self):
        e,clear=fixture()
        e.pose=np.array([-2.15,2.15,math.pi/2])
        e.map.current_pose=(*e.pose,0.)
        self.assertIsNone(self.propose(e,clear,n=120))
        e.history.extend([[70+i,x,0.,math.pi] for i,x in enumerate(np.linspace(1.3,-1.3,24))])
        e.now=128.
        self.assertIsNone(self.propose(e,clear,n=0))
        path,_,info=self.propose(e,clear,n=120)
        self.assertEqual(info['row_pass']['stage'],'back_view')
        self.assertLess(math.dist(path[-1][:2],e.start[:2]),1.5)
        self.assertTrue(all(e.valid(a,b) for a,b in zip(path,path[1:])))
        self.assertTrue(aisle.open_leg(e,path))
        # The far-side sample by itself still fits. A blocked way down
        # must reject both the joint proposal and a cached worker result.
        old=e.valid
        e.valid=lambda a,b: b[1]>0. and old(a,b)
        self.assertIsNone(self.propose(e,clear,n=120))
        self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
        self.assertEqual(e.selection_events[-1]['status'],'LATEST_MAP_RECHECK_FAILED')
        self.assertFalse(e.camera_coverage.records)

    def test_current_map_must_accept_and_committed_exits_take_priority(self):
        e,clear=fixture()
        for flag in ('survey_exit','portal'):
            with patch.dict(e.last_plan_info,{flag:True}):
                self.assertIsNone(self.propose(e,clear))
        with patch.object(e,'boundary_trusted',False):
            self.assertIsNone(self.propose(e,clear))
        leg,_,info=self.propose(e,clear)
        e.map.hits[tuple(e.map.world_to_grid([2.1,-1.,.32]))]=1
        e.grid=e.map.query_2d()
        self.assertFalse(e._apply_selection_result(dict(result(e,leg),info=info)))
        self.assertEqual(e.selection_events[-1]['status'],'LATEST_MAP_RECHECK_FAILED')
        self.assertFalse(e.camera_coverage.records)

    def test_occupied_first_goal_replans_without_retiring_hit(self):
        e,_=fixture()
        e.goal_log=[dict(search=e.last_plan_info)]
        e.pose=np.array([-2.,0.,0.])
        e.goal=np.array([-.5,0.,0.])
        e.follower.set_path([tuple(e.pose),tuple(e.goal)])
        e.map.current_pose=(*e.pose,0.)
        r=dict(selection=dict(status='CURRENT_MAP_CONFLICT'),prefetch_anchor=list(e.goal))
        self.assertFalse(e._cancel_blocked_start(r))
        voxel=tuple(e.map.world_to_grid([-.45,0.,.22]))
        e.map.hits[voxel]=1
        self.assertFalse(e._cancel_blocked_start(dict(r,prefetch_anchor=[0.,0.,0.])))
        self.assertTrue(e._cancel_blocked_start(r))
        self.assertIsNone(e.goal)
        self.assertFalse(e.follower.path)
        self.assertEqual(e.map.hits[voxel],1)
        self.assertEqual(e.goal_log[0]['search']['abandoned']['reason'],'occupied_start_goal')
