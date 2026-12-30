"""Post-observation direction and braking checks on synthetic sensed maps."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from exploration import aisle
from exploration.mission_progress import corridor_retrace
from exploration.visual_route import route_candidates
from tests.test_curve import setup
from tests.test_forward_handoffs import result


def turn_fixture():
    e=setup()
    e.cfg['camera_route']='glide'
    e._prefetched_result=None
    e.pose=np.array([0.,0.,math.pi])
    e.history=[[i,-2.+i*.05,0.,0.] for i in range(41)]
    e.history.extend([41+i,.01*math.sin(i),0.,math.pi*(i+1)/135] for i in range(135))
    e.map.current_pose=(*e.pose,0.)
    e.now=100.
    return e,[tuple(e.pose),(-1.8,0.,math.pi)]


class DirectionMemory(unittest.TestCase):
    def test_stationary_yaw_does_not_reset_direction(self):
        e,path=turn_fixture()
        self.assertTrue(corridor_retrace(e,path))
        e.cfg['camera_route']='flow'
        self.assertFalse(corridor_retrace(e,path))

    def test_no_arrival_vector_from_in_place_jitter_or_future_pose(self):
        e,path=turn_fixture()
        e.pose[0]=.5
        self.assertFalse(corridor_retrace(e,path))
        e.pose[0]=0.
        e.history=e.history[41:]
        self.assertFalse(corridor_retrace(e,path))

    def test_preserve_turn_transverse_aisle_and_survey_followup(self):
        e,path=turn_fixture()
        for end in ((0.,0.,0.),(0.,1.5,math.pi/2),(-.5,0.,math.pi)):
            self.assertFalse(corridor_retrace(e,[tuple(e.pose),end]))
        for flag in ('portal','merged_straight','survey_followup'):
            info={'search_space':'forward_corridor',flag:True}
            self.assertFalse(corridor_retrace(e,path,info))

    def test_rank_filter_keeps_the_lower_scored_side_exit(self):
        e,path=turn_fixture()
        candidates=[(10.,1.8,(-1.8,0.),math.pi,1.),(1.,1.6,(0.,1.6),math.pi/2,1.)]
        options=list(route_candidates(e,candidates,np.ones(e.map.shape[:2])))
        self.assertEqual([r[0][-1][:2] for r in options],[(0.,1.6)])

    def test_handoff_rechecks_measured_arrival(self):
        e,path=turn_fixture()
        plan=dict(result(e,path,'prefetch'),info={'search_space':'forward_corridor'})
        self.assertFalse(e._apply_selection_result(plan))
        self.assertEqual(e.selection_events[-1]['status'],'CORRIDOR_RETRACE_REJECTED')
        self.assertFalse(e.camera_coverage.records)


class ExitTiming(unittest.TestCase):
    def test_prefetch_earlier_near_trusted_wall_only(self):
        e=setup()
        e.cfg['camera_route']='glide'
        e.inferred_bounds=(-3.,1.,-3.,3.)
        e._selector=SimpleNamespace(pending=False)
        e._prefetched_result=None
        e.pose[0]=-1.75
        with patch.object(e,'_request_selection') as submit:
            e.boundary_trusted=False
            e._maybe_prefetch()
            submit.assert_not_called()
            e.boundary_trusted=True
            e._maybe_prefetch()
            submit.assert_called_once_with(prefetch=True)
        e._selection_mode='prefetch'
        self.assertTrue(e._open_straight(e.pose))
        e._selector.pending=True
        self.assertFalse(e._open_straight(e.pose))
        e.cfg['camera_route']='flow'
        self.assertTrue(e._open_straight(e.pose))

    def test_short_first_goal_does_not_wait_for_baseline(self):
        e=setup()
        e.cfg['camera_route']='glide'
        e.goal_log=[{}]
        e._selector=SimpleNamespace(pending=False)
        e._prefetched_result=None
        e.start=e.pose.copy()
        with patch.object(e,'_request_selection') as submit:
            e._maybe_prefetch()
            submit.assert_called_once_with(prefetch=True)

    def test_reserve_diagnostics_and_unchanged_goal(self):
        e=setup()
        e.cfg['camera_route']='glide'
        e.pose[0]=-1.11
        path=[(-.35,0.,0.),(-.35,0.,math.pi/2),(-.35,1.5,math.pi/2)]
        for speed,remaining,reserve in ((.5,.76,.85),(.25,.431,.45),(.15,.24,.25)):
            e.last_command[0]=speed
            e.pose[0]=-.35-remaining
            p=dict(result(e,path,'prefetch'),info=dict(earlier_bend_m=.35,original_vertex=list(e.goal)))
            self.assertFalse(aisle.adopt_bend(e,p))
            self.assertEqual(p['bend_check']['reason'],'braking_reserve')
            self.assertAlmostEqual(p['bend_check']['remaining_m'],remaining)
            self.assertAlmostEqual(p['bend_check']['reserve_m'],reserve)
            np.testing.assert_array_equal(e.goal,np.zeros(3))


class ClosingDirection(unittest.TestCase):
    def test_turn_acquires_observations_with_no_translation_and_no_votes(self):
        from exploration import residual_views as views
        e,_=turn_fixture()
        e.now=224.
        e.pose=np.array([-.25,0.,.55])
        with patch.object(views,'gains',return_value=iter([(48,15,5,4)])):
            path,_,info=views.face_home(e)
        self.assertEqual(info['residual_view']['trigger'],'face_home')
        self.assertEqual(path[0][:2],path[1][:2])
        self.assertAlmostEqual(abs(path[1][2]),math.pi)
        self.assertFalse(e.camera_coverage.records)
        e.camera_objective.targets.fill(False)
        self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
        self.assertEqual(e.selection_events[-1]['status'],'RESIDUAL_SWEEP_STALE')

    def test_no_yaw_without_time_gaps_or_clearance(self):
        from exploration import residual_views as views
        e,_=turn_fixture()
        e.pose=np.array([-.25,0.,.55])
        for now,valid,hits in ((224.,False,48),(239.,True,48),(224.,True,0),(160.,True,48)):
            e.now=now
            with patch.object(views,'gains',return_value=iter([(hits,15,5,4)])),patch.object(e,'valid',return_value=valid):
                self.assertIsNone(views.face_home(e))

    def test_will_not_displace_a_committed_exit(self):
        from exploration import residual_views as views
        e,_=turn_fixture()
        e.pose=np.array([-.25,0.,.55])
        e.now=224.
        with patch.object(views,'gains',return_value=iter([(48,15,5,4)])):
            for flag in ('portal','survey_exit','residual_view'):
                with patch.dict(e.last_plan_info,{flag:True}):
                    self.assertIsNone(views.face_home(e))


class SideJunction(unittest.TestCase):
    def test_straight_requires_useful_views_clear_stop_and_pivot(self):
        from exploration import glide
        e=setup()
        e.cfg['camera_route']='glide'
        e.start=np.array([-3.,-4.,0.])
        e.pose=np.array([-.9,0.,0.])
        e.history=[[.1,-1.7,0.,0.],[.6,-1.1,0.,0.]]
        e.now=65.
        e.inferred_bounds=(-5.,3.6,-6.,1.8)
        e.selection_stats={}
        path=[tuple(e.pose),(-.9,0.,-math.pi/2),(-.9,-2.,-math.pi/2)]
        original=path,0.,dict(search_space='forward_corridor',travel_yaw=path[-1][2])
        clear=np.full(e.map.shape[:2],2.)
        with patch('exploration.residual_views.route_gains',return_value=[(65,15,5,4)]*10):
            selected=glide.extend_frontier(e,original,clear)
            self.assertIsNotNone(selected)
            self.assertEqual(len(selected[0]),2)
            self.assertGreater(selected[0][-1][0],e.pose[0])
            self.assertFalse(e.camera_coverage.records)
            with patch('exploration.home_field.pivot_safe',return_value=False):
                self.assertIsNone(glide.extend_frontier(e,original,clear))
            with patch.object(e,'boundary_trusted',False):
                self.assertIsNone(glide.extend_frontier(e,original,clear))
            with patch.dict(original[2],survey_followup=True):
                self.assertIsNone(glide.extend_frontier(e,original,clear))
            e.grid['overhead'].fill(True)
            self.assertIsNone(glide.extend_frontier(e,original,clear))
            e.grid['overhead'].fill(False)
            e.start_region=None
            e.map.free.fill(0)
            e.grid=e.map.query_2d()
            e.plan_free=None
            self.assertIsNone(glide.extend_frontier(e,original,clear))

    def test_first_post_scan_preview_depends_on_distance_not_speed_jump(self):
        e=setup()
        e.cfg['camera_route']='glide'
        e._selector=SimpleNamespace(pending=False)
        e._prefetched_result=None
        e.side_looks=1
        e.last_plan_info['side_observation']={'finished':True}
        e.last_command[0]=.50
        e.pose[0]=-1.45
        with patch.object(e,'_request_selection') as submit:
            e._maybe_prefetch()
            submit.assert_not_called()
            e.pose[0]=-1.24
            e._maybe_prefetch()
            submit.assert_called_once_with(prefetch=True)


class BlockedCorner(unittest.TestCase):
    def test_recent_probe_turn_is_not_selected_again_at_same_location(self):
        e=setup()
        e.cfg.update(camera_route='glide',global_home_field=False)
        e.now=90.
        e.history=[[86.,*e.pose[:2],e.pose[2]-math.pi/4]]
        e._candidate_gain=lambda xy,h:1.
        e.valid=lambda a,b:math.dist(a[:2],b[:2])<1.e-6 and b[2]<a[2]
        self.assertIsNone(e._select_probe())
        e.history[0][1]+=1.
        self.assertIsNotNone(e._select_probe())
        self.assertEqual(e.last_plan_info['probe_action'],'turn')

    def test_only_reduce_pivot_rate_with_full_new_horizon(self):
        for sign in (-1,1):
            e=setup()
            f=e.follower
            f.guard_pivot_rate=True
            f.set_path([(0.,0.,0.),(0.,0.,sign*.17)])
            checks=[]
            def clear(p,q):
                checks.append(q)
                return abs(q[2])<.18
            cmd=f.command((0.,0.,0.),clear)
            self.assertEqual(cmd[:2],(0.,0.))
            self.assertAlmostEqual(cmd[2]*f.horizon,sign*.17)
            self.assertAlmostEqual(checks[0][2],sign*.2*f.horizon)
            self.assertAlmostEqual(checks[1][2],cmd[2]*f.horizon)
            self.assertEqual(f.command((0.,0.,0.),lambda p,q:abs(q[2])<.16),(0.,0.,0.))
            self.assertEqual(f.reason,'unsafe_swept_horizon')
            f.guard_pivot_rate=False
            f.set_path([(0.,0.,0.),(0.,0.,sign*.17)])
            self.assertEqual(f.command((0.,0.,0.),clear),(0.,0.,0.))

    def test_shallow_entry_preserves_verified_stop_and_returns_only_a_prediction(self):
        from exploration import glide
        e=setup()
        e.cfg['camera_route']='glide'
        e.now=45.
        e.inferred_bounds=(-3.,2.6,-3.,3.)
        a=tuple(e.pose)
        leg=[a,(*a[:2],.5),(1.05,.96,.5)]
        proposal=leg,1.,dict(search_space='forward_corridor')
        with patch('exploration.residual_views.route_gains',return_value=[(50,5,2,8)]*4):
            result=glide.shallow_entry(e,proposal)
            self.assertIsNotNone(result)
            path,_,info=result
            self.assertLess(path[-1][2],leg[-1][2])
            self.assertTrue(all(e.valid(x,y) for x,y in zip(path,path[1:])))
            self.assertIn('shallow_entry',info)
            self.assertFalse(e.camera_coverage.records)
            with patch.object(glide,'bypass_reserve',return_value=False):
                self.assertIsNone(glide.shallow_entry(e,proposal))
            with patch('exploration.home_field.pivot_safe',return_value=False):
                self.assertIsNone(glide.shallow_entry(e,proposal))
            with patch.dict(proposal[2],survey_exit=True):
                self.assertIsNone(glide.shallow_entry(e,proposal))
            with patch.object(e,'boundary_trusted',False):
                self.assertIsNone(glide.shallow_entry(e,proposal))
        with patch('exploration.residual_views.route_gains',return_value=[(0,0,0,0)]*4):
            self.assertIsNone(glide.shallow_entry(e,proposal))
