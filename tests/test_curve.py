"""Conservative low-speed handoffs on synthetic measured maps. No scene input."""
import json
import math
from pathlib import Path
import unittest
import numpy as np

from exploration import aisle
from exploration.planner import Explorer
from exploration.curve import guard,arc_pose,candidate,ZERO
from tests.test_forward_handoffs import result
from exploration.search import PathFollower


def setup(sign=1):
    c=json.loads((Path(__file__).resolve().parents[1]/'exploration/office_camera_fast.json').read_text())
    c.update(camera_route='flow',map_extent_m=6.)
    e=Explorer(c,(-.70,0.,0.))
    e.map.free.fill(1)
    e.map.support_hits.fill(3)
    e.grid=e.map.query_2d()
    e.boundary_trusted=True
    e.inferred_bounds=(-3.,2.,-3.,3.)
    e.began=0.
    e.now=1.
    e.goal=np.zeros(3)
    e.follower.set_path([(-2,0,0),(0,0,0)])
    e.last_plan_info={'search_space':'forward_corridor'}
    p=[(0.,0.,0.),(0.,0.,sign*math.pi/2),(0.,sign*2.,sign*math.pi/2)]
    e._prefetched_result=dict(result(e,p,'prefetch'),prefetch_anchor=p[0],info=e.last_plan_info)
    e.corners.slow_since=0.
    return e


class Curves(unittest.TestCase):
    def test_both_directions_and_live_reconnect(self):
        for sign in (-1,1):
            e=setup(sign)
            raw=e.map.envelope.primitives.copy()
            for i in range(86):
                e.now=1.+i*.1
                e.pose=np.array(arc_pose(e.start,.18*sign,i*.1))
                cmd=e.corners.command(e)
                if i<85:
                    self.assertEqual(cmd,(.12,0.,sign*.18))
            self.assertEqual(cmd,(.15,0.,0.))
            self.assertIsNone(e.corners.active)
            self.assertEqual([q['event'] for q in e.corners.events],['enter','exit'])
            self.assertEqual(e._handoff_counts['accepted'],1)
            self.assertEqual(tuple(e.goal[:2]),(0,sign*2.))
            self.assertEqual(tuple(e.follower.path[0]),tuple(e.pose))
            self.assertFalse(e.camera_coverage.records)
            np.testing.assert_array_equal(raw,e.map.envelope.primitives)

    def test_guard_all_heights_support_roof_and_bounds(self):
        for flag in ('unknown','hit','support','roof'):
            e=setup()
            m=e.map
            ijk=tuple(m.world_to_grid([-.14,.42,.3]))
            self.assertTrue(guard(e,e.pose,.18,8.7))
            if flag=='unknown':
                m.free[ijk]=0
            if flag=='hit':
                m.hits[ijk]=1
            if flag=='roof':
                m.hits[ijk[0],ijk[1],21]=1
            if flag=='support':
                m.support_hits.fill(0)
                m._support_cache=None
            e.grid=m.query_2d()
            self.assertFalse(guard(e,e.pose,.18,8.7),flag)
        e=setup()
        e.boundary_trusted=False
        self.assertFalse(guard(e,e.pose,.18,8.7))
        e.boundary_trusted=True
        e.inferred_bounds=(-2.,2.,-2.,.55)
        self.assertFalse(guard(e,e.pose,.18,8.7))

    def test_new_unknown_stops_active_arc_and_discards_preview(self):
        e=setup()
        self.assertEqual(e.corners.command(e),(.12,0.,.18))
        e.now+=.1
        e.map.free[tuple(e.map.world_to_grid([-.14,.42,.4]))]=0
        e.grid=e.map.query_2d()
        self.assertEqual(e.corners.command(e),ZERO)
        self.assertIsNone(e.goal)
        self.assertIsNone(e._prefetched_result)
        self.assertEqual(e.corners.events[-1]['reason'],'sweep_changed')

    def test_stale_and_portal_and_inspections_are_not_corners(self):
        e=setup()
        self.assertIsNotNone(candidate(e))
        e._prefetched_result['epoch']-=1
        self.assertIsNone(candidate(e))
        for mode in ('through_portal','interior_camera_gap','verified_probe'):
            e=setup()
            e._prefetched_result['info']={'search_space':mode}
            self.assertIsNone(candidate(e))
        e=setup()
        e._prefetched_result['path'][-1]=(0.,.95,math.pi/2)
        self.assertIsNone(candidate(e))

    def test_never_turn_from_fast_and_horizon_has_minimum(self):
        e=setup()
        e.corners.slow_since=None
        self.assertEqual(e.corners.command(e),(.15,0.,0.))
        e.now+=.2
        self.assertEqual(e.corners.command(e),(.15,0.,0.))
        self.assertFalse(guard(e,e.pose,.2,1.4))
        self.assertFalse(guard(e,e.pose,.18,math.nan))
        e.map.free[tuple(e.map.world_to_grid([.01,.0,.4]))]=0
        e.grid=e.map.query_2d()
        self.assertFalse(guard(e,e.pose,.18,.05))

    def test_failed_exit_recheck_stops(self):
        e=setup()
        self.assertEqual(e.corners.command(e),(.12,0.,.18))
        e.now+=8.5
        e.pose=np.array(arc_pose(e.start,.18,8.5))
        e.valid=lambda a,b:False
        self.assertEqual(e.corners.command(e),ZERO)
        self.assertEqual(e.corners.events[-1]['reason'],'exit_recheck')
        self.assertIsNone(e.goal)

    def test_short_counterturn_and_late_out_and_back_are_deferred(self):
        e=setup()
        path=[(0.,0.,0.),(0.,0.,1.6),(0.,.4,1.6),(0.,.4,.1)]
        self.assertIsNone(aisle.inspection_cost(e,path,aisle.trail(e)))
        e.history=[[i*.1,i*.1,0.,math.pi] for i in range(45)]
        path=[(0.,0.,0.),(4.,0.,0.),(4.,0.,2.)]
        mem=aisle.trail(e)
        self.assertGreater(aisle.path_stats(path,mem)[1],3.)
        self.assertIsNotNone(aisle.inspection_cost(e,path,mem))
        e.now=200.
        self.assertIsNone(aisle.inspection_cost(e,path,mem))

    def test_committed_approach_and_roof_screen(self):
        e=setup()
        e._physical_pose=e.pose.copy()
        e._prefetch_anchor=e.goal.copy()
        self.assertLess(aisle.trail(e).query([-.3,0.])[0],.1)
        self.assertTrue(aisle.open_leg(e,e.follower.path))
        e.grid['overhead'][tuple(e.map.world_to_grid([-.4,0.]))]=True
        self.assertFalse(aisle.open_leg(e,e.follower.path))

    def test_side_view_needs_a_new_and_verified_exit(self):
        e=setup()
        side=(0.,0.,math.pi/2)
        self.assertTrue(aisle.fresh_exit(e,side))
        e.history=[[0.,0.,1.25,0.]]
        self.assertFalse(aisle.fresh_exit(e,side))
        e.history=[]
        cell=tuple(e.map.world_to_grid([.02,.8,.32]))
        e.grid['overhead'][cell[:2]]=True
        self.assertFalse(aisle.fresh_exit(e,side))
        e.map.free[cell]=0
        e.plan_free=None  # As on a fresh scan.
        e.grid=e.map.query_2d()
        self.assertFalse(aisle.fresh_exit(e,side))
        e.map.free[cell]=1
        e.map.hits[cell]=1
        e.plan_free=None
        e.grid=e.map.query_2d()
        self.assertFalse(aisle.fresh_exit(e,side))
        self.assertFalse(e.camera_coverage.records)

    def test_projected_approach_keeps_the_same_arrival_radius(self):
        f=PathFollower(.5,.2,separate_turns=True,heading_tolerance=.07,turn_threshold=.14)
        f.smooth_approach=True
        f.set_path([(0.,0.,0.),(2.,0.,0.)])
        cmd=lambda y:f.command((1.7,y,0.),lambda a,b:True,cruise_ok=lambda p:True)
        self.assertEqual(cmd(.08),(.15,0.,0.))
        self.assertEqual(cmd(.14)[0],0.)
        self.assertEqual(f.reason,'tracking')

    def test_nearby_point_inside_braking_sweep_does_not_induce_counterturn(self):
        for sign in (-1,1):
            f=PathFollower(.5,.2,horizon=1.12,separate_turns=True,heading_tolerance=.07,turn_threshold=.14)
            f.smooth_approach=f.guard_slow_drift=True
            f.set_path([(0.,0.,0.),(2.,0.,0.)])
            pose=(1.889,sign*.08,0.)
            self.assertEqual(f.command(pose,lambda a,b:True,lambda p:True),(.15,0.,0.))
            self.assertEqual(f.reason,'tracking')
            self.assertEqual(f.command(pose,lambda a,b:b[0]<2.04,lambda p:True),(0.,0.,0.))
            self.assertEqual(f.reason,'unsafe_swept_horizon')
            f.set_path([(0.,0.,0.),(2.,0.,0.)])
            self.assertEqual(f.command((1.889,sign*.095,0.),lambda a,b:True,lambda p:True)[0],0.)
            self.assertEqual(f.command((2.111,sign*.08,0.),lambda a,b:True,lambda p:True),(0.,0.,0.))
            self.assertEqual(f.reason,'path_tracking_deviation')


class LateViewAndReturn(unittest.TestCase):
    def test_trim_only_ahead_and_on_live_clearance(self):
        for mode in ('accept','late','fast','blocked','stale','wrong_line'):
            e=setup()
            e.pose=np.array([-1.15,0.,0.])
            e.last_command=np.array([.15,0.,0.])
            path=[(-.5,0.,0.),(-.5,0.,math.pi/2),(-.5,1.5,math.pi/2)]
            plan=dict(result(e,path,'prefetch'),info=dict(original_vertex=[0.,0.,0.],earlier_bend_m=.50))
            if mode=='late':
                e.pose[0]=-.46
            if mode=='fast':
                e.last_command[0]=.50
            if mode=='blocked':
                e.map.free[tuple(e.map.world_to_grid([-.5,.8,.32]))]=0
                e.grid=e.map.query_2d()
            if mode=='stale':
                plan['epoch']-=1
            if mode=='wrong_line':
                path[0]=(-.50,.05,0.)
            self.assertEqual(aisle.adopt_bend(e,plan),mode=='accept',mode)
            self.assertEqual(tuple(e.goal),(-.5,0.,0.) if mode=='accept' else (0.,0.,0.))
            self.assertEqual(tuple(e.follower.path[-1]),tuple(e.goal))

    def test_deep_search_uses_measured_start(self):
        e=setup()
        e._prefetch_anchor=e.goal.copy()
        self.assertEqual(e._deep_observation_path(e.goal)[1]['reason'],'defer_deep_search_to_arrival')
        e._prefetch_anchor=None
        e.cfg['deep_observation_search']=False
        self.assertEqual(e._deep_observation_path(e.goal)[1]['reason'],'deep_search_not_due')

    def survey(self):
        e=setup()
        e.start=np.array([-2.4,0.,0.])
        e.pose=np.array([1.45,0.,0.])
        e.inferred_bounds=(-2.9,2.2,-2.9,2.9)
        e._prefetched_result=None
        e.now=158.
        e.camera_objective.targets.fill(True)
        e.selection_stats={}
        e.history=[[i/10.,x,0.,0.] for i,x in enumerate(np.arange(-2.4,1.46,.05))]
        return e,np.full(e.map.shape[:2],3.)

    def test_two_views_have_distinct_gain_and_consistent_turns(self):
        from exploration.search import wrap
        e,clear=self.survey()
        first,gain,info=aisle.paired_view(e,clear)
        self.assertGreaterEqual(gain,12)
        self.assertGreaterEqual(info['survey_exit']['extra_targets'],12)
        self.assertTrue(aisle.pair_clear(e,first,info['survey_exit']))
        self.assertTrue(e._apply_selection_result(dict(result(e,first),info=info)))
        e.pose=np.array(first[-1])
        second,gain,info=aisle.paired_view(e,clear)
        self.assertTrue(info['survey_followup'])
        self.assertGreater(wrap(first[1][2]-first[0][2])*wrap(second[1][2]-second[0][2]),0.)
        self.assertFalse(e.camera_coverage.records)
        e.camera_objective.targets.fill(False)
        self.assertIsNone(aisle.paired_view(e,clear))

    def test_lost_exit_cancels_first_leg_and_rechecks(self):
        e,clear=self.survey()
        first,gain,info=aisle.paired_view(e,clear)
        exit=info['survey_exit']
        xy=np.mean([exit['via'],exit['end']],axis=0)
        e.map.free[tuple(e.map.world_to_grid([*xy,.32]))]=0
        e.plan_free=None
        e.grid=e.map.query_2d()
        self.assertTrue(all(e.valid(a,b) for a,b in zip(first,first[1:])))
        self.assertFalse(e._apply_selection_result(dict(result(e,first),info=info)))
        self.assertEqual(e.selection_stats['status'],'SURVEY_EXIT_BLOCKED')
        e.pose=np.array(first[-1])
        e.last_plan_info=info
        self.assertIsNone(aisle.paired_view(e,clear))

    def test_turn_would_run_past_budget(self):
        e=setup()
        e._prefetched_result=None
        e.now=237.
        path=[tuple(e.pose),(*e.pose[:2],math.pi),(-2.,0.,math.pi)]
        candidate=result(e,path)
        candidate['info']=dict(search_space='forward_corridor')
        self.assertFalse(e._apply_selection_result(candidate))
        self.assertEqual(e.selection_stats['status'],'DEFER_UNFINISHABLE_LEG')

    def test_finishing_view_is_a_genuine_camera_proposal_only(self):
        e=setup()
        e.now=225.
        e.pose=np.array([1.,0.,1.7])
        e.camera_objective.targets.fill(True)
        e.selection_stats={}
        e.history=[[0.,*e.start],[225.,*e.pose]]
        proposal=aisle.finishing_view(e)
        self.assertIsNotNone(proposal)
        path,gain,info=proposal
        self.assertGreater(gain,0.)
        self.assertLess(info['estimated_s'],16.)
        self.assertFalse(e.camera_coverage.records)
        self.assertTrue(all(e.valid(a,b) for a,b in zip(path,path[1:])))
        e.camera_objective.targets.fill(False)
        self.assertIsNone(aisle.finishing_view(e))
        e.now=239.
        self.assertIsNone(aisle.finishing_view(e))

    def test_actual_occupied_cell_and_same_home_tolerance(self):
        from exploration.return_route import plan_return
        e=setup()
        e.pose=np.array([1.,0.,math.pi])
        e.map.current_pose=(*e.pose,0.)
        cell=tuple(e.map.world_to_grid(e.start[:2]+[.025,.225]))+(5,)
        e.map.hits[cell]=1
        e.grid=e.map.query_2d()
        self.assertFalse(e.valid(e.start,e.start))
        path,info=plan_return(e,3.)
        self.assertEqual(info['method'],'offset_home_approach')
        self.assertLessEqual(math.dist(path[-1][:2],e.start[:2]),.12)
        self.assertTrue(all(e.valid(a,b) for a,b in zip(path,path[1:])))
        self.assertEqual(e.map.hits[cell],1)
        # Block the entire return interval without changing the home pose.
        ix=e.map.world_to_grid([.32,.0])[0]
        e.map.free[ix,:,:]=0
        e.plan_free=None  # A new observed scan invalidates the planning cache.
        self.assertFalse(plan_return(e,3.)[0])

    def test_offset_requires_braking_space_beyond_endpoint(self):
        from exploration.return_route import plan_return
        e=setup()
        e.pose=np.array([1.,0.,math.pi])
        # Block the exact origin and everything beyond the finish disk.
        e.valid=lambda a,b:all(.03<math.dist(p[:2],e.start[:2]) and p[0]>e.start[0]-.04 for p in (a,b))
        self.assertFalse(plan_return(e,2.)[0])

    def test_remeasurement_does_not_remove_or_cross_the_hit(self):
        e=setup()
        e.pose=np.array([1.55,0.,math.pi])
        e.now=190.
        e.history=[[0.,*e.start],[190.,*e.pose]]
        e.selection_stats={}
        self.assertIsNone(aisle.inspect_home(e))
        cell=tuple(e.map.world_to_grid([*e.start[:2],.075]))
        e.map.hits[cell]=1
        e.grid=e.map.query_2d()
        path,gain,info=aisle.inspect_home(e)
        self.assertEqual(tuple(info['voxel']),cell)
        self.assertTrue(all(e.valid(a,b) for a,b in zip(path,path[1:])))
        self.assertGreater(math.dist(path[-1][:2],e.start[:2]),1.)
        self.assertEqual(e.map.hits[cell],1)
        self.assertFalse(e.camera_coverage.records)
        e.last_home_inspection=e.now-4.
        self.assertIsNone(aisle.inspect_home(e))
        # The worker must not execute an obsolete observation request.
        e.map.hits[cell]=0
        self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
        self.assertEqual(e.selection_stats['status'],'HOME_REOBSERVATION_STALE')
