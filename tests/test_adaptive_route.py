"""Sensor-map fixtures for generic survey selection, with no MJCF inputs."""
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi

from exploration import adaptive_route as route, aisle
from exploration.async_select import snapshot
from exploration.planner import Explorer
from exploration.search import wrap
from tests.test_forward_handoffs import forward, result


def fixture(yaw=0., extent=8.):
    config=json.loads((Path(__file__).parents[1]/'exploration/office_camera_fast.json').read_text())
    config.update(camera_route='adaptive', async_selection=False, map_extent_m=extent,
                  known_start_region=None, prefer_observed_overhead_corridors=False)
    e=Explorer(config,(0.,0.,yaw))
    e.map.free.fill(1)
    e.map.support_hits.fill(3)
    e.map.current_pose=(*e.pose,0.)
    e.grid=e.map.query_2d()
    e.boundary_trusted=True
    e.inferred_bounds=(-extent/2,extent/2,-extent/2,extent/2)
    e.camera_objective.targets[:,:,0]=True
    e.began=0.
    e.now=45.
    e.history=[[e.now,*e.pose]]
    return e


def choose(e):
    clear=ndi.distance_transform_edt(~e.grid['obstacle'])*e.map.resolution
    return route.propose(e,clear)


class ObservationExitTests(unittest.TestCase):
    def test_reconsider_walk_on_measured_dwell_only(self):
        e,clear=self.scene()
        e.last_plan_info={}
        self.assertIsNone(route.observation_exit(e,clear,None))
        e.history=[[e.now-i/10.,*e.pose] for i in range(75,-1,-1)]
        self.assertAlmostEqual(route.recent_dwell(e),7.5)
        path,_,info=route.observation_exit(e,clear,None)
        self.assertGreater(info['observation_exit']['dwell_s'],6.)
        self.assertTrue(forward(path))
        self.assertEqual(route.recent_dwell(snapshot(e,e.pose)),0.)
        del e.history[-12:-3]
        self.assertLess(route.recent_dwell(e),1.)
        self.assertIsNone(route.observation_exit(e,clear,None))

    def scene(self,yaw=.47):
        e=fixture(yaw)
        e.cfg['local_navigation']=True
        e.start=np.array([-1.7,-.6,0.])
        e.last_plan_info=dict(lateral=dict(result='reached'))
        clear=ndi.distance_transform_edt(~e.grid['obstacle'])*e.map.resolution
        return e,clear

    def test_measured_dwell_allows_new_observations_on_a_known_lane(self):
        for sign in (-1,1):
            e,_=self.scene(0.)
            # Arrive along a known lane, then look across it. Both directions
            # are mirrored in robot coordinates, with no world-frame hints.
            e.history=[[e.now-8.-i/10.,0.,sign*i*.02,-sign*math.pi/2]
                       for i in range(140,0,-1)]
            e.history.extend([e.now-i/10.,*e.pose] for i in range(80,-1,-1))
            self.assertIsNone(route.revisit_exit(snapshot(e,e.pose),None))
            path,gain,info=route.revisit_exit(e,None)
            self.assertGreater(sign*path[-1][1],.55)
            self.assertGreaterEqual(info['observation_exit']['motion_targets'],8)
            self.assertGreater(info['observation_exit']['overlap_m'],0)
            self.assertGreater(gain,0)
            self.assertTrue(forward(path))
            self.assertTrue(e._apply_selection_result(dict(result(e,path),info=info)))
            self.assertIsNone(route.revisit_exit(e,None))
            self.assertFalse(e.camera_coverage.records)

    def test_lane_revisit_respects_dwell_traffic_votes_and_escape(self):
        e,_=self.scene(0.)
        e.history=[[e.now-8.-i/10.,i*.03,0.,math.pi] for i in range(100,0,-1)]
        self.assertIsNone(route.revisit_exit(e,None))
        e.history.extend([e.now-i/10.,*e.pose] for i in range(80,-1,-1))
        with patch.object(e,'_moving_until',e.now+1.,create=True):
            self.assertIsNone(route.revisit_exit(e,None))
        with patch('exploration.local_route.reserve',return_value=False):
            self.assertIsNone(route.revisit_exit(e,None))
        path,_,info=route.revisit_exit(e,None)
        e.camera_objective.targets.fill(False)
        self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
        self.assertIsNone(route.revisit_exit(e,None))
        self.assertFalse(e.camera_coverage.records)

    def test_pivot_preview_never_commits_future_rotation(self):
        e,clear=self.scene(-2.81)
        a=tuple(e.pose)
        sweep=([a,(*a[:2],wrap(a[2]-2.96))],80.,
               dict(residual_view={'trigger':'no_fresh_leg'}))
        path,gain,info=route.move_pivot(e,clear,sweep)
        self.assertTrue(info['pivot_preview'])
        self.assertTrue(forward(path))
        self.assertGreater(math.dist(path[-1][:2],a[:2]),1.)
        self.assertGreater(gain,0)
        self.assertTrue(e._apply_selection_result(dict(result(e,path),info=info)))
        self.assertAlmostEqual(e.goal[2],info['travel_yaw'])
        self.assertFalse(e.camera_coverage.records)
        self.assertIsNone(e.active_result)
        self.assertIs(route.move_pivot(e,clear,sweep),sweep)

    def test_pivot_preview_must_revalidate_and_preserve_observation_fallback(self):
        e,clear=self.scene()
        a=tuple(e.pose)
        sweep=([a,(*a[:2],wrap(a[2]+2.96))],80.,
               dict(residual_view={'trigger':'no_fresh_leg'}))
        path,gain,info=route.move_pivot(e,clear,sweep)
        with patch.object(route,'pivot_preview',return_value=False):
            self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
            self.assertEqual(e.selection_stats['status'],'PIVOT_APPROACH_STALE')
        self.assertIsNone(e.goal)
        e.camera_objective.targets.fill(False)
        self.assertFalse(route.preview_still_useful(e,path,info['pivot_preview']))
        e.grid['supported'].fill(False)
        self.assertIs(route.move_pivot(e,clear,sweep),sweep)
        self.assertFalse(e.camera_coverage.records)

    def test_moving_view_needs_translation_gain_and_fresh_evidence(self):
        from exploration.local_route import reserve
        for yaw in (.47,-2.81):
            e,clear=self.scene(yaw)
            state=snapshot(e)
            path,gain,info=route.observation_exit(state,clear,None)
            self.assertTrue(forward(path))
            self.assertTrue(reserve(e,path))
            self.assertTrue(route.reserve(e,path))
            self.assertGreaterEqual(info['observation_exit']['motion_targets'],8)
            self.assertTrue(route.exit_still_useful(e,path))
            e.camera_objective.targets.fill(False)
            self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
            self.assertEqual(e.selection_stats['status'],'OBSERVATION_EXIT_STALE')
            self.assertIsNone(e.goal)
            self.assertIsNone(e.active_result)
            self.assertFalse(e.camera_coverage.records)

    def test_pivot_alone_does_not_qualify_a_walk(self):
        e,clear=self.scene()
        def counts(explorer,a,routes):
            return [(80,20,0,2)]*len(routes)
        with patch('exploration.residual_views.route_gains',side_effect=counts):
            self.assertIsNone(route.observation_exit(e,clear,None))

    def test_no_motion_without_a_reserved_stop_and_return(self):
        e,clear=self.scene()
        with patch('exploration.local_route.reserve',return_value=False) as verify:
            self.assertIsNone(route.observation_exit(e,clear,None))
            self.assertTrue(verify.called)
        path,gain,info=route.observation_exit(e,clear,None)
        with patch('exploration.local_route.reserve',return_value=False):
            self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
        self.assertIsNone(e.goal)
        self.assertEqual(e.selection_stats['status'],'LOCAL_RESERVE_LOST')

    def test_unknown_roof_and_moving_obstacles_preserve_fallback(self):
        e,clear=self.scene()
        from exploration.residual_views import offer
        sweep=offer(e,'no_fresh_leg')
        self.assertIsNotNone(sweep)
        e._moving_until=e.now+.8
        self.assertIs(route.observation_exit(e,clear,sweep),sweep)
        e._moving_until=e.now
        e.grid['overhead'].fill(True)
        self.assertIs(route.observation_exit(e,clear,sweep),sweep)
        e.grid['overhead'].fill(False)
        e.map.free.fill(0)
        e.grid=e.map.query_2d()
        self.assertIs(route.observation_exit(e,clear,sweep),sweep)
        self.assertFalse(e.camera_coverage.records)


class AdaptiveTests(unittest.TestCase):
    def test_finish_ranks_another_view_before_submitting_a_rejected_uturn(self):
        from exploration.mission_progress import corridor_retrace
        for yaw in (.7,-2.6):
            e=fixture(yaw)
            e.cfg['local_navigation']=True
            e.now=214.
            e.camera_objective.targets.fill(True)
            e.history=[[200+i,d*math.cos(yaw),d*math.sin(yaw),yaw]
                       for i,d in enumerate(np.linspace(0.,1.2,13))]
            e.pose=np.array(e.history[-1][1:])
            e.map.current_pose=(*e.pose,0.)
            with patch.dict(e.cfg,penalize_retrace=False):
                old,_,old_info=aisle.finishing_view(e)
            self.assertTrue(corridor_retrace(e,old,old_info))
            path,gain,info=aisle.finishing_view(e)
            self.assertGreater(e.selection_stats['finishing_retraces'],0)
            self.assertGreater(gain,0)
            self.assertFalse(corridor_retrace(e,path,info))
            self.assertFalse(e._apply_selection_result(dict(result(e,old),info=old_info)))
            self.assertEqual(e.selection_stats['status'],'CORRIDOR_RETRACE_REJECTED')
            self.assertIsNone(e.goal)
            self.assertIsNone(e.active_result)
            self.assertFalse(e.camera_coverage.records)

    def test_refine_between_rays_before_reversal(self):
        for yaw,sign in ((.4,1),(-2.96,-1)):
            e=fixture(yaw)
            e.cfg['local_navigation']=True
            opening=wrap(yaw+sign*math.radians(10))
            check=e.valid
            def passage(a,b):
                # Only translations on the oblique axis or the reverse
                # coarse axis are possible in this synthetic corridor.
                axis=min(abs(math.sin(b[2]-opening)),abs(math.sin(b[2]-yaw)))
                if math.dist(a[:2],b[:2])>.01 and (axis>.01 or
                        (math.dist(a[:2],e.pose[:2])<.01 and abs(wrap(b[2]-yaw))<.01)):
                    return False
                return check(a,b)
            with patch.object(e,'valid',side_effect=passage):
                path,gain,info=choose(e)
                self.assertTrue(info['refined_heading'])
                self.assertAlmostEqual(wrap(path[-1][2]-opening),0.)
                self.assertGreater(gain,0.)
                self.assertTrue(route.reserve(e,path))
                self.assertTrue(forward(path))
            self.assertFalse(e.camera_coverage.records)

    def test_refine_requires_gain_and_safe_travel(self):
        for why in ('unknown','unsupported','no_gain'):
            e=fixture()
            e.cfg['local_navigation']=True
            if why=='unknown':
                e.map.free.fill(0)
            elif why=='unsupported':
                e.map.support_hits.fill(0)
                e.map._support_cache=None
            else:
                e.camera_objective.targets.fill(False)
            e.grid=e.map.query_2d()
            self.assertIsNone(choose(e),why)
            self.assertFalse(e.selection_stats['refine_selected'])
            self.assertFalse(e.camera_coverage.records)

    def bend_case(self,yaw,sign,blocked=False):
        e=fixture(yaw)
        e.cfg['local_navigation']=True
        short=wrap(yaw-sign*math.pi/2)
        opening=wrap(yaw+sign*math.radians(85.))
        def candidates(worker,angles,*args):
            return [(1.,d,(d*math.cos(a),d*math.sin(a)),a,1.)
                    for a,d in ((short,.8),(opening,2.6))
                    if any(abs(wrap(a-b))<1.e-8 for b in angles)]
        original=e.valid
        def check(a,b):
            if (blocked and math.dist(a[:2],b[:2])>2.
                    and abs(wrap(a[2]-opening-math.pi))<1.e-7):
                return False
            return original(a,b)
        stats=e.selection_stats
        with patch.object(route,'_candidates',side_effect=candidates),patch.object(e,'valid',side_effect=check):
            path,gain,info=choose(e)
            self.assertTrue(route.reserve(e,path))
            self.assertTrue(forward(path))
        self.assertIs(e.selection_stats,stats)
        self.assertEqual(info['short_bend']['candidates'],1)
        self.assertEqual(info['short_bend']['selected'],not blocked)
        self.assertAlmostEqual(wrap(path[-1][2]-(short if blocked else opening)),0.)
        self.assertGreater(gain,0.)
        self.assertIsNone(e.goal)
        self.assertFalse(e.camera_coverage.records)

    def test_short_bend_compares_both_sides_after_rotation(self):
        for yaw,sign in ((2.9,1),(-2.9,-1)):
            self.bend_case(yaw,sign)

    def test_short_bend_kept_if_alternate_return_is_blocked(self):
        self.bend_case(.2,1,True)

    def test_prefetched_reversal_waits_for_current_measurements(self):
        e=fixture(2.9)
        e.cfg['local_navigation']=True
        path=[tuple(e.pose),(*e.pose[:2],wrap(e.pose[2]+2.6))]
        info=dict(search_space='residual_camera_sweep',residual_view=dict(trigger='no_fresh_leg'))
        e._prefetched_result=dict(result(e,path,'prefetch'),info=info)
        self.assertFalse(e._consume_prefetch())
        self.assertIsNone(e._prefetched_result)
        self.assertIsNone(e.goal)
        self.assertEqual(e.selection_events[-1]['status'],'RECHECK_FORWARD_AT_ARRIVAL')
        self.assertEqual(e.selection_events[-1]['residual_trigger'],'no_fresh_leg')
        # A new search can still authorize the exact same useful sweep.
        with patch('exploration.residual_views.fresh',return_value=True):
            self.assertTrue(e._apply_selection_result(dict(result(e,path),info=info)))
        self.assertFalse(e.camera_coverage.records)

    def test_no_row_dependency_or_votes_in_worker(self):
        e=fixture(.03871233,10.)
        original=e.camera_objective.targets.copy()
        s=snapshot(e)
        with patch('exploration.row_route.propose',side_effect=AssertionError), \
                patch('exploration.planner.choose_sweep',side_effect=AssertionError):
            self.assertGreater(s._select(),0.)
        self.assertEqual(s.selection_stats['adaptive_headings'],24)
        self.assertEqual(s.selection_stats['status'],'SELECTED_ADAPTIVE_ROUTE')
        self.assertTrue(s.last_plan_info['adaptive'])
        self.assertEqual(len(s.follower.path),2)
        self.assertEqual(s.goal[2],e.pose[2])
        self.assertTrue(forward(s.follower.path))
        self.assertTrue(aisle.pair_clear(s,s.follower.path,s.last_plan_info['exit_prediction']))
        self.assertFalse(s.camera_coverage.records)
        self.assertEqual(e.camera_coverage.frames,0)
        np.testing.assert_array_equal(e.camera_objective.targets,original)
        self.assertIsNone(e.active_result)

    def test_rotated_oblique_passage_and_mirror(self):
        for yaw in (.39,-.81,2.78):
            for sign in (-1,1):
                with self.subTest(yaw=yaw,sign=sign):
                    e=fixture(yaw)
                    # Synthetic free sector with one opening at +/-60 deg.
                    angle=yaw+sign*math.pi/3
                    xy=e.map.grid_to_world(np.indices(e.grid['overhead'].shape).transpose(1,2,0))
                    lateral=xy@[-math.sin(angle),math.cos(angle)]
                    forward_m=xy@[math.cos(angle),math.sin(angle)]
                    e.grid['overhead']=(np.linalg.norm(xy,axis=-1)>.55)&(
                        (abs(lateral)>.17)|(forward_m<0.))
                    path,_,info=choose(e)
                    self.assertAlmostEqual(wrap(info['travel_yaw']-angle),0.,places=7)
                    self.assertEqual(len(path),3)
                    self.assertTrue(aisle.open_leg(e,path))
                    self.assertTrue(route.reserve(e,path))
                    self.assertTrue(forward(path))

    def test_zero_one_or_many_obstacles(self):
        for count in (0,1,4):
            e=fixture()
            for x,y in [(1.5,0.),(-1.,1.),(-1.,-1.),(2.,-1.)][:count]:
                i,j=e.map.world_to_grid((x,y))
                e.map.hits[i-4:i+4,j-4:j+4,:]=1
            e.grid=e.map.query_2d()
            path,_,info=choose(e)
            self.assertTrue(info['adaptive'])
            self.assertTrue(all(e.valid(a,b) for a,b in zip(path,path[1:])))
            self.assertTrue(route.reserve(e,path))
            if count:
                self.assertGreater(abs(info['travel_yaw']),.2)

    def test_unknown_and_missing_support_and_roof_refuse(self):
        for reason in ('unknown','no_support','roof'):
            e=fixture()
            if reason=='unknown':
                e.map.free.fill(0)
            elif reason=='no_support':
                e.map.support_hits.fill(0)
                e.map._support_cache=None
            else:
                e.grid['overhead'].fill(True)
            if reason!='roof':
                e.grid=e.map.query_2d()
            self.assertIsNone(choose(e),reason)
            self.assertFalse(e.camera_coverage.records)

    def test_no_gain_or_completed_targets(self):
        e=fixture()
        e.camera_objective.targets.fill(False)
        self.assertIsNone(choose(e))
        e.camera_objective.add_geometry(np.asarray([[1.01,.01,0.]]))
        self.assertGreater(route._floor_deficit(e).max(),0.)
        e.camera_coverage.floor_records[(10,0,0)]=3
        self.assertEqual(route._floor_deficit(e).max(),0.)
        self.assertIsNone(choose(e))

    def test_lost_braking_or_turnaround_is_not_committed(self):
        e=fixture()
        p=[tuple(e.pose),(1.5,0.,0.)]
        self.assertTrue(route.reserve(e,p))
        current=e.valid
        for test in ('brake','pivot','return'):
            def valid(a,b):
                if test=='brake' and b[0]>1.6:return False
                if test=='pivot' and b[0]>1.4 and abs(wrap(a[2]-b[2]))>1.:return False
                if test=='return' and a[0]>1.4 and b[0]<.01:return False
                return current(a,b)
            with patch.object(e,'valid',side_effect=valid):
                self.assertFalse(route.reserve(e,p))
                req=dict(result(e,p),info=dict(adaptive=True,search_space='forward_corridor'))
                self.assertFalse(e._apply_selection_result(req))
                self.assertEqual(e.selection_stats['status'],'ADAPTIVE_RESERVE_LOST')
                self.assertIsNone(e.goal)

    def test_live_occupied_or_roof_never_authorized(self):
        for roof in (True,False):
            e=fixture()
            path,_,info=choose(e)
            i,j,k=e.map.world_to_grid([*np.multiply(path[-1][:2],.55),.30])
            if roof:
                e.grid['overhead'][i,j]=True
            else:
                e.map.hits[i,j,k]=1
            self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
            self.assertIsNone(e.goal)
            self.assertEqual(e.selection_stats['status'],'UNCOMMITTED_ROOF_APPROACH'
                             if roof else 'LATEST_MAP_RECHECK_FAILED')

    def test_preview_preserves_physical_pose_and_discounts_prefix(self):
        e=fixture()
        e.goal=np.asarray((1.50,0.,0.))
        e.follower.set_path([tuple(e.pose),tuple(e.goal)])
        s=snapshot(e,e.goal)
        self.assertLess(route._novelty(s)[tuple(s.map.world_to_grid([.9,0.]))],.1)
        np.testing.assert_array_equal(s._physical_pose,e.pose)
        with patch('exploration.visual_route.predict',side_effect=lambda _,p,stride:[{(12,0,-1)}]*len(p)):
            self.assertIsNone(choose(s))
        s.map.free.fill(0)
        self.assertFalse(s.valid(s.pose,s.pose))
        self.assertFalse(e.camera_coverage.records)

    def test_no_time_for_outward_expansion(self):
        e=fixture()
        e.now=238.
        self.assertIsNone(choose(e))
        self.assertIsNone(e.active_result)

    def test_initial_observation_follows_evidence_in_both_directions(self):
        for sign in (-1,1):
            e=fixture()
            e.boundary_trusted=False
            e.camera_objective.targets.fill(False)
            xy=e.map.grid_to_world(np.indices(e.map.shape[:2]).transpose(1,2,0))
            e.grid['supported']=xy[:,:,1]*sign>.4
            path,n,info=route.initial_view(e,None)
            self.assertEqual(n,0.)
            self.assertGreater(info['sector_support_m2'],0.)
            self.assertEqual(path[0][:2],path[1][:2])
            self.assertGreater(sign*path[1][2],0.)
            self.assertFalse(e.camera_coverage.records)
            e.last_plan_info=info
            self.assertIsNone(route.initial_view(e,None))

    def test_initial_view_refused_for_blocked_pivot_or_stale_preview(self):
        e=fixture()
        e.boundary_trusted=False
        self.assertIsNotNone(route.initial_view(e,None))
        with patch.object(e,'valid',return_value=False):
            self.assertIsNone(route.initial_view(e,None))
        self.assertIsNone(route.initial_view(snapshot(e,e.pose),None))
        e.selection_stats['adaptive_feasible']=2
        self.assertIsNone(route.initial_view(e,None))

    def test_collinear_handoff_uses_unrounded_yaw(self):
        e=fixture(.05872345678)
        u=np.array([math.cos(e.pose[2]),math.sin(e.pose[2])])
        first=(*(-u),e.pose[2])
        a=tuple(e.pose)
        b=(*u,route.headings(e.pose[2])[0])
        e.follower.set_path([first,a])
        e.goal=e.pose.copy()
        e.last_plan_info=dict(search_space='forward_corridor')
        r=dict(result(e,[a,b],'prefetch'),info=dict(e.last_plan_info,adaptive=True))
        self.assertTrue(e._extend_straight(r))
        self.assertEqual(len(e.follower.path),2)
        self.assertTrue(e.last_plan_info['merged_straight'])

    def test_distinct_policies_and_controller_guards(self):
        e=fixture()
        self.assertTrue(e.follower.guard_slow_drift and e.follower.guard_pivot_rate)
        self.assertIsNotNone(e.corners)
        self.assertTrue(aisle.enabled(e))
        with self.assertRaises(ValueError):
            Explorer(dict(e.cfg,row_sweeps=True),e.pose)


if __name__=='__main__':
    unittest.main()
