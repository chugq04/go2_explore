"""Planner-level checks use constructed sensor evidence, never the office truth map."""
import json
from pathlib import Path
import unittest
import numpy as np
from .planner import Explorer


def config():
    c=json.loads((Path(__file__).with_name('config.json')).read_text())
    c.update(map_extent_m=4.,max_duration_s=10.,async_selection=False,coverage_period_s=0.)
    return c


class PlannerTests(unittest.TestCase):
    def test_interpolation_never_becomes_coverage(self):
        c=config();c['planning_interpolation_m']=.15
        e=Explorer(c,(0,0,0));e.map.free[35,35,6]=1
        real=e.map.free.copy();e._planning()
        self.assertGreater(np.count_nonzero(e.plan_free),1)
        np.testing.assert_array_equal(e.map.free,real)
        self.assertFalse(e.evidence.confirmed.any())

    def test_unknown_does_not_authorize_motion(self):
        e=Explorer(config(),(0,0,0))
        e.map.current_pose=(0,0,0,0)
        self.assertFalse(e.valid((0,0,0),(.1,0,0)))
        self.assertEqual(e.last_rejection['reason'],'unknown')

    def test_table_top_does_not_block_free_space_below(self):
        e=Explorer(config(),(0,0,0));e.map.free.fill(1);e.map.support_hits.fill(1)
        z=e.map.world_to_grid([0,0,.75])[2];e.map.hits[20:60,20:60,z]=1
        self.assertTrue(e.valid((0,0,0),(.3,0,0)))
        z=e.map.world_to_grid([0,0,.55])[2];e.map.hits[45,40,z]=1
        self.assertFalse(e.valid((0,0,0),(.3,0,0)))

    def test_historical_ground_is_not_a_new_observation(self):
        e=Explorer(config(),(0,0,0));e.map.free.fill(1)
        point=np.array([[.8,0.,0.]])
        e.observe(point,(0,0,.5),(0,0,0),1.)
        cell=tuple(e.map.world_to_grid([.8,0.]))
        self.assertEqual(e.evidence.count[cell],1)
        e.observe(np.empty((0,3)),(.5,0,.5),(.5,0,0),2.)
        e.observe(np.empty((0,3)),(.6,0,.5),(.6,0,0),3.)
        self.assertEqual(e.evidence.count[cell],1)
        self.assertFalse(e.evidence.confirmed[cell])
        self.assertFalse(e.evidence.multiview[cell])

    def test_task_bound_is_not_silently_discovered(self):
        c=config();e=Explorer(c,(0,0,0))
        self.assertFalse(e.cfg['boundary_trusted'])
        self.assertFalse(e.task().any())

    def test_task_outside_map_is_rejected_not_clipped(self):
        c=config();c['task_bounds']=[-100,100,-100,100];c['boundary_trusted']=True
        with self.assertRaises(ValueError):Explorer(c,(0,0,0))

    def test_dead_end_prefers_safe_new_heading_before_reverse(self):
        c=config();e=Explorer(c,(0,0,0))
        e.grid={'supported':np.zeros(e.map.shape[:2],bool),'obstacle':np.zeros(e.map.shape[:2],bool)}
        e._candidate_gain=lambda xy,yaw=None: .2
        # Isolate decision ordering; the real swept collision checker is tested separately.
        e.valid=lambda p,q: abs(q[0])<1e-8 and abs(q[1])<1e-8
        e.now=5.
        self.assertGreater(e._select(),0)
        self.assertGreater(abs(e.goal[2]),.1)
        self.assertEqual(e.goal_log[-1]['fallback'],'turn')

    def test_current_obstacle_does_not_blacklist_every_goal_or_claim_exhaustion(self):
        e=Explorer(config(),(0,0,0));e.map.free.fill(1);e.map.support_hits.fill(1)
        e.map.hits[tuple(e.map.world_to_grid([.1,0,.3]))]=1
        e.grid=e.map.query_2d();e.began=0.
        e.goal=np.array([1.,0.,0.]);e.follower.set_path([(0,0,0),(1,0,0)])
        e.follower.reason='unsafe_swept_horizon'
        self.assertEqual(e.tick(1.),(0.,0.,0.))
        self.assertEqual(e.navigation_hold,'current_pose_map_conflict')
        self.assertEqual(e.failed,[])
        self.assertIsNone(e.goal);self.assertEqual(e.follower.path,[])
        self.assertEqual(e.selection_stats['status'],'CURRENT_MAP_CONFLICT')
        for t in (10.,20.,30.):
            e.cfg['max_duration_s']=100.
            e.coverage.timeout_seconds=100.
            e.tick(t)
        self.assertEqual(e.result.state,'EXPLORING')
        self.assertIn('navigation_hold:current_pose_map_conflict',e.result.reasons)
        self.assertNotIn('unresolved_without_safe_viewpoint',e.result.reasons)

    def test_selection_failure_clears_old_follower_path(self):
        e=Explorer(config(),(0,0,0));e.grid={'supported':np.zeros(e.map.shape[:2],bool),'obstacle':np.zeros(e.map.shape[:2],bool)}
        e.valid=lambda a,b: np.allclose(a,e.pose) and np.allclose(b,e.pose)
        e.follower.set_path([(0,0,0),(1,0,0)])
        self.assertEqual(e._select(),0.)
        self.assertIsNone(e.goal);self.assertEqual(e.follower.path,[])

    def test_endpoint_failures_do_not_consume_all_search_slots(self):
        from unittest.mock import patch
        c=config();c['map_extent_m']=8.
        e=Explorer(c,(0,0,0));e.grid={'supported':np.ones(e.map.shape[:2],bool),'obstacle':np.zeros(e.map.shape[:2],bool)}
        e._candidate_gain=lambda xy,yaw=None:.2
        attempts=[]
        def valid(p,q):
            if np.allclose(p,e.pose) and np.allclose(q,e.pose):return True
            if np.allclose(p,q):
                attempts.append(tuple(q))
                return len(attempts)==12
            return False
        e.valid=valid
        def fake_search(start,goal,*a,**kw):return [tuple(start),tuple(goal)],{'reason':'clear','expanded':1}
        with patch('exploration.planner.astar',side_effect=fake_search):
            self.assertGreater(e._select(),0.)
        self.assertGreater(e.selection_stats['endpoint_checked'],10)
        self.assertEqual(e.selection_stats['astar_attempted'],1)
        self.assertEqual(e.selection_stats['status'],'SELECTED')

    def test_active_view_approach_is_not_no_candidate_when_gain_becomes_zero(self):
        cfg=config();cfg.update(coverage_metric='view_3d',max_duration_s=1000.,coverage_period_s=0.)
        e=Explorer(cfg,(0,0,0));e.map.free.fill(1);e.map.support_hits.fill(3)
        e.map.free_scan_counts.fill(3);e.grid=e.map.query_2d();e.began=0.
        e.goal=np.array([.8,0.,0.]);e.goal_since=0.;e.goal_timeout=200.
        e.follower.set_path([(0,0,0),(.8,0,0)]);e.follower.reason='tracking'
        e._candidate_gain=lambda xy,yaw=None:0.
        for now in (1.,10.,20.,30.,40.):e.tick(now)
        self.assertEqual(e.active_result.state,'EXPLORING')
        self.assertEqual(e.navigation_hold,'executing_verified_view_approach')
        self.assertNotIn('view_unresolved_no_useful_safe_candidate',e.active_result.reasons)

    def test_deep_budget_recovery_uses_the_verified_actual_endpoint(self):
        from unittest.mock import patch
        cfg=config();cfg.update(coverage_metric='view_3d',deep_observation_search=True)
        e=Explorer(cfg,(0,0,0));e.now=100.;e.map.free.fill(1);e.map.support_hits.fill(3)
        e.grid=e.map.query_2d();e._candidate_gain=lambda xy,yaw=None:.20
        def search(start,goal,*args,**kwargs):
            if kwargs.get('max_seconds',0)<1.:return [],dict(reason='search_budget',expanded=2)
            end=(goal[0]+.05,goal[1],goal[2] or 0.)
            return [tuple(start),end],dict(reason='clear',expanded=300)
        with patch('exploration.planner.astar',side_effect=search):
            self.assertGreater(e._select(),0.)
        self.assertEqual(e.selection_stats['status'],'SELECTED_DEEP_SE2')
        np.testing.assert_allclose(e.goal,e.last_plan_info['actual_goal'])
        self.assertAlmostEqual(e.last_plan_info['goal_position_error_m'],.05)
        self.assertNotEqual(list(e.goal),e.last_plan_info['requested_goal'])

    def test_useful_safe_probe_is_preferred_to_long_search_when_enabled(self):
        from unittest.mock import patch
        cfg=config();cfg.update(coverage_metric='view_3d',deep_observation_search=True,prefer_quick_useful_probe=True)
        e=Explorer(cfg,(0,0,0));e.now=100.;e.map.free.fill(1);e.map.support_hits.fill(3)
        e.grid=e.map.query_2d();e._candidate_gain=lambda xy,yaw=None:.20
        with patch('exploration.planner.astar',return_value=([],dict(reason='search_budget',expanded=1))), \
             patch.object(e,'_deep_observation_path',side_effect=AssertionError('deep should not run before a useful safe probe')):
            self.assertGreater(e._select(),0.)
        self.assertEqual(e.selection_stats['status'],'SELECTED_PROBE')
        self.assertEqual(e.last_plan_info['probe_action'],'forward')
        self.assertFalse(e.evidence.confirmed.any())

    def test_view_probes_are_bounded_without_actual_observation_progress(self):
        cfg=config();cfg.update(coverage_metric='view_3d',max_probe_streak=3)
        e=Explorer(cfg,(0,0,0));e.map.free.fill(1);e.map.support_hits.fill(3)
        e.grid=e.map.query_2d();e._candidate_gain=lambda xy,yaw=None:.20
        for _ in range(3):self.assertGreater(e._select_probe(),0.)
        self.assertIsNone(e._select_probe())
        self.assertEqual(e._probe_streak,3)

    def test_observed_overhead_corridor_gets_route_priority_without_faking_gain(self):
        cfg=config();cfg.update(coverage_metric='view_3d',prefer_observed_overhead_corridors=True)
        e=Explorer(cfg,(0,0,0));e.map.free.fill(1);e.map.support_hits.fill(3);e.grid=e.map.query_2d()
        e.grid['overhead'][:]=False;e.grid['overhead'][20,20]=True;e.grid['supported'][20,20]=True
        e._candidate_gain=lambda xy,yaw=None:.01
        # Ranking code is exercised through a real safe selection; no cells are
        # rewritten and overhead is only a score preference.
        before=e.map.hits.copy();e._select()
        np.testing.assert_array_equal(before,e.map.hits)

    def test_confirmed_overlap_cannot_be_masked_even_if_stopped(self):
        from exploration.recovery import StopEvidence
        for profile in ('rectangular','general_slow'):
            cfg=config();cfg.update(body_envelope=profile,yaw_speed_rps=.2,allow_reverse=False)
            e=Explorer(cfg,(0,0,0));e.map.free.fill(1);e.map.support_hits.fill(3);e.began=0.
            source=tuple(e.map.world_to_grid([.30,0.,.10]));e.map.hits[source]=4
            e.grid=e.map.query_2d();e.motion_evidence=StopEvidence(.6,(0.,0.,0.),True,True)
            for stamp in (1.,2.,3.):
                self.assertEqual(e.tick(stamp),(0.,0.,0.))
                self.assertEqual(e.navigation_hold,'current_pose_map_conflict')
                self.assertEqual(e.map.hits[source],4)
                self.assertFalse(e.recovery_events)

    def test_thresholds_are_shared(self):
        c=config();c['candidate_min_gain_m2']=.03;c['no_progress_partial_s']=27
        e=Explorer(c,(0,0,0))
        self.assertEqual(e.coverage.min_gain_m2,.03)
        self.assertEqual(e.coverage.unresolved_seconds,27)

    def test_goal_cannot_leave_explicit_task(self):
        c=config();c['task_bounds']=[-.5,.5,-.5,.5]
        e=Explorer(c,(0,0,0));e.map.free.fill(1);e.map.support_hits.fill(1)
        self.assertFalse(e.valid((0,0,0),(.8,0,0)))


if __name__=='__main__':unittest.main()
