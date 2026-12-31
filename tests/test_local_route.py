import unittest
from unittest.mock import patch
import numpy as np
from exploration.async_select import snapshot
from exploration.local_route import reconnect, regularize, reserve, reserved_approach, schedule, worker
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


class CorridorGuard(unittest.TestCase):
    def test_actual_heading_and_full_speed_dependent_tail(self):
        from exploration.local_route import guard_corridor
        for v,d in ((.15,.168),(.25,.3),(.5,.8)):
            e=sample()
            e.pose[2]=.11
            e.last_plan_info.update(adaptive=True)
            cmd=(v,0.,0.)
            self.assertEqual(guard_corridor(e,cmd),cmd)
            with patch('exploration.local_route.bypass_reserve',return_value=False):
                self.assertEqual(guard_corridor(e,cmd),(0.,0.,0.))
            record=e.local_repairs[-1]
            self.assertEqual(record['reason'],'tracking_margin_lost')
            np.testing.assert_allclose(record['pivot'],[d*np.cos(.11),d*np.sin(.11),.11])
            self.assertFalse(schedule(e))
            self.assertEqual(e.follower.reason,'unsafe_swept_horizon')

    def test_no_escape_without_return_or_across_a_moving_obstacle(self):
        from exploration.local_route import guard_corridor
        for reason in ('clear','reverse','movement','short'):
            e=sample()
            e.last_plan_info.update(adaptive=True)
            if reason=='movement':e._moving_until=e.now+1.
            if reason=='short':e.follower.path[-1]=(.25,0.,0.)
            cmd=(.15,0.,0.)
            with patch('exploration.local_route.clear_pivot_disk',side_effect=lambda e,q:q[0]>.4), \
                 patch('exploration.local_route.pivot_safe',return_value=False), \
                 patch.object(e,'valid',side_effect=lambda a,b:reason!='reverse' or b[0]>=a[0]):
                output=guard_corridor(e,cmd)
            if reason=='clear':
                self.assertEqual(output,cmd)
                self.assertEqual(e.last_plan_info['corridor_escape_checks'],1)
            else:
                self.assertEqual(output,(0.,0.,0.))
                self.assertEqual(e.local_repairs[-1]['reason'],'corridor_turn_unverified')

    def test_turns_side_steps_and_portals_have_separate_guards(self):
        from exploration.local_route import guard_corridor
        e=sample()
        e.last_plan_info.update(adaptive=True)
        with patch('exploration.local_route.bypass_reserve',side_effect=AssertionError):
            for cmd in ((.12,0.,.18),(0.,.15,0.),(0.,0.,0.)):
                self.assertEqual(guard_corridor(e,cmd),cmd)
            e.last_plan_info['portal']=True
            self.assertEqual(guard_corridor(e,(.15,0.,0.)),(.15,0.,0.))


class FallbackTests(unittest.TestCase):
    def test_prefetch_cannot_outlive_its_return_budget(self):
        e=sample()
        e._clear_active_path()
        e.start=np.array([-2.5,0.,0.])
        info=dict(search_space='verified_probe',probe_action='forward')
        path=reserved_approach(e,[(0.,0.,0.),(.3,0.,0.)],info)
        self.assertNotIn('home_link',info)
        e.now=230.
        self.assertFalse(e._apply_selection_result(dict(result(e,path,'prefetch'),info=info)))
        self.assertEqual(e.selection_stats['status'],'RECHECK_HOME_LINK_AT_ARRIVAL')
        self.assertIsNone(e.goal)

    def test_late_fallback_retains_full_home_link_and_rechecks_live_occupancy(self):
        e=sample()
        e._clear_active_path()
        e.start=np.array([-2.5,0.,0.])
        e.now=232.
        worker=snapshot(e)
        info=dict(search_space='verified_probe',probe_action='forward')
        path=reserved_approach(worker,[(0.,0.,0.),(.30,0.,0.)],info)
        self.assertTrue(path)
        self.assertEqual(info['home_link']['method'],'direct_forward')
        np.testing.assert_allclose(worker.pose,e.pose)
        np.testing.assert_allclose(info['home_link']['path'][-1][:2],e.start[:2])
        # The observation and local turnaround remain clear, but a distant
        # point on the return connection has become occupied.
        e.map.hits[tuple(e.map.world_to_grid([-1.6,0.,.25]))]=1
        e.grid=e.map.query_2d()
        self.assertTrue(reserve(e,path))
        self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
        self.assertEqual(e.selection_stats['status'],'HOME_LINK_LOST')
        self.assertIsNone(e.goal)
        self.assertFalse(e.camera_coverage.records)

    def test_future_pose_is_never_used_as_known_volume_or_as_home_evidence(self):
        from exploration.local_route import late_home_link
        e=sample()
        e.now=230.
        worker=snapshot(e,np.array([1.,0.,0.]))
        worker.selection_stats={}
        goal=(2.,0.,0.)
        def no_path(trial,max_wall_s):
            np.testing.assert_allclose(trial.pose,goal)
            np.testing.assert_allclose(trial._physical_pose,e.pose)
            self.assertLessEqual(max_wall_s,1.1)
            return [],dict(reason='search_budget')
        with patch('exploration.return_route.plan_return',side_effect=no_path) as planned:
            self.assertFalse(late_home_link(worker,goal,{}))
            worker.selection_stats['home_link_wall_s']=1.1
            self.assertFalse(late_home_link(worker,goal,{}))
            worker.now=40.
            self.assertTrue(late_home_link(worker,goal,{}))
            planned.assert_called_once()
        self.assertEqual(worker.selection_stats['home_link_rejections'],2)
        np.testing.assert_allclose(worker.pose,[1.,0.,0.])
        self.assertFalse(e.camera_coverage.records)

    def test_late_detour_filtered_in_worker_without_banning_homeward_view(self):
        e=sample()
        e.now=e.cfg['exploration_time_limit_s']-10.
        e.start=np.array([-.9,0.,0.])
        worker=snapshot(e)
        out=[tuple(e.pose),(.5,0.,0.)]
        back=[tuple(e.pose),(0.,0.,np.pi),(-.5,0.,np.pi)]
        self.assertFalse(reserved_approach(worker,out,{}))
        self.assertEqual(worker.selection_stats['home_detours_filtered'],1)
        self.assertEqual(reserved_approach(worker,back,{}),back)
        self.assertFalse(e.failed)
        worker.now-=40.
        self.assertEqual(reserved_approach(worker,out,{}),out)

    def test_merge_lattice_steps_preserves_turn_and_endpoint(self):
        e=sample()
        path=[(.1*i,0.,0.) for i in range(6)]+[(.5,.1*i,np.pi/2) for i in range(6)]
        info={}
        checked=reserved_approach(e,path,info)
        self.assertEqual(checked,[path[0],path[5],path[6],path[-1]])
        self.assertTrue(info['fallback_reserve'])
        self.assertEqual(info['joined_steps'],8)
        self.assertTrue(reserve(e,checked))
        self.assertFalse(e.camera_coverage.records)

    def test_no_shortcut_over_reverse_or_short_unreserved_leg(self):
        e=sample()
        for bad in ((.2,0.,0.),(.4,.1,0.),(.4,0.,.5)):
            info={}
            self.assertFalse(reserved_approach(e,[(0.,0.,0.),(.3,0.,0.),bad,(.9,0.,0.)],info))
            self.assertNotIn('fallback_reserve',info)
        self.assertEqual(e.selection_stats['reserve_rejections'],3)

    def test_lost_braking_tail_at_handoff_is_a_stop(self):
        e=sample()
        e._clear_active_path()
        info=dict(search_space='verified_probe',probe_action='forward')
        path=reserved_approach(e,[(0.,0.,0.),(.3,0.,0.)],info)
        self.assertTrue(path)
        with patch.object(e,'valid',side_effect=lambda a,b: b[0]<=.30):
            self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
        self.assertEqual(e.selection_stats['status'],'LOCAL_RESERVE_LOST')
        self.assertIsNone(e.goal)
        self.assertFalse(e.follower.path)

    def test_reject_probe_when_forward_return_is_blocked(self):
        e=sample()
        e._clear_active_path()
        with patch.object(e,'_candidate_gain',return_value=100.), \
             patch.object(e,'valid',side_effect=lambda a,b: b[0]>=a[0]):
            e._select_probe()
        self.assertEqual(e.last_plan_info.get('probe_action'),'turn')
        self.assertTrue(e.selection_stats['reserve_rejections'])
        self.assertFalse(e.camera_coverage.records)


class LocalRoutes(unittest.TestCase):
    def barrier(self, side, height, unknown=False):
        """Synthetic measured sheet across one side or the entire aisle."""
        e=sample()
        m=e.map
        i,j,k=m.world_to_grid([1.75,0.,height])
        span={1:slice(None,j+2),-1:slice(j-2,None),0:slice(None)}[side]
        cells=np.s_[i-2:i+3,span,k]
        if unknown:
            m.free[cells]=0
        else:
            m.hits[cells]=1
        e.grid=m.query_2d()
        self.assertFalse(e.valid(e.pose,e.goal))
        return e

    def test_one_sided_rejoin_and_overhang_keep_the_observation(self):
        for side,height in ((1,.25),(-1,.25),(1,.54)):
            with self.subTest(side=side,height=height):
                e=self.barrier(side,height)
                original=e.goal.copy()
                path,info=reconnect(e,original)
                self.assertTrue(path,info)
                self.assertTrue(forward(path))
                self.assertTrue(reserve(e,path))
                self.assertGreater(max(side*p[1] for p in path),.4)
                np.testing.assert_allclose(path[-1],original)
                self.assertFalse(e.camera_coverage.records)

    def test_full_width_obstacle_unknown_and_low_ceiling_refuse_rejoin(self):
        for height,unknown in ((.25,False),(.25,True),(.54,False)):
            with self.subTest(height=height,unknown=unknown):
                e=self.barrier(0,height,unknown)
                path,info=reconnect(e,e.goal)
                self.assertFalse(path)
                self.assertEqual(info['reason'],'no_verified_local_repair')
                self.assertFalse(e.camera_coverage.records)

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


class DepartureSurvey(unittest.TestCase):
    def launch(self,yaw=0.,signs=(-1,1)):
        from exploration.local_route import survey_departure
        from exploration.start_region import KnownStartRegion
        e=fixture(yaw)
        e.cfg['local_navigation']=True
        e.start_region=KnownStartRegion(e.map,e.start,.8,.7)
        e.goal_log=[dict(search={'search_space':'initial_camera_view'})]
        c,s=np.cos(yaw),np.sin(yaw)
        path=[tuple(e.pose),(3*c,3*s,yaw)]
        info=dict(search_space='forward_corridor')
        for side in signs:
            xy=.72*np.array([c,s])+side*.47*np.array([-s,c])
            k=tuple(e.map.world_to_grid([*xy,.075]))
            e.map.free[k]=0
        before=e.map.free.copy()
        prefix=survey_departure(e,path,info)
        np.testing.assert_array_equal(before,e.map.free)
        self.assertFalse(e.camera_coverage.records)
        self.assertEqual(prefix[-2:],path)
        e.goal=np.array(path[-1])
        e.follower.set_path(prefix)
        e.last_plan_info=info
        return e

    def test_no_missing_no_turn(self):
        e=self.launch(signs=())
        self.assertEqual(len(e.follower.path),2)
        self.assertNotIn('departure_survey',e.last_plan_info)

    def test_mirrored_flanks_after_camera_scan(self):
        for yaw in (0.,.7,-2.85,2.92):
            for signs in ((1,),(-1,),(-1,1)):
                with self.subTest(yaw=yaw,signs=signs):
                    e=self.launch(yaw,signs)
                    survey=e.last_plan_info['departure_survey']
                    self.assertEqual(len(e.follower.path),3+len(signs))
                    np.testing.assert_array_equal(np.sign(survey['offsets']),signs)
                    self.assertEqual(survey['unknown_columns'],len(signs))
                    self.assertTrue(all(e.valid(p,q) for p,q in zip(e.follower.path,e.follower.path[1:-1])))

    def test_early_exit_requires_measurement_and_safe_remaining_turn(self):
        from exploration.local_route import advance_survey
        e=self.launch()
        f=e.follower
        advance_survey(e)
        self.assertEqual(f.index,1)
        e.map.revision+=1
        advance_survey(e)
        self.assertEqual(f.index,1)
        e.map.free.fill(1)
        e.plan_free=None
        e.map.hits[tuple(e.map.world_to_grid([.05,.15,.25]))]=1
        advance_survey(e)
        self.assertEqual(f.index,1)
        e.map.hits.fill(0)
        advance_survey(e)
        self.assertEqual(f.index,2)

    def test_stale_survey_veto(self):
        from exploration.local_route import guard_departure
        e=self.launch()
        self.assertEqual(guard_departure(e,(.15,0.,0.)),(0.,0.,0.))
        self.assertFalse(e.last_plan_info['departure_survey']['verified'])

    def test_refuge_speed_uses_slow_sweep_until_out_of_departure_guard(self):
        from exploration.local_route import guard_departure
        e=self.launch(signs=())
        e.last_plan_info.update(departure_refuge=[.72,0.,0.],escape_checks=0)
        e.max_displacement=e.start_region.radius+e.map.radius
        cmd=e.follower.command(e.pose,e.valid,cruise_ok=e._open_straight)
        self.assertEqual(cmd,(.15,0.,0.))
        self.assertEqual(guard_departure(e,cmd),cmd)
        e.max_displacement+=.01
        self.assertEqual(e.follower.command(e.pose,e.valid,cruise_ok=e._open_straight),(.5,0.,0.))
        e.max_displacement=0.
        e.map.hits[tuple(e.map.world_to_grid([.08,0.,.3]))]=1
        self.assertEqual(e.follower.command(e.pose,e.valid,cruise_ok=e._open_straight),(0.,0.,0.))

    def test_stopping_distance_and_replan_do_not_bypass_pivot(self):
        from exploration.local_route import guard_departure
        for velocity,distance in ((.15,.168),(.25,.3),(.5,.8)):
            e=self.launch()
            e.map.revision+=1
            e.map.free.fill(1)
            e.plan_free=None
            cmd=(velocity,0.,0.)
            self.assertEqual(guard_departure(e,cmd),cmd)
            q=e.last_plan_info['departure_survey']['pivot']
            self.assertAlmostEqual(q[0],distance)
            e.last_plan_info={'search_space':'local_reconnection'}
            cell=tuple(e.map.world_to_grid([distance,.40,.24]))
            e.map.hits[cell]=1
            self.assertEqual(guard_departure(e,cmd),(0.,0.,0.))
            self.assertEqual(e.follower.reason,'unsafe_swept_horizon')

    def test_missing_support_unknown_and_low_ceiling(self):
        from exploration.local_route import guard_departure
        for failure in ('unknown','support','ceiling'):
            with self.subTest(failure=failure):
                e=self.launch(signs=())
                m=e.map
                if failure=='unknown':
                    m.free[tuple(m.world_to_grid([.8,.4,.12]))]=0
                if failure=='support':
                    m.support_hits.fill(0)
                    m._support_cache=None
                if failure=='ceiling':
                    m.hits[tuple(m.world_to_grid([.8,0.,.34]))]=1
                e.plan_free=None
                self.assertEqual(guard_departure(e,(.5,0.,0.)),(0.,0.,0.))

    def test_turn_led_leg_preserves_goal_and_excludes_portals(self):
        from exploration.local_route import survey_departure
        e=self.launch()
        a,b=e.follower.path[-2:]
        path=[(*a[:2],1.),a,b]
        info={'search_space':'forward_corridor'}
        survey=survey_departure(e,path,info)
        self.assertEqual(len(survey),5)
        self.assertEqual(survey[0],path[0])
        self.assertEqual(survey[-2:],path[-2:])
        self.assertGreater(survey[1][2],0.)
        self.assertEqual(survey_departure(e,path,dict(info,portal=True)),path)

    def test_turning_refuge_rejoins_and_rechecks_live_map(self):
        from exploration.local_route import departure_pivot
        e=self.launch(signs=(1,))
        target=tuple(e.goal)
        e.goal=None
        path,info=departure_pivot(e,target)
        self.assertTrue(path,info)
        self.assertEqual(info['search_space'],'local_reconnection')
        self.assertLess(path[2][1],0.)
        np.testing.assert_allclose(path[-1],target)
        self.assertTrue(forward(path))
        self.assertTrue(reserve(e,path))
        self.assertFalse(departure_pivot(e,target,budget=0.)[0])
        r=result(e,path,'repair')
        r['info']=info
        cell=tuple(e.map.world_to_grid([*path[2][:2],.25]))
        e.map.hits[cell]=1
        self.assertFalse(e._apply_selection_result(r))
        self.assertIsNone(e.goal)
        self.assertFalse(e.camera_coverage.records)

    def test_escape_needs_clear_stopping_tail_and_no_active_encounter(self):
        from exploration.local_route import guard_departure
        e=self.launch(signs=())
        e.last_plan_info=dict(search_space='departure_pivot',departure_refuge=[.86,0.,0.],escape_checks=0)
        e.follower.set_path([(0.,0.,0.),(.86,0.,0.)])
        m=e.map
        m.hits[tuple(m.world_to_grid([.12,.44,.24]))]=1
        cmd=(.15,0.,0.)
        self.assertEqual(guard_departure(e,cmd),cmd)
        self.assertEqual(e.last_plan_info['escape_checks'],1)
        e._moving_until=e.now+1.
        self.assertEqual(guard_departure(e,cmd),(0.,0.,0.))
        self.assertEqual(e.follower.reason,'tracking')
        self.assertNotIn('turnaround_veto',e.last_plan_info)
        e._moving_until=e.now-1.
        self.assertEqual(guard_departure(e,cmd),cmd)
        m.hits[tuple(m.world_to_grid([.93,0.,.22]))]=1
        self.assertEqual(guard_departure(e,cmd),(0.,0.,0.))
        self.assertEqual(e.follower.reason,'unsafe_swept_horizon')

    def test_turns_start_closer_to_refuge_and_reset_with_new_route(self):
        e=self.launch(signs=())
        path=[(0.,0.,0.),(0.,0.,0.),(.6,0.,0.),(.6,0.,.6)]
        f=e.follower
        f.set_path(path,refuge_index=2)
        f.command(path[0],e.valid)
        self.assertGreater(f.command((.5,0.,0.),e.valid)[0],0.)
        self.assertEqual(f.index,2)
        self.assertGreater(f.command((.55,0.,0.),e.valid)[2],0.)
        f.set_path(path)
        f.command(path[0],e.valid)
        self.assertGreater(f.command((.5,0.,0.),e.valid)[2],0.)

    def test_unavailable_first_ring_still_reconnects_on_another_verified_pivot(self):
        from unittest.mock import patch
        from exploration.local_route import departure_pivot, pivot_safe
        e=self.launch(signs=(1,))
        def constrained(e,q):
            distance=np.linalg.norm(q[:2]-e.pose[:2])
            return abs(distance-e.map.radius)>.01 and pivot_safe(e,q)
        with patch('exploration.local_route.pivot_safe',side_effect=constrained):
            path,info=departure_pivot(e,tuple(e.goal))
        self.assertEqual(info.get('search_space'),'local_reconnection',info)
        self.assertNotAlmostEqual(info['refuge_distance_m'],e.map.radius)
        self.assertTrue(pivot_safe(e,path[2]))
        self.assertTrue(reserve(e,path))
        np.testing.assert_allclose(path[-1],e.goal)


class LiveRepairRecheck(unittest.TestCase):
    """Inject changed evidence between a valid snapshot and route adoption."""

    def test_changed_map_rejects_repair_in_three_orientations(self):
        from exploration.home_field import pivot_safe
        for yaw in (0.,.74,-2.40):
            for hazard in ('stale','unknown','support','ceiling','brake'):
                with self.subTest(yaw=yaw,hazard=hazard):
                    e=fixture(yaw)
                    e.cfg['local_navigation']=True
                    u=np.array([np.cos(yaw),np.sin(yaw)])
                    m=e.map
                    path=[tuple(e.pose),(*(2.*u),yaw)]
                    self.assertTrue(reserve(e,path))
                    reply=result(e,path,'repair')
                    reply['info'].update(search_space='local_reconnection')
                    if hazard=='stale':
                        e.pose[:2]+=.26*u
                    if hazard=='unknown':
                        m.free[tuple(m.world_to_grid([*u,.24]))]=0
                    if hazard=='support':
                        i,j=m.world_to_grid(u)
                        m.support_hits[i-6:i+7,j-6:j+7]=0
                        m._support_cache=None
                    if hazard=='ceiling':
                        m.hits[tuple(m.world_to_grid([*u,.55]))]=1
                    if hazard=='brake':
                        # Pick a real envelope voxel beyond every possible
                        # endpoint yaw but inside the nominal slow stop.
                        xy=(2.+.15*e.follower.horizon)*u
                        cells=m.envelope_cells(*xy,yaw)
                        ahead=(m.grid_to_world(cells[:,:2])-path[-1][:2])@u
                        self.assertGreater(ahead.max(),m.radius+m.resolution/np.sqrt(2))
                        m.hits[tuple(cells[ahead.argmax()])]=1
                    m.revision+=1
                    e.plan_free=None
                    e.grid=m.query_2d()
                    if hazard=='brake':
                        self.assertTrue(e.valid(*path))
                        self.assertTrue(pivot_safe(e,path[-1]))
                    self.assertFalse(e._apply_selection_result(reply))
                    expected={'stale':'STALE_START_REPLAN','brake':'LOCAL_RESERVE_LOST'}
                    self.assertEqual(e.selection_stats['status'],expected.get(hazard,'LATEST_MAP_RECHECK_FAILED'))
                    self.assertIsNone(e.goal)
                    self.assertFalse(e.follower.path)
                    self.assertFalse(e.camera_coverage.records)
