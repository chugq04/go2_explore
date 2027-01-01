"""Home mission lifecycle with deterministic asynchronous planner completion."""
import json
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from exploration.planner import Explorer
from exploration.home_control import HomeControl
from exploration.recovery import StopEvidence


def make():
    cfg=json.loads((Path(__file__).parents[1]/'exploration/config.json').read_text())
    cfg.update(map_extent_m=6.,async_selection=False,allow_reverse=False,
               home_timeout_s=30.,home_stall_timeout_s=10.)
    e=Explorer(cfg,(0.,0.,0.));e.map.free.fill(1);e.map.support_hits.fill(3)
    e.grid=e.map.query_2d();e.pose=np.array([1.,0.,np.pi]);e.began=0.
    e.motion_evidence=StopEvidence(.8,(0.,0.,0.),True,True)
    return e


def wait_reply(controller):
    controller._thread.join(timeout=3.)
    if controller._thread.is_alive():raise AssertionError('Test planner did not finish')


def direct(state,max_wall_s=8.):
    return [tuple(state.pose),(0.,0.,np.pi)],{'reason':'clear'}


class HomeTests(unittest.TestCase):
    def test_start_invalidates_old_route_and_saves_home(self):
        e=make();e.goal=np.array([2.,0.,0.]);e.follower.set_path([(1,0,0),(2,0,0)])
        c=HomeControl(e);epoch=e._route_epoch;c.start(0.,'budget')
        self.assertIsNone(e.goal);self.assertGreater(e._route_epoch,epoch)
        e.start[:]=5.;np.testing.assert_array_equal(c.home,[0,0,0])
        self.assertEqual(c.last_command,(0.,0.,0.));c.close()

    def test_fresh_snapshot_background_and_live_horizon(self):
        e=make();c=HomeControl(e);seen=[]
        def planner(state,max_wall_s):
            seen.append(state);self.assertIsNot(state.map,e.map)
            self.assertFalse(np.shares_memory(state.map.hits,e.map.hits))
            self.assertFalse(state.follower.allow_reverse)
            return direct(state)
        with patch('exploration.home_control.plan_return',side_effect=planner):
            c.start(0.,'complete');self.assertEqual(c.step(.1),(0,0,0));wait_reply(c)
            command=c.step(.2);self.assertGreater(command[0],0);self.assertEqual(c.phase,'following')
            e.map.hits[tuple(e.map.world_to_grid([.5,0,.3]))]=3
            self.assertEqual(c.step(.3),(0,0,0))
        self.assertEqual(len(seen),1);c.close()

    def test_success_requires_radius_and_continuous_stop_evidence(self):
        e=make();e.pose=np.array([.14,0.,0.]);c=HomeControl(e);c.start(0.,'complete')
        self.assertEqual(c.step(.1),(0,0,0));self.assertFalse(c.success)
        e.motion_evidence=StopEvidence(.8,(.03,0,0),True,True)
        c.step(1.);self.assertFalse(c.done)
        e.motion_evidence=StopEvidence(.59,(0,0,0),True,True);c.step(1.1);self.assertFalse(c.done)
        e.motion_evidence=StopEvidence(.7,(0,0,0),False,True);c.step(1.2);self.assertFalse(c.done)
        e.motion_evidence=StopEvidence(.7,(0,0,0),True,True);c.step(1.3)
        self.assertTrue(c.success);self.assertTrue(c.done);self.assertEqual(c.phase,'succeeded')
        self.assertEqual(c.step(2.),(0,0,0));json.dumps(c.report())

    def test_leaving_radius_resets_settle_timer(self):
        e=make();e.pose=np.zeros(3);c=HomeControl(e);c.start(0.,'complete');c.step(.1)
        e.pose=np.array([.16,0.,0.])
        with patch.object(c,'_submit'):c.step(.5)
        e.pose=np.zeros(3);c.step(.6);c.step(.9);self.assertFalse(c.success)
        c.step(1.21);self.assertTrue(c.success)

    def test_no_motion_evidence_never_claims_success(self):
        e=make();e.pose=np.zeros(3);e.motion_evidence=None;c=HomeControl(e);c.start(0.,'budget')
        c.step(.1);c.step(2.);self.assertFalse(c.done)
        c.step(31.);self.assertTrue(c.done);self.assertFalse(c.success)
        self.assertEqual(c.report()['failure_reason'],'return_timeout')

    def test_manual_and_fault_are_terminal_zero(self):
        for flag,value in [('manual',True),('fault','contact')]:
            e=make();c=HomeControl(e);c.start(0.,'done');setattr(e,flag,value)
            self.assertEqual(c.step(.1),(0,0,0));self.assertTrue(c.done);self.assertFalse(c.success)

    def test_unsafe_current_fails_without_masking_occupied(self):
        e=make();cell=tuple(e.map.world_to_grid([1.,0.,.3]));e.map.hits[cell]=3
        c=HomeControl(e);c.start(0.,'done');c.step(.1)
        self.assertTrue(c.done);self.assertEqual(c.report()['failure_reason'],'current_pose_unsafe')
        self.assertEqual(e.map.hits[cell],3)

    def test_stale_start_result_is_not_executed(self):
        e=make();c=HomeControl(e)
        with patch('exploration.home_control.plan_return',side_effect=direct):
            c.start(0.,'done');c.step(.1);wait_reply(c);e.pose[1]=.15
            self.assertEqual(c.step(.2),(0,0,0))
        self.assertEqual(c.phase,'replan_wait');c.close()

    def test_map_change_rejects_background_path(self):
        e=make();c=HomeControl(e)
        with patch('exploration.home_control.plan_return',side_effect=direct):
            c.start(0.,'done');c.step(.1);wait_reply(c)
            e.map.hits[tuple(e.map.world_to_grid([.5,0,.3]))]=1
            self.assertEqual(c.step(.2),(0,0,0))
        self.assertEqual(c.phase,'replan_wait');c.close()

    def test_reverse_path_is_rejected_even_if_checker_would_accept_it(self):
        e=make();e.pose[2]=0.;c=HomeControl(e)
        with patch('exploration.home_control.plan_return',return_value=([(1,0,0),(0,0,0)],{'reason':'clear'})):
            c.start(0.,'done');c.step(.1);wait_reply(c);self.assertEqual(c.step(.2),(0,0,0))
        self.assertEqual(c.phase,'replan_wait');c.close()

    def test_no_path_retries_then_explicit_failure(self):
        e=make();e.cfg['home_max_plan_attempts']=2;c=HomeControl(e)
        with patch('exploration.home_control.plan_return',return_value=([],{'reason':'search_budget'})):
            c.start(0.,'budget');c.step(.1);wait_reply(c);c.step(.2)
            c.step(1.2);wait_reply(c);c.step(1.3);c.step(2.3)
        self.assertTrue(c.done);self.assertEqual(c.report()['failure_reason'],'return_plan_attempts_exhausted')

    def test_stall_timeout_does_not_loop_forever(self):
        e=make();c=HomeControl(e);c.start(0.,'done')
        with patch.object(c,'_submit'):c.step(.1);c.step(10.1)
        self.assertTrue(c.done);self.assertEqual(c.report()['failure_reason'],'return_stalled')

    def test_close_nonblocking_and_late_result_never_restarts(self):
        e=make();c=HomeControl(e);gate=threading.Event()
        def planner(state,max_wall_s):gate.wait(2.);return direct(state)
        with patch('exploration.home_control.plan_return',side_effect=planner):
            c.start(0.,'done');c.step(.1);began=time.perf_counter();c.close()
            self.assertLess(time.perf_counter()-began,.1);gate.set();wait_reply(c)
            self.assertEqual(c.step(1.),(0,0,0));self.assertFalse(c.success)

    def test_reverse_clock_fails(self):
        e=make();c=HomeControl(e);c.start(2.,'done');c.step(1.)
        self.assertEqual(c.report()['failure_reason'],'invalid_or_reversed_clock')

    def test_actual_strict_return_planner(self):
        e=make();c=HomeControl(e);c.start(0.,'done');c.step(.1);wait_reply(c)
        self.assertGreater(c.step(.2)[0],0.)
        self.assertEqual(c.report()['last_plan']['acceptance'],'latest_map_verified');c.close()




class HomeObservationTests(unittest.TestCase):
    def scene(self):
        from tests.test_adaptive_route import fixture
        e=fixture(extent=9.)
        e.cfg.update(local_navigation=True)
        e.pose=np.array([3.,0.,np.pi])
        e.map.current_pose=(*e.pose,0.)
        m=e.map
        for stamp in (0.,.1,.2):
            m.update(np.array([[.65,.025,.085]]),(-.5,.025,.085),stamp=stamp)
        m.update(np.array([[.025,.025,.085]]),(-.5,.025,.085),stamp=.5)
        e.grid=m.query_2d()
        return e

    def pending(self,e):
        c=HomeControl(e)
        self.addCleanup(c.close)
        c.start(e.now,'budget')
        self.assertEqual(c.step(e.now+.1),(0,0,0))
        wait_reply(c)
        return c

    def test_real_unsafe_home_only_one_slow_observation(self):
        e=self.scene()
        before=e.map.hits.copy()
        c=self.pending(e)
        cmd=c.step(e.now+.2)
        self.assertEqual(cmd,(.15,0.,0.),c.report())
        self.assertEqual(c.report()['last_plan']['acceptance'],'observation_only')
        self.assertGreaterEqual(c._follower.path[-1][0],1.35)
        np.testing.assert_array_equal(e.map.hits,before)
        self.assertFalse(e.camera_coverage.records)
        e.pose=np.array(c._follower.path[-1])
        self.assertEqual(c.step(e.now+.3),(0,0,0))
        self.assertFalse(c.success)
        e.pose[0]=3.
        c.step(e.now+2.);wait_reply(c)
        self.assertEqual(c.step(e.now+2.1),(0,0,0))
        self.assertEqual(c.phase,'replan_wait')
        self.assertNotIn('observation',c.report()['last_plan'])
        json.dumps(c.report())

    def test_new_evidence_stops_before_and_during_observation(self):
        for active in (False,True):
            e=self.scene()
            c=self.pending(e)
            if active:
                self.assertGreater(c.step(e.now+.2)[0],0.)
            e.map.update(np.array([[.025,.025,.085]]),(-.5,.025,.085),stamp=.9)
            self.assertEqual(c.step(e.now+.3),(0,0,0))
            self.assertEqual(c.phase,'replan_wait')
            self.assertFalse(c.success)

    def test_deadline_obstacles_and_missing_evidence(self):
        from exploration.home_observation import unresolved,propose
        e=self.scene()
        cells=unresolved(e)
        self.assertTrue(cells)
        self.assertFalse(propose(e,cells,time.perf_counter()-1.))
        c=self.pending(e)
        e.map.hits[tuple(e.map.world_to_grid([2.2,0.,.3]))]=1
        e.grid=e.map.query_2d()
        self.assertEqual(c.step(e.now+.2),(0,0,0))
        self.assertEqual(c.report()['last_plan']['acceptance'],'observation_rejected')
        e._moving_until=e.now+1.
        self.assertFalse(unresolved(e))
        e._moving_until=0.
        e.map.support_hits[cells[0][:2]]=0
        self.assertFalse(unresolved(e))


class ReturnMarginTests(unittest.TestCase):
    def scene(self):
        from tests.test_adaptive_route import fixture
        e=fixture(extent=7.)
        e.cfg['local_navigation']=True
        e.pose=np.array([2.,0.,np.pi])
        e.map.current_pose=(*e.pose,0.)
        return e

    def obstacle(self,e,x=1.,y=.37):
        e.map.hits[tuple(e.map.world_to_grid([x,y,.275]))]=1
        e.grid=e.map.query_2d()

    def test_search_rejects_only_the_unpadded_shortcut(self):
        from exploration.return_route import plan_return,return_valid
        from exploration.local_route import home_link_valid
        e=self.scene()
        self.obstacle(e)
        path=[tuple(e.pose),(0.,0.,np.pi)]
        self.assertTrue(e.valid(*path))
        self.assertFalse(home_link_valid(e,e.pose,path))
        self.assertFalse(return_valid(e,*path))
        route,info=plan_return(e,max_wall_s=3.)
        self.assertGreater(info['tracking_vetoes'],0)
        self.assertNotEqual(info['method'],'direct_forward')
        self.assertTrue(route,info)
        self.assertTrue(all(return_valid(e,a,b) for a,b in zip(route,route[1:])))
        self.assertTrue(e.map.hits.any())
        self.assertFalse(e.camera_coverage.records)

    def test_occupied_flank_on_live_handoff_or_after_first_step(self):
        for moving in (False,True):
            e=self.scene()
            c=HomeControl(e)
            self.addCleanup(c.close)
            with patch('exploration.home_control.plan_return',side_effect=direct):
                c.start(e.now,'budget')
                c.step(e.now+.1)
                wait_reply(c)
                if moving:
                    self.assertGreater(c.step(e.now+.2)[0],0.)
                self.obstacle(e,x=1.55)
                self.assertTrue(e.valid(*direct(e)[0]))
                self.assertEqual(c.step(e.now+.3),(0.,0.,0.))
            self.assertFalse(c.success)
            self.assertEqual(c.phase,'replan_wait')
            self.assertEqual(e.last_rejection['reason'],'return_tracking_margin')

    def test_tighten_only_the_pivot_losing_the_outbound_margin(self):
        from exploration.return_route import tight_pivots,return_valid
        e=self.scene()
        a,b,c,d=(1.,2.,np.pi),(0.,2.,np.pi),(0.,2.,-np.pi/2),(0.,0.,-np.pi/2)
        path=[a,b,c,d]
        self.assertFalse(tight_pivots(e,path))
        self.obstacle(e,.42,1.25)
        self.assertTrue(all(return_valid(e,u,v) for u,v in zip(path,path[1:])))
        pivots=tight_pivots(e,path)
        self.assertEqual(pivots,[1])
        e.follower.set_path(path,tight_pivots=pivots)
        cmd=e.follower.command((.09,2.,np.pi),e.valid,lambda _:False)
        self.assertEqual(cmd,(.15,0.,0.))
        self.assertEqual(e.follower.index,1)
        e.follower.set_path(path)
        self.assertFalse(e.follower.tight_pivots)
        self.assertEqual(e.follower.command((.09,2.,np.pi),e.valid,lambda _:False)[0],0.)
        self.assertEqual(e.follower.index,2)

    def test_paired_entries_when_centre_can_stand_but_cannot_be_approached(self):
        from exploration.return_route import plan_return,return_valid,approach_tail
        for sign in (-1.,1.):
            e=self.scene()
            self.obstacle(e,-.47,sign*.17)
            for y in (-.94,.94):
                i,j,k=e.map.world_to_grid([0.,y,.275])
                e.map.hits[:,j,k]=1
            e.grid=e.map.query_2d()
            before=e.map.hits.copy()
            self.assertTrue(e.valid(e.pose,(0.,0.,np.pi)))
            path,info=plan_return(e,5.)
            self.assertEqual(info['method'],'offset_home_approach',info)
            self.assertTrue(info['stages'][-1]['offset_entry'])
            self.assertLessEqual(np.linalg.norm(path[-1][:2]),.12)
            self.assertTrue(approach_tail(e,path))
            self.assertTrue(all(return_valid(e,a,b) for a,b in zip(path,path[1:])))
            np.testing.assert_array_equal(e.map.hits,before)
            self.assertFalse(e.camera_coverage.records)

    def test_offset_braking_extension_must_survive_handoff(self):
        e=self.scene()
        self.assertTrue(e.valid(e.pose,(0.,0.,np.pi)))
        c=HomeControl(e)
        self.addCleanup(c.close)
        with patch('exploration.home_control.plan_return',return_value=(
                [tuple(e.pose),(0.,0.,np.pi)],dict(method='offset_home_approach'))):
            c.start(e.now,'budget')
            c.step(e.now+.1)
            wait_reply(c)
            self.obstacle(e,-.57,.10)
            self.assertTrue(e.valid(e.pose,(0.,0.,np.pi)))
            self.assertEqual(c.step(e.now+.2),(0.,0.,0.))
            self.assertEqual(c.phase,'replan_wait')

    def test_empty_or_collinear_obstacle_set_never_invents_pairs(self):
        from exploration.return_route import _bottleneck_pairs
        e=self.scene()
        for n in (0,1,2,4):
            e.grid['obstacle'][10:10+n,15]=True
            clear=np.ones_like(e.grid['obstacle'],float)
            self.assertFalse(list(_bottleneck_pairs(e,e.grid,clear,lambda:None)))

    def test_wide_turn_sites_either_side_of_gap_are_hints_only(self):
        from exploration.return_route import _bottleneck_pairs
        from scipy.ndimage import distance_transform_edt
        e=self.scene()
        for y in (-.47,.47):
            self.obstacle(e,1.,y)
        self.obstacle(e,2.9,2.)
        clear=distance_transform_edt(~e.grid['obstacle'])*e.map.resolution
        pairs=list(_bottleneck_pairs(e,e.grid,clear,lambda:None))
        self.assertTrue(pairs)
        self.assertTrue(any(min(p[0],q[0])<1.<max(p[0],q[0]) for p,q in pairs))
        i,j=e.map.world_to_grid([1.,0.])
        e.grid['overhead'][i-2:i+3,j-2:j+3]=True
        self.assertFalse(list(_bottleneck_pairs(e,e.grid,clear,lambda:None)))
        self.assertFalse(e.camera_coverage.records)


if __name__=='__main__':unittest.main()
