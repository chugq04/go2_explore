"""Side observations must not manufacture votes or authorize a blind exit."""
import math
import unittest
from unittest.mock import patch
import numpy as np

from exploration import glide
from tests.test_curve import setup
from tests.test_forward_handoffs import result


def fixture():
    e=setup()
    e.cfg['camera_route']='glide'
    e.now=45.
    e.selection_stats={}
    e._prefetched_result=None
    e.grid['overhead'][0,0]=True
    clear=np.full(e.map.shape[:2],2.)
    path=[tuple(e.pose),(1.,0.,0.)]
    return e,(path,10.,dict(search_space='forward_corridor')),clear


class Startup(unittest.TestCase):
    def test_first_release_waits_then_checks_new_map_once(self):
        e,base,_=fixture()
        e.cfg['async_selection']=True
        e.goal=None
        e.now=4.1
        with patch('exploration.async_select.AsyncSelector') as factory:
            worker=factory.return_value
            worker.pending=False
            e._request_selection()
            worker.poll.return_value=result(e,base[0])
            e.now=4.7
            e._poll_selection()
            worker.poll.assert_not_called()
            self.assertIsNone(e.goal)
            e.map.hits[tuple(e.map.world_to_grid([.72,0.,.32]))]=1
            e.grid=e.map.query_2d()
            e.now=4.8
            e._poll_selection()
            worker.poll.assert_called_once()
            self.assertIsNone(e.goal)
            self.assertEqual(e.selection_stats['status'],'LATEST_MAP_RECHECK_FAILED')
            e.now=5.2
            e._request_selection()
            e._poll_selection()
            self.assertEqual(worker.poll.call_count,2)
            e.close()

    def test_warm_worker_once_without_submitting_motion_or_map(self):
        e,_,_=fixture()
        with patch('exploration.async_select.AsyncSelector') as factory:
            e.cfg['async_selection']=False
            e.warm_selector()
            factory.assert_not_called()
            e.cfg['async_selection']=True
            e.warm_selector()
            e.warm_selector()
            factory.assert_called_once_with()
            factory.return_value.submit.assert_not_called()
            self.assertFalse(e.camera_coverage.records)
            e.close()
            factory.return_value.close.assert_called_once_with()
            self.assertIsNone(e._selector)


class ThroughLook(unittest.TestCase):
    def test_pair_of_checked_pivots_and_same_exit(self):
        e,base,clear=fixture()
        with patch.object(glide,'additional_floor',return_value=[70,78,0,0]):
            path,gain,info=glide.side_look(e,base,clear)
            self.assertEqual(len(path),4)
            self.assertEqual(path[2],path[0])
            self.assertEqual(path[-1],base[0][-1])
            self.assertTrue(all(e.valid(a,b) for a,b in zip(path,path[1:])))
            self.assertTrue(glide.side_still_useful(e,path))
        self.assertFalse(e.camera_coverage.records)
        self.assertFalse(glide.side_still_useful(e,path))

    def test_unknown_exit_is_rejected_before_turn(self):
        e,base,clear=fixture()
        with patch.object(glide,'additional_floor',return_value=[75,78,0,0]):
            path,_,info=glide.side_look(e,base,clear)
            e.map.free[tuple(e.map.world_to_grid([.72,0.,.32]))]=0
            e.grid=e.map.query_2d()
            e.plan_free=None
            self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
            self.assertEqual(e.side_looks,0)
            self.assertFalse(e.camera_coverage.records)

    def test_never_replace_portal_and_no_repeated_scan(self):
        for flag in ('portal','cooldown','limit','unknown'):
            e,base,clear=fixture()
            if flag=='portal':
                base[2]['search_space']='through_portal'
            if flag=='cooldown':
                e.last_side_look=e.now-10.
            if flag=='limit':
                e.side_looks=2
            if flag=='unknown':
                e.valid=lambda a,b:False
            with patch.object(glide,'additional_floor',return_value=[75,78,0,0]):
                self.assertIs(glide.side_look(e,base,clear),base)

    def test_predicted_targets_have_no_vote_and_pending_is_removed(self):
        e,base,clear=fixture()
        e.camera_objective.targets.fill(True)
        e.grid['overhead'].fill(True)
        k=(0,0,-1)
        turn=(*e.pose[:2],math.pi/2)
        def views(e,poses):
            return [{k} if abs(p[2])>.9 else set() for p in poses]
        with patch.object(glide,'predict',side_effect=views):
            self.assertEqual(glide.additional_floor(e,base[0],[turn]),[1])
            e._physical_pose=e.pose.copy()
            e._prefetch_anchor=e.pose.copy()
            e.follower.set_path([tuple(e.pose),turn])
            self.assertEqual(glide.additional_floor(e,base[0],[turn]),[0])
        self.assertFalse(e.camera_coverage.records)

    def test_late_outbound_only(self):
        e,base,clear=fixture()
        self.assertFalse(glide.near_home_detour(e,base[0]))
        e.now=228.
        self.assertTrue(glide.near_home_detour(e,base[0]))
        self.assertFalse(glide.near_home_detour(e,[tuple(e.pose),(*e.pose[:2],math.pi/2)]))
        e.pose=np.array([.7,0.,math.pi])
        self.assertFalse(glide.near_home_detour(e,[tuple(e.pose),(-.6,0.,math.pi)]))

class BypassReserve(unittest.TestCase):
    def test_final_approach_must_keep_braking_and_turnaround(self):
        e,base,_=fixture()
        path=base[0]
        self.assertTrue(glide.finish_exit(e,path))
        self.assertTrue(e.valid(*path))
        with patch('exploration.home_field.pivot_safe',return_value=False):
            self.assertFalse(glide.finish_exit(e,path))
            self.assertFalse(e._apply_selection_result(dict(result(e,path),
                             info=dict(search_space='homeward_camera_view'))))
            self.assertEqual(e.selection_stats['status'],'FINISH_EXIT_BLOCKED')
        real=e.valid
        e.valid=lambda a,b: b[0]<=path[-1][0] and real(a,b)
        self.assertTrue(e.valid(*path))
        self.assertFalse(glide.finish_exit(e,path))
        self.assertTrue(glide.finish_exit(e,[path[0],(*path[0][:2],.5)]))

    def test_padding_rechecked_without_mutating_map(self):
        e,base,clear=fixture()
        path=base[0]
        self.assertTrue(glide.bypass_reserve(e,*path))
        cell=tuple(e.map.world_to_grid([.15,.378,.25]))
        e.map.hits[cell]=1
        e.grid=e.map.query_2d()
        self.assertTrue(e.valid(*path))
        self.assertFalse(glide.bypass_reserve(e,*path))
        self.assertFalse(glide.bypass_reserve(e,*path[::-1]))
        info=dict(search_space='verified_camera_bypass')
        self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
        self.assertEqual(e.selection_stats['status'],'BYPASS_RESERVE_LOST')
        self.assertEqual(e.map.hits[cell],1)
        self.assertFalse(e.camera_coverage.records)

    def test_buffer_never_grants_permission_through_unknown(self):
        e,base,clear=fixture()
        path=base[0]
        e.map.free[tuple(e.map.world_to_grid([.72,0.,.32]))]=0
        e.grid=e.map.query_2d()
        e.plan_free=None
        self.assertTrue(glide.bypass_reserve(e,*path))
        info=dict(search_space='verified_camera_bypass')
        self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
        self.assertEqual(e.selection_stats['status'],'LATEST_MAP_RECHECK_FAILED')


class Measurement(unittest.TestCase):
    def test_only_observed_same_height_confirmations_count(self):
        e,_,_=fixture()
        obj=e.camera_objective
        for i in range(3):
            u,v=np.array([i,0])-obj.origin
            obj.targets[u,v,0]=True
            obj.targets[u,v,8]=True
        e.camera_coverage.floor_records[(0,0,0)]=3
        report={}
        glide.start_count(e,report)
        e.camera_coverage.floor_records.update({(1,0,0):2,(1,0,-1):1,(2,0,0):3})
        e.follower.index=2
        glide.end_count(e)
        self.assertEqual(report,{})
        e.follower.index=3
        glide.end_count(e)
        self.assertEqual(report['new_floor'],1)
        self.assertEqual(report['new_low_floor'],1)
        self.assertIsNone(e._turn_count)


class Approach(unittest.TestCase):
    def test_probe_is_interest_only_and_rechecks_measured_gaps(self):
        from exploration.async_select import snapshot
        e,base,clear=fixture()
        o=e.camera_objective
        for x in range(-11,-2):
            for y in range(12,20):
                i,j=np.array([x,y])-o.origin
                o.targets[i,j,0]=o.targets[i,j,8]=True
        s=snapshot(e)
        with patch.object(glide,'predict',side_effect=lambda e,poses:[set() for _ in poses]):
            path,_,info=glide.side_look(s,base,clear)
            self.assertEqual(info['side_forecast'],[0,0,0,0])
            self.assertEqual(info['side_observation']['sector_gaps'],72)
            self.assertEqual(len(path),4)
            self.assertFalse(e.camera_coverage.records)
            self.assertTrue(glide.side_still_useful(e,path))
            e.boundary_trusted=False
            self.assertFalse(glide.side_still_useful(e,path))
            e.boundary_trusted=True
            e.camera_coverage.floor_records.update({(x,y,-1):3 for x in range(-11,-2)
                                                      for y in range(12,20)})
            self.assertFalse(glide.side_still_useful(e,path))

    def test_reserve_exit_without_making_it_a_motion(self):
        e,base,clear=fixture()
        e.camera_objective.targets.fill(True)
        def views(e,poses,stride):
            return [{(1,0,-1)} if abs(p[1])>1. else set() for p in poses]
        real=e.valid
        e.valid=lambda a,b: real(a,b) and (abs(b[1])<1. or b[0]<.75)
        with patch.object(glide,'predict',side_effect=views):
            path,gain,info=glide.reserve_bend(e,base,clear)
            self.assertEqual(len(path),2)
            self.assertEqual(gain,0)
            # The first usable turn at .70 has no reserve on its far side.
            self.assertAlmostEqual(path[-1][0],.55)
            self.assertEqual(info['reserved_bend']['predicted_joint_targets'],1)
            self.assertTrue(e.valid(*path))
            self.assertFalse(e.camera_coverage.records)
            e.valid=lambda a,b: abs(b[1])<1.
            self.assertIs(glide.reserve_bend(e,base,clear),base)
            e.valid=real
            e.boundary_trusted=False
            self.assertIs(glide.reserve_bend(e,base,clear),base)

    def test_avoid_stale_gain_and_leave_committed_routes_untouched(self):
        e,base,clear=fixture()
        with patch('exploration.curve.guard',side_effect=lambda e,p,w,d:p[0]<.28):
            self.assertIs(glide.reserve_bend(e,base,clear),base)
            e.camera_objective.targets.fill(True)
            for key in ('survey_followup','survey_exit','earlier_bend_m'):
                self.assertIs(glide.reserve_bend(e,(base[0],base[1],dict(base[2],**{key:1})),clear)[0],base[0])
            base[2]['search_space']='through_portal'
            self.assertIs(glide.reserve_bend(e,base,clear),base)

    def test_shortening_oblique_approach_does_not_infer_a_side_exit(self):
        e,base,clear=fixture()
        e.pose=np.array([-1.65,0.,0.])
        yaw=.25
        p=(*e.pose[:2],yaw)
        q=(p[0]+2.25*math.cos(yaw),2.25*math.sin(yaw),yaw)
        proposal=([tuple(e.pose),p,q],1.,base[2])
        e.camera_objective.targets.fill(True)
        real=e.valid
        e.valid=lambda a,b: real(a,b) and abs(b[2])<.4
        def views(e,poses,stride):
            return [{(0,1,-1)} if v[0]>-.4 else set() for v in poses]
        with patch.object(glide,'predict',side_effect=views):
            path,_,info=glide.reserve_bend(e,proposal,clear)
            self.assertIsNone(info['reserved_bend']['onward'])
            self.assertFalse(info['reserved_bend']['guarded_arc'])
            self.assertLess(path[-1][0],q[0])
            self.assertTrue(all(e.valid(a,b) for a,b in zip(path,path[1:])))
            e.valid=lambda a,b:False
            self.assertIs(glide.reserve_bend(e,proposal,clear),proposal)


class Junction(unittest.TestCase):
    def setUp(self):
        e,base,self.clear=fixture()
        e.start=np.array([1.8,0.,0.])
        e.pose=np.array([-2.,0.,0.])
        e.now=158.
        e.camera_objective.targets.fill(True)
        self.e=e
        self.base=([tuple(e.pose),tuple(e.start)],base[1],base[2])
        self.keys={(x,y,-1) for x in range(5) for y in range(8)}

    def views(self,e,poses,stride):
        return [self.keys if p[1]>1. else set() for p in poses]

    def test_branch_is_not_a_preapproved_motion(self):
        e=self.e
        with patch.object(glide,'predict',side_effect=self.views):
            path,gain,info=glide.gap_branch(e,self.base,self.clear)
        self.assertEqual(path[-1][1],0.)
        self.assertEqual(info['gap_branch']['extra_floor'],40)
        self.assertEqual(gain,0.)
        self.assertFalse(e.camera_coverage.records)
        self.assertTrue(glide.aisle.pair_clear(e,path,info['survey_exit']))
        mid=np.mean([info['survey_exit']['via'],info['survey_exit']['end']],axis=0)
        e.map.free[tuple(e.map.world_to_grid([*mid,.32]))]=0
        e.grid=e.map.query_2d()
        e.plan_free=None
        self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
        self.assertEqual(e.selection_stats['status'],'SURVEY_EXIT_BLOCKED')

    def test_observe_from_junction_then_resume_inward(self):
        e=self.e
        q=(*e.pose[:2],math.pi/2)
        proposal=([tuple(e.pose),q,(-2.,1.75,q[2])],20.,self.base[2])
        def views(e,poses,stride):
            return [self.keys if p[2]>.65 else set() for p in poses]
        with patch.object(glide,'predict',side_effect=views):
            path,_,info=glide.watch_junction(e,proposal)
            self.assertEqual(path[1],q)
            self.assertEqual(path[2],path[0])
            self.assertGreater(path[-1][0],path[0][0])
            self.assertEqual(path[-1][1],0.)
            self.assertTrue(info['junction_watch'])
            self.assertTrue(glide.side_still_useful(e,path,True))
            self.assertFalse(e.camera_coverage.floor_records)
            e.camera_coverage.floor_records.update({k:3 for k in self.keys})
            self.assertFalse(glide.side_still_useful(e,path,True))
            self.assertIsNone(glide.watch_junction(e,proposal))

    def test_no_observation_without_clear_resumption(self):
        e=self.e
        proposal=([tuple(e.pose),(-2.,0.,1.57),(-2.,1.5,1.57)],20.,self.base[2])
        e.valid=lambda a,b: math.dist(a[:2],b[:2])<.01
        with patch.object(glide,'junction_gain',return_value=(80,35)):
            self.assertIsNone(glide.watch_junction(e,proposal))
            e.valid=lambda a,b: True
            e.last_side_look=e.now
            self.assertIsNone(glide.watch_junction(e,proposal))
            e.last_side_look=-100.
            proposal[2]['search_space']='through_portal'
            self.assertIsNone(glide.watch_junction(e,proposal))

    def test_redundant_branch_does_not_replace_a_straight(self):
        with patch.object(glide,'predict',side_effect=lambda e,poses,stride:[self.keys]*len(poses)):
            self.assertIsNone(glide.gap_branch(self.e,self.base,self.clear))
        with patch.object(glide,'predict',side_effect=self.views):
            self.e.now=227.
            self.assertIsNone(glide.gap_branch(self.e,self.base,self.clear))
            self.e.now=158.
            self.e.grid['overhead'].fill(True)
            self.assertIsNone(glide.gap_branch(self.e,self.base,self.clear))

    def test_early_arrival_after_fillets_keeps_verified_exit(self):
        e=self.e
        with patch.object(glide,'predict',side_effect=self.views):
            e.now=100.
            early=glide.gap_branch(e,self.base,self.clear)
            e.now=158.
            late=glide.gap_branch(e,self.base,self.clear)
            self.assertGreater(early[2]['gap_branch']['available_s'],125.)
            self.assertEqual(early[0],late[0])
            self.assertEqual(early[2]['survey_exit'],late[2]['survey_exit'])
            self.assertTrue(glide.aisle.pair_clear(e,early[0],early[2]['survey_exit']))
            e.now=100.
            e.boundary_trusted=False
            self.assertIsNone(glide.gap_branch(e,self.base,self.clear))
            self.assertFalse(e.camera_coverage.records)

    def test_cross_link_checks_stopping_distance_and_return_before_adoption(self):
        e=self.e
        via=(-.8,0.,0.)
        end=(-.8,1.65,math.pi/2)
        preview=glide.branch_exit(e,via,end,self.clear,80.)
        self.assertTrue(preview['cross_link'])
        last=preview['continuation']
        self.assertTrue(last['branch_return'])
        self.assertGreaterEqual(math.dist(end[:2],preview['end']),2*e.map.half_extents[1])
        self.assertIsNone(glide.branch_exit(e,via,end,self.clear,10.))
        e.pose=np.array(end)
        e.last_plan_info={'survey_exit':preview}
        with patch('exploration.visual_route.predict',side_effect=lambda e,p,stride:
                   [self.keys if abs(q[2])<1.2 else set() for q in p]):
            path,_,info=glide.aisle.paired_view(e,self.clear)
            self.assertEqual(info['branch_leg'],'link')
            self.assertEqual(tuple(path[-1][:2]),tuple(last['via']))
            middle=np.mean([last['via'],last['end']],axis=0)
            e.map.free[tuple(e.map.world_to_grid([*middle,.32]))]=0
            e.grid=e.map.query_2d()
            e.plan_free=None
            self.assertIsNone(glide.aisle.paired_view(e,self.clear))
            self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
            self.assertFalse(e.camera_coverage.records)


class LanePreview(unittest.TestCase):
    def test_exit_beyond_corner_must_be_safe_fresh_and_have_its_own_views(self):
        from exploration.planner import Explorer
        e=Explorer(dict(setup().cfg,camera_route='glide',map_extent_m=12.),(-.5,-2.8,0.))
        e.pose=np.array([2.5,2.8,math.pi])
        e.now=115.
        e.began=0.
        e.map.free.fill(1)
        e.map.support_hits.fill(3)
        e.grid=e.map.query_2d()
        e.boundary_trusted=True
        e.inferred_bounds=(-5.,5.,-5.,5.)
        e.camera_objective.targets.fill(True)
        clear=np.full(e.map.shape[:2],2.)
        keys={(x,0,-1) for x in range(35)}
        def views(e,poses,stride):
            return [keys if p[1]<1. else set() for p in poses]
        with patch.object(glide,'predict',side_effect=views):
            path,gain,info=glide.home_lane(e,clear)
            self.assertEqual(gain,0.)
            self.assertGreater(path[-1][1],2.)
            self.assertLess(info['survey_exit']['end'][1],1.)
            self.assertTrue(glide.aisle.pair_clear(e,path,info['survey_exit']))
            self.assertFalse(e.camera_coverage.records)
            e.camera_coverage.floor_records.update({k:3 for k in keys})
            self.assertIsNone(glide.home_lane(e,clear))
            e.camera_coverage.floor_records.clear()
            e.map.free[:,e.map.world_to_grid([0.,1.])[1],:]=0
            e.grid=e.map.query_2d()
            e.plan_free=None
            self.assertIsNone(glide.home_lane(e,clear))
