"""No simulator. Check admission and evidence separately for residual turns."""
import unittest
from unittest.mock import patch

import numpy as np

from exploration import glide, residual_views as turns
from exploration.async_select import snapshot
from tests.test_glide import fixture
from tests.test_forward_handoffs import result


def missing_views(e,poses,stride):
    keys={(x,y,-1) for x in range(-5,5) for y in range(5)}
    return [keys if p[2]>.7 else set() for p in poses]


class Turns(unittest.TestCase):
    def setUp(self):
        e,self.base,self.clear=fixture()
        self.e=e
        e.camera_objective.targets.fill(True)
        e.last_active_motion=e.now-2.
        e.goal=None
        e.follower.set_path([])

    def test_ledger_counts_and_pending_exclusion(self):
        e=self.e
        e.grid['overhead'].fill(True)
        a=tuple(e.pose)
        b=(*a[:2],1.25)
        e.camera_coverage.floor_records={(0,0,-1):3,(1,0,0):2,(1,0,-1):1}
        with patch.object(turns,'predict',side_effect=missing_views):
            self.assertEqual(next(turns.gains(e,a,[b])),(49,49,49,1))
            e.follower.set_path([a,b,a])
            worker=snapshot(e,a)
            self.assertEqual(next(turns.gains(worker,a,[b])),(0,0,0,0))
            self.assertIsNone(turns.waiting(worker))
        self.assertEqual(len(e.camera_coverage.floor_records),3)

    def test_wait_and_live_pivot_no_translation(self):
        e=self.e
        with patch.object(turns,'predict',side_effect=missing_views):
            path,gain,info=turns.waiting(e)
            self.assertEqual(gain,50.)
            r=dict(result(e,path),info=info)
            e.pose[0]+=.10
            self.assertTrue(e._apply_selection_result(r),e.selection_stats)
            self.assertEqual([p[:2] for p in e.follower.path],[tuple(e.pose[:2])]*2)
            self.assertFalse(e.camera_coverage.floor_records)
            self.assertIsNone(turns.waiting(e))
            self.assertTrue(e.selection_events[-1]['accepted'])
            self.assertFalse(snapshot(e).selection_events)
            e.camera_coverage.floor_records[(0,0,0)]=3
            e.follower.index=2
            glide.end_count(e)
            self.assertTrue(info['residual_view']['finished'])
            self.assertEqual(info['residual_view']['new_floor'],1)

    def test_recheck_observed_mask_unknown_and_time(self):
        e=self.e
        with patch.object(turns,'predict',side_effect=missing_views):
            path,_,info=turns.waiting(e)
            r=dict(result(e,path),info=info)
            e.camera_objective.targets.fill(False)
            self.assertFalse(e._apply_selection_result(r))
            self.assertEqual(e.selection_events[-1]['status'],'RESIDUAL_SWEEP_STALE')
            e.camera_objective.targets.fill(True)
            self.assertTrue(turns.fresh(e,path))
            self.assertFalse(turns.fresh(e,[path[0],(0.,0.,path[1][2])]))
            e.now=239.
            self.assertFalse(turns.fresh(e,path))
            e.now=45.
            e.start_region=None  # test outside the configured known launch disk
            e.map.free.fill(0)
            e.plan_free=None
            self.assertFalse(turns.fresh(e,path))
            self.assertIsNone(e.goal)

    def test_eligibility(self):
        e=self.e
        with patch.object(turns,'predict',side_effect=missing_views):
            for key,v in [('last_active_motion',None),('last_active_motion',44.),
                          ('manual',True),('fault','error'),('navigation_hold','manual_control'),
                          ('boundary_trusted',False),('last_residual',34.)]:
                with patch.object(e,key,v):
                    self.assertIsNone(turns.waiting(e),key)
            e.history=[(0.,*e.pose[:2],a) for a in np.arange(-3.14,3.15,.09)]
            self.assertIsNone(turns.waiting(e))

    def test_revisit_preserves_committed_legs_and_non_repeats(self):
        e=self.e
        e.now=182.
        with patch.object(turns,'predict',side_effect=missing_views):
            self.assertIsNone(turns.before_revisit(e,self.base))
            e.history=[(0.,x,0.,0.) for x in np.arange(-.7,1.1,.05)]
            alt=turns.before_revisit(e,self.base)
            self.assertEqual(alt[2]['residual_view']['trigger'],'revisit')
            for key in ('portal','side_observation','survey_exit','survey_followup','earlier_bend_m'):
                with patch.dict(self.base[2],{key:True}):
                    self.assertIsNone(turns.before_revisit(e,self.base))

    def test_no_stale_goal_in_empty_result_log(self):
        e=self.e
        r=dict(result(e,self.base[0]),path=[],info=self.base[2])
        self.assertFalse(e._apply_selection_result(r))
        self.assertIsNone(e.selection_events[-1]['goal'])
        self.assertIsNone(e.selection_events[-1]['proposed'])

    def test_second_look_needs_both_direction_and_hits(self):
        e=self.e
        e.side_looks=1
        with patch.object(glide,'additional_floor',return_value=[4]*4):
            with patch.object(glide,'lateral_gaps',return_value=[140]*4):
                path,_,info=glide.side_look(e,self.base,self.clear)
                self.assertIn('side_observation',info)
                self.assertTrue(glide.side_still_useful(e,path))
            with patch.object(glide,'lateral_gaps',return_value=[50]*4):
                self.assertFalse(glide.side_still_useful(e,path))
            with patch.object(glide,'additional_floor',return_value=[0]*4):
                with patch.object(glide,'lateral_gaps',return_value=[140]*4):
                    self.assertFalse(glide.side_still_useful(e,path))

    def test_second_look_on_short_leg_preserves_exit(self):
        e=self.e
        e.side_looks=1
        end=(e.pose[0]+.9,0.,0.)
        self.base[0][-1]=end
        with patch.object(glide,'additional_floor',return_value=[17]*4):
            path,_,info=glide.side_look(e,self.base,self.clear)
            self.assertEqual(path[-1],end)
            self.assertIn('side_observation',info)
            self.assertTrue(glide.side_still_useful(e,path))
            self.assertTrue(all(e.valid(a,b) for a,b in zip(path,path[1:])))
            e.grid['overhead'].fill(True)
            self.assertIs(glide.side_look(e,self.base,self.clear),self.base)

    def test_short_junction_requires_parallel_exit_and_braking(self):
        e=self.e
        e.start=np.array([1.8,0.,0.])
        e.pose=np.array([-2.,0.,0.])
        e.now=158.
        short=([tuple(e.pose),(-1.1,0.,0.)],0.,self.base[2])
        keys={(x,y,-1) for x in range(5) for y in range(8)}
        def views(e,poses,stride):
            return [keys if p[1]>1. else set() for p in poses]
        with patch.object(glide,'predict',side_effect=views):
            with patch.object(glide,'branch_exit',return_value=None):
                self.assertIsNone(glide.gap_branch(e,short,self.clear))
            path,_,info=glide.gap_branch(e,short,self.clear)
            self.assertLessEqual(path[-1][0],short[0][-1][0])
            self.assertTrue(info['survey_exit']['continuation']['continuation']['branch_return'])
            self.assertTrue(glide.aisle.pair_clear(e,path,info['survey_exit']))
            self.assertFalse(e.camera_coverage.records)
            with patch.object(glide.aisle,'pair_clear',return_value=False):
                self.assertIsNone(glide.gap_branch(e,short,self.clear))

    def test_side_corridor_needs_parallel_return_and_fresh_targets(self):
        e=self.e
        e.start=np.array([-1.5,-1.4,0.])
        e.pose=np.array([-1.5,1.,-np.pi/2])
        e.now=145.
        leg=([tuple(e.pose),(-1.5,1.,0.),(1.4,1.,0.)],0.,self.base[2])
        with patch.object(turns,'route_gains',side_effect=lambda e,p,legs:[(65,10,4,8)]*len(legs)):
            path,gain,info=glide.closed_detour(e,leg,self.clear)
            self.assertTrue(info['survey_exit']['continuation']['branch_return'])
            self.assertTrue(glide.aisle.pair_clear(e,path,info['survey_exit']))
            self.assertEqual(gain,65.)
            self.assertIsNone(e.goal)
            self.assertFalse(e.camera_coverage.records)
            with patch.object(glide,'branch_exit',return_value=None):
                self.assertIsNone(glide.closed_detour(e,leg,self.clear))
            with patch.dict(leg[2],{'survey_followup':True}):
                self.assertIsNone(glide.closed_detour(e,leg,self.clear))
            with patch.object(e,'now',220.):
                self.assertIsNone(glide.closed_detour(e,leg,self.clear))
            with patch.object(e,'valid',return_value=False):
                self.assertIsNone(glide.closed_detour(e,leg,self.clear))
        with patch.object(turns,'route_gains',side_effect=lambda e,p,legs:[(0,0,0,0)]*len(legs)):
            self.assertIsNone(glide.closed_detour(e,leg,self.clear))

    def test_keep_approach_needs_clear_braking_and_room(self):
        e=self.e
        e.goal=np.array([0.,0.,0.])
        e.inferred_bounds=(-3.,3.,-3.,3.)
        axis=np.array([1.,0.])
        current=tuple(e.pose)
        def keep():
            return glide.aisle.keep_approach(e,current,axis)
        self.assertTrue(keep())
        with patch.object(e,'valid',side_effect=[True,False]):
            self.assertFalse(keep())
        with patch.object(e,'boundary_trusted',False):
            self.assertFalse(keep())
        with patch.object(e,'now',150.):
            self.assertFalse(keep())
        with patch.dict(e.cfg,{'camera_route':'flow'}):
            self.assertFalse(keep())
        with patch.object(e,'inferred_bounds',(-3.,1.,-3.,3.)):
            self.assertFalse(keep())
        e.grid['overhead'].fill(True)
        self.assertFalse(keep())
        self.assertFalse(e.follower.path)
        self.assertFalse(e.camera_coverage.records)

    def test_keep_approach_only_vetoes_cut_and_does_not_extend(self):
        e=self.e
        e.goal=np.zeros(3)
        e.follower.set_path([(-2.,0.,0.),tuple(e.goal)])
        e.inferred_bounds=(-3.,3.,-3.,3.)
        e.pose=np.array([-1.15,0.,0.])
        e.last_command=np.array([.15,0.,0.])
        leg=[(-.5,0.,0.),(-.5,0.,np.pi/2),(-.5,1.5,np.pi/2)]
        r=dict(result(e,leg,'prefetch'),info=dict(original_vertex=e.goal.tolist(),earlier_bend_m=.50))
        self.assertFalse(glide.aisle.adopt_bend(e,r))
        self.assertEqual(e.corners.events[-1]['event'],'keep_approach')
        self.assertEqual(e.follower.path[-1],(0.,0.,0.))
        self.assertEqual(tuple(e.goal),(0.,0.,0.))
        e.now=155.
        self.assertTrue(glide.aisle.adopt_bend(e,r))
        self.assertEqual(tuple(e.goal),leg[0])

    def test_detour_rejected_before_first_mixed_command(self):
        from tests.test_curve import setup
        e=setup()
        e.cfg['camera_route']='glide'
        e.now=214.
        # The request would fit now, but the nominal exit is in the last
        # 22 seconds and faces away from the launch position.
        self.assertFalse(glide.near_home_detour(e,e._prefetched_result['path']))
        cmd=e.corners.command(e)
        self.assertFalse(cmd[0] and cmd[2])
        self.assertIsNone(e.corners.active)
        self.assertEqual(e.corners.events[-1]['reason'],'defer_home_detour')
        self.assertEqual(tuple(e.goal),(0.,0.,0.))

    def test_drift_correction_needs_growing_error_and_valid_rotation(self):
        e=self.e
        f=e.follower
        def follow(offset=.12,yaw=.04,mode='approach',safe=True):
            f.set_path([(-1.,0.,0.),(3.,0.,0.)])
            f.last_speed_mode=mode
            return f.command((0.,offset,yaw),lambda p,q:safe,cruise_ok=lambda p:False)
        self.assertFalse(f.guard_slow_drift)  # fixture is originally a flow controller
        self.assertEqual(follow(),(.15,0.,0.))
        f.guard_slow_drift=True
        for sign in (1,-1):
            speed,_,rate=follow(.12*sign,.04*sign)
            self.assertEqual(speed,0.)
            self.assertLess(rate*sign,0.)
            self.assertLessEqual(abs(rate),e.cfg['yaw_speed_rps'])
        self.assertEqual(follow(yaw=-.04),(.15,0.,0.))
        self.assertEqual(follow(offset=.02),(.15,0.,0.))
        self.assertEqual(follow(mode='fast'),(.15,0.,0.))
        self.assertEqual(follow(safe=False),(0.,0.,0.))
        self.assertEqual(f.reason,'unsafe_swept_horizon')

    def test_costly_departure_only_defers_late_outbound_legs(self):
        e=self.e
        path,_,info=self.base
        e.now=209.
        path[-1]=(2.7,0.,0.)
        self.assertTrue(turns.costly_departure(e,path,info))
        for key in ('portal','survey_exit','survey_followup','earlier_bend_m'):
            self.assertFalse(turns.costly_departure(e,path,dict(info,**{key:True})))
        self.assertFalse(turns.costly_departure(e,path,dict(search_space='homeward_camera_view')))
        self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
        self.assertEqual(e.selection_stats['status'],'DEFER_LATE_DEPARTURE')
        self.assertIsNone(e.goal)
        e.now=120.
        self.assertFalse(turns.costly_departure(e,path,info))
        e.now=230.
        e.pose=np.array([2.7,0.,np.pi])
        self.assertFalse(turns.costly_departure(e,list(reversed(path)),info))

    def test_surface_only_branch_needs_verified_way_out(self):
        e=self.e
        e.start=np.array([1.8,0.,0.])
        e.pose=np.array([-2.,0.,0.])
        e.now=158.
        path=([tuple(e.pose),(.1,0.,0.)],0.,self.base[2])
        keys={(x,y,4) for x in range(8) for y in range(8)}
        def surfaces(e,poses,stride):
            return [keys if p[1]>1. else set() for p in poses]
        with patch.object(glide,'predict',side_effect=surfaces):
            with patch.object(glide,'branch_exit',return_value=None):
                self.assertIsNone(glide.gap_branch(e,path,self.clear))
            _,_,info=glide.gap_branch(e,path,self.clear)
            self.assertEqual(info['gap_branch']['extra_floor'],0)
            self.assertTrue(info['survey_exit']['continuation']['continuation']['branch_return'])
            self.assertFalse(e.camera_coverage.nonfloor_records)


if __name__=='__main__':
    unittest.main()
