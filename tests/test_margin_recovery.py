"""Isolated front tracking-halo retreat tests, no simulator or furniture truth.

python tests/test_margin_recovery.py -v
The reported log supplies only pose and voxel coordinate for a constructed
all-observed fixture. Passing it is not a replay of missing 3-D map evidence.
"""
from pathlib import Path
import sys,unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from exploration.envelope_map import EnvelopeVoxelMap
from exploration.recovery import StopEvidence,plan_front_margin_retreat,validate_front_margin_retreat


class MarginRecoveryTests(unittest.TestCase):
    def fixture(self):
        pose=np.array([1.6863384844397875,-.07326675493910818,-.3732402595667143])
        # Crop the reported lattice without changing its voxel alignment.
        origin=np.array([-10.172096970066594,-10.019710679176185,-.2])+[10.,8.,0.]
        grid=EnvelopeVoxelMap(origin,.05,(80,80,32),profile='general_slow')
        grid.free.fill(1);grid.support_hits.fill(1)
        source=(46,39,5);grid.hits[source]=1
        direction=np.array([np.cos(pose[2]),np.sin(pose[2])])
        history=np.array([np.r_[pose[:2]-a*direction,pose[2]+.8] for a in np.linspace(.4,0.,81)])
        evidence=StopEvidence(.6,(0.,0.,0.),True,True)
        return grid,pose,history,evidence,source

    def test_reported_geometry_can_retreat_without_changing_evidence(self):
        g,p,h,e,source=self.fixture();before=[a.copy() for a in (g.hits,g.free,g.support_hits)]
        plan=plan_front_margin_retreat(g,p,h,e)
        self.assertTrue(plan,plan)
        self.assertAlmostEqual(np.linalg.norm(np.asarray(plan.goal)[:2]-p[:2]),.35)
        self.assertEqual(plan.source_voxels,(source,))
        samples=plan.diagnostics['validation']['samples']
        for a,b in zip(samples,samples[1:]):
            self.assertTrue(set(map(tuple,b['overlap_voxels'])).issubset(set(map(tuple,a['overlap_voxels']))))
            self.assertLessEqual(b['penetration_m'],a['penetration_m']+1e-9)
        self.assertEqual(samples[-1]['overlap_voxels'],[])
        self.assertTrue(g.check_pose(*plan.goal,current_pose=p))
        for a,b in zip(before,(g.hits,g.free,g.support_hits)):np.testing.assert_array_equal(a,b)
        self.assertEqual(plan.diagnostics['other_margins_retained']['tracking_xy'],0.)
        self.assertEqual(plan.diagnostics['other_margins_retained']['localization_xy'],.010)
        self.assertEqual(plan.diagnostics['other_margins_retained']['model_sampling_xy'],.005)
        self.assertAlmostEqual(plan.diagnostics['other_margins_retained']['yaw_radians'],np.pi/180)
        self.assertEqual(plan.diagnostics['other_margins_retained']['vertical'],.030)

    def test_requires_explicit_stopped_zero_command_and_no_contact(self):
        g,p,h,e,_=self.fixture()
        self.assertEqual(plan_front_margin_retreat(g,p,h).reason,'missing_explicit_stop_evidence')
        for evidence,reason in [
            (StopEvidence(.49,(0,0,0),True,True),'not_stopped'),
            (StopEvidence(.6,(.03,0,0),True,True),'not_stopped'),
            (StopEvidence(.6,(0,0,0),False,True),'contact_not_excluded'),
            (StopEvidence(.6,(0,0,0),True,False),'zero_command_hold_not_confirmed')]:
            self.assertEqual(plan_front_margin_retreat(g,p,h,evidence).reason,reason)

    def test_confirmed_source_is_refused(self):
        g,p,h,e,source=self.fixture();g.hits[source]=2
        self.assertEqual(plan_front_margin_retreat(g,p,h,e).reason,'confirmed_hit_not_eligible')

    def test_raw_and_side_conflicts_cannot_be_reset_as_tracking(self):
        for local in [(0.,0.,.30),(-.30,0.,.15),(0.,.25,.10)]:
            g,p,h,e,_=self.fixture()
            c,s=np.cos(p[2]),np.sin(p[2]);x,y,z=local
            index=tuple(g.world_to_grid([p[0]+c*x-s*y,p[1]+s*x+c*y,z]))
            g.hits[index]=1
            plan=plan_front_margin_retreat(g,p,h,e)
            self.assertFalse(plan,local)
            self.assertEqual(plan.reason,'not_exclusively_front_tracking_margin')

    def test_missing_history_cannot_be_replaced_by_planned_path(self):
        g,p,h,e,_=self.fixture()
        plan=plan_front_margin_retreat(g,p,np.array([p,p]),e)
        self.assertFalse(plan)
        self.assertEqual(plan.diagnostics['last_reason'],'retreat_not_in_driven_history')

    def test_unknown_behind_robot_is_not_authorized(self):
        g,p,h,e,_=self.fixture()
        back=np.array([np.cos(p[2]),np.sin(p[2])]);xy=p[:2]-.55*back
        g.free[tuple(g.world_to_grid([*xy,.30]))]=0
        plan=plan_front_margin_retreat(g,p,h,e)
        self.assertFalse(plan)
        self.assertEqual(plan.diagnostics['last_reason'],'normal_unknown')

    def test_missing_support_behind_robot_is_not_authorized(self):
        g,p,h,e,_=self.fixture();g.support_hits.fill(0);g._support_cache=None
        plan=plan_front_margin_retreat(g,p,h,e)
        self.assertFalse(plan)
        self.assertEqual(plan.diagnostics['last_reason'],'normal_unsupported')

    def test_new_occupied_behind_is_refused(self):
        g,p,h,e,_=self.fixture();back=np.array([np.cos(p[2]),np.sin(p[2])]);xy=p[:2]-.52*back
        g.hits[tuple(g.world_to_grid([*xy,.30]))]=1
        plan=plan_front_margin_retreat(g,p,h,e)
        self.assertFalse(plan)
        self.assertEqual(plan.diagnostics['last_reason'],'new_or_reappearing_occupied_voxel')

    def test_longest_valid_history_supported_distance_is_chosen(self):
        g,p,h,e,_=self.fixture()
        direction=np.array([np.cos(p[2]),np.sin(p[2])])
        history=np.array([np.r_[p[:2]-a*direction,p[2]+1.] for a in np.linspace(.13,0.,30)])
        plan=plan_front_margin_retreat(g,p,history,e)
        self.assertTrue(plan,plan)
        self.assertAlmostEqual(np.linalg.norm(np.asarray(plan.goal)[:2]-p[:2]),.20)

    def test_live_new_hit_after_planning_causes_revalidation_refusal(self):
        g,p,h,e,_=self.fixture();plan=plan_front_margin_retreat(g,p,h,e)
        direction=np.array([np.cos(p[2]),np.sin(p[2])]);xy=p[:2]-.52*direction
        g.hits[tuple(g.world_to_grid([*xy,.30]))]=1
        check=validate_front_margin_retreat(g,p,plan.goal,plan.source_voxels,h,e,
            start_pose=p,current_velocity=(0,0,0))
        self.assertFalse(check)
        self.assertEqual(check.reason,'new_or_reappearing_occupied_voxel')

    def test_validator_requires_current_velocity_and_retained_source(self):
        g,p,h,e,source=self.fixture();plan=plan_front_margin_retreat(g,p,h,e)
        check=validate_front_margin_retreat(g,p,plan.goal,plan.source_voxels,h,e,start_pose=p)
        self.assertEqual(check.reason,'missing_current_velocity')
        check=validate_front_margin_retreat(g,p,plan.goal,plan.source_voxels,h,e,start_pose=p,current_velocity=(0,0,0))
        self.assertTrue(check,check)
        self.assertEqual(check.overlap_voxels,(source,))
        self.assertGreater(check.penetration_m,0.)
        g.hits[source]=2
        check=validate_front_margin_retreat(g,p,plan.goal,plan.source_voxels,h,e,start_pose=p,current_velocity=(0,0,0))
        self.assertEqual(check.reason,'source_became_confirmed')

    def test_validator_rejects_forward_turn_side_or_fast_motion(self):
        g,p,h,e,_=self.fixture();plan=plan_front_margin_retreat(g,p,h,e)
        kwargs=dict(source_voxels=plan.source_voxels,history=h,evidence=e,start_pose=p,current_velocity=(-.08,0,0))
        turned=p.copy();turned[2]+=.03
        self.assertEqual(validate_front_margin_retreat(g,turned,plan.goal,**kwargs).reason,'recovery_heading_changed')
        sideways=p.copy();sideways[:2]+=.03*np.array([-np.sin(p[2]),np.cos(p[2])])
        self.assertEqual(validate_front_margin_retreat(g,sideways,plan.goal,**kwargs).reason,'recovery_side_motion')
        forward=p.copy();forward[:2]+=.02*np.array([np.cos(p[2]),np.sin(p[2])])
        self.assertEqual(validate_front_margin_retreat(g,forward,plan.goal,**kwargs).reason,'recovery_not_bounded_reverse')
        kwargs['current_velocity']=(-.12,0,0)
        self.assertEqual(validate_front_margin_retreat(g,p,plan.goal,**kwargs).reason,'recovery_velocity_out_of_bounds')

    def test_overlap_and_penetration_monotonic_across_calls(self):
        g,p,h,e,source=self.fixture();plan=plan_front_margin_retreat(g,p,h,e)
        direction=np.array([np.cos(p[2]),np.sin(p[2])]);cur=p.copy();cur[:2]-=.005*direction
        kwargs=dict(source_voxels=plan.source_voxels,history=h,evidence=e,start_pose=p,current_velocity=(-.08,0,0))
        first=validate_front_margin_retreat(g,p,plan.goal,**kwargs);self.assertTrue(first)
        second=validate_front_margin_retreat(g,cur,plan.goal,previous_voxels=first.overlap_voxels,
                                           previous_penetration=first.penetration_m,**kwargs)
        self.assertTrue(second,second)
        self.assertLessEqual(second.penetration_m,first.penetration_m)
        refused=validate_front_margin_retreat(g,p,plan.goal,previous_voxels=second.overlap_voxels,
                                            previous_penetration=second.penetration_m,**kwargs)
        self.assertFalse(refused)
        self.assertIn(refused.reason,('front_penetration_increases','new_or_reappearing_occupied_voxel'))

    def test_entire_voxel_not_only_center_must_be_forward(self):
        g,p,h,e,source=self.fixture()
        # Shift grid origin 2cm towards robot so the *centre* remains ahead of
        # raw front but part of this source cube overlaps the retained body.
        g.origin[0]-=.02
        plan=plan_front_margin_retreat(g,p,h,e)
        self.assertFalse(plan)
        self.assertEqual(plan.reason,'not_exclusively_front_tracking_margin')


if __name__=='__main__':unittest.main()
