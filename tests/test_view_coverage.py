"""Sensor-view metric regressions. Does not change any production file or scene.

Tests trust explicit per-fine-cell distinct-frame counters, exactly as the runtime
VoxelMap API promises. Fixtures are evidence cases, not a truth-guided planner.
"""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from exploration.view_coverage import ViewCoverage,infer_closed_interiors
from exploration.coverage import Candidate


def arrays(shape=(12,12,12)):
    return np.ones(shape,bool),np.zeros(shape,np.uint16),np.zeros(shape,np.uint16)


def shell(shape=(12,12,12),lo=2,hi=10):
    a=np.zeros(shape,bool)
    a[lo:hi,lo:hi,lo:hi]=True
    a[lo+1:hi-1,lo+1:hi-1,lo+1:hi-1]=False
    return a


class ViewCoverageTests(unittest.TestCase):
    def metric(self,**kwargs):
        parameters=dict(fine_resolution=.05,observation_resolution=.10)
        parameters.update(kwargs)
        return ViewCoverage(**parameters)

    def test_three_fine_distinct_frames_not_eight_one_vote_subcells(self):
        task,free,hit=arrays((2,2,2));free.fill(1)
        c=self.metric();r=c.check(task,free,hit,0,boundary_trusted=True,task_fixed=True)
        self.assertEqual(r.observed_fraction,0.)
        self.assertEqual(r.unknown_units,1)
        free[0,0,0]=3
        r=c.check(task,free,hit,1,boundary_trusted=True,task_fixed=True)
        self.assertEqual(r.observed_fraction,1.)
        self.assertEqual(r.observed_free_units,1)
        self.assertEqual(free[1,1,1],1)

    def test_return_surface_counts_without_ground_or_whole_column_free(self):
        task,free,hit=arrays((2,2,2));hit[0,0,0]=3
        c=self.metric()
        r=c.check(task,free,hit,0,boundary_trusted=True,task_fixed=True)
        self.assertEqual(r.observed_fraction,1.)
        self.assertEqual(r.observed_free_units,0)
        self.assertEqual(r.observed_return_units,1)
        self.assertFalse(r.complete)
        r=c.check(task,free,hit,5.,boundary_trusted=True,task_fixed=True)
        self.assertTrue(r.complete)
        self.assertFalse(free.any(),'return observation is not navigation FREE')

    def test_closed_shell_interior_explained_not_raw_observed(self):
        task,free,hit=arrays();barrier=shell();hit[barrier]=3
        inferred,diag=infer_closed_interiors(barrier,free>0,.05)
        self.assertTrue(inferred[5,5,5]);self.assertEqual(diag['accepted'],1)
        c=self.metric();m=c.evaluate_masks(task,free,hit)
        self.assertTrue(m['inferred'][2,2,2])
        self.assertFalse(m['observed'][2,2,2])
        r=c.check(task,free,hit,0,boundary_trusted=True,task_fixed=True)
        self.assertGreater(r.inferred_material_volume_m3,0.)
        self.assertGreater(r.explained_fraction,r.observed_fraction)
        self.assertFalse(r.report()['inferred_material_counts_as_raw_observation'])

    def test_open_tabletop_does_not_fill_space_below(self):
        task,free,hit=arrays((12,12,20))
        hit[2:10,2:10,14]=3
        c=self.metric();m=c.evaluate_masks(task,free,hit)
        self.assertFalse(m['inferred'].any())
        self.assertTrue(m['unknown'][2,2,2])
        self.assertTrue(m['observed'][2,2,7])
        self.assertEqual(m['closed_shell']['accepted'],0)

    def test_gap_in_shell_never_closed_by_coarsening(self):
        task,free,hit=arrays();barrier=shell();barrier[2,5,5]=False;hit[barrier]=3
        c=self.metric();m=c.evaluate_masks(task,free,hit)
        self.assertFalse(m['inferred'].any())
        self.assertTrue(m['unknown'][2,2,2])
        self.assertFalse(m['closed_shell']['morphological_closing'])

    def test_diagonal_background_crack_is_an_open_shell(self):
        barrier=shell();barrier[2,2,2]=False
        inferred,diag=infer_closed_interiors(barrier,np.zeros_like(barrier),.05)
        self.assertFalse(inferred.any())
        self.assertEqual(diag['accepted'],0)

    def test_any_real_free_inside_cavity_rejects_material_inference(self):
        task,free,hit=arrays();barrier=shell();hit[barrier]=3;free[5,5,5]=1
        inferred,diag=infer_closed_interiors(barrier,free>0,.05)
        self.assertFalse(inferred.any());self.assertEqual(diag['free_contradiction'],1)
        c=self.metric();m=c.evaluate_masks(task,free,hit)
        self.assertFalse(m['inferred'].any())
        self.assertTrue(m['unknown'][2,2,2])

    def test_surface_mixed_endpoint_voxel_is_not_interior_free_contradiction(self):
        # A measured occupied boundary cell can also be touched by the final
        # pre-return free-ray sample. Active confirmed occupancy remains the
        # boundary; only actual free evidence INSIDE the cavity contradicts it.
        barrier=shell();free=np.zeros_like(barrier);free[2,5,5]=True
        inferred,diag=infer_closed_interiors(barrier,free,.05)
        self.assertTrue(inferred[5,5,5]);self.assertEqual(diag['accepted'],1)
        free[5,5,5]=True
        inferred,diag=infer_closed_interiors(barrier,free,.05)
        self.assertFalse(inferred.any());self.assertEqual(diag['free_contradiction'],1)

    def test_historical_hit_cannot_reseal_cleared_active_occupancy(self):
        task,free,hit=arrays();barrier=shell();hit[barrier]=3
        active=barrier.copy();active[2,5,5]=False
        c=self.metric();m=c.evaluate_masks(task,free,hit,occupied=active)
        self.assertFalse(m['inferred'].any())

    def test_large_sealed_room_is_not_solid_furniture(self):
        barrier=shell((20,20,20),2,18)
        inferred,diag=infer_closed_interiors(barrier,np.zeros_like(barrier),.05,max_cavity_m3=.02)
        self.assertFalse(inferred.any());self.assertEqual(diag['too_large'],1)

    def test_unknown_behind_return_is_not_observed(self):
        task,free,hit=arrays((12,12,12));hit[4,:,:]=3;free[:4,:,:]=3
        c=self.metric();m=c.evaluate_masks(task,free,hit)
        self.assertTrue(m['unknown'][4,3,3])
        self.assertFalse(m['observed'][4,3,3]);self.assertFalse(m['inferred'].any())

    def test_known_boundary_and_five_second_stability_required(self):
        task,free,hit=arrays();free.fill(3);c=self.metric()
        r=c.check(task,free,hit,0,boundary_trusted=False)
        self.assertFalse(r.complete);self.assertIn('view_boundary_untrusted',r.reasons)
        r=c.check(task,free,hit,1,boundary_trusted=True,task_fixed=True)
        self.assertEqual(r.state,'STABILIZING')
        r=c.check(task,free,hit,5.9,boundary_trusted=True,task_fixed=True)
        self.assertFalse(r.complete)
        r=c.check(task,free,hit,6.,boundary_trusted=True,task_fixed=True)
        self.assertTrue(r.complete)

    def test_no_candidates_alone_cannot_complete_unknown_room(self):
        task,free,hit=arrays();c=self.metric()
        r=c.check(task,free,hit,0,boundary_trusted=True,task_fixed=True,candidates=())
        self.assertFalse(r.complete);self.assertIn('view_unknown_component_too_large',r.reasons)
        r=c.check(task,free,hit,26,boundary_trusted=True,task_fixed=True,candidates=())
        self.assertEqual(r.state,'PARTIAL_UNRESOLVED')

    def test_reachable_meaningful_candidate_blocks_completion(self):
        task,free,hit=arrays();free.fill(3);c=self.metric()
        r=c.check(task,free,hit,0,boundary_trusted=True,task_fixed=True,
                  candidates=[{'reachable':True,'gain_m3':.05}])
        self.assertFalse(r.complete);self.assertIn('view_meaningful_reachable_candidate',r.reasons)
        r=c.check(task,free,hit,10,boundary_trusted=True,task_fixed=True,
                  candidates=[Candidate(True,.10)])
        self.assertFalse(r.complete)

    def test_unreachable_does_not_delete_denominator(self):
        task,free,hit=arrays();free[:8]=3;c=self.metric()
        r=c.check(task,free,hit,0,boundary_trusted=True,task_fixed=True,
                  candidates=[{'reachable':False,'gain_m3':1.}])
        total=r.task_volume_m3
        task[:]=False;task[:8]=True
        r=c.check(task,free,hit,1,boundary_trusted=True,task_fixed=True)
        self.assertAlmostEqual(r.task_volume_m3,total)
        self.assertIn('view_task_shrink_rejected',r.reasons)
        self.assertFalse(r.complete)

    def test_important_unknown_ball_constraint_independent_of_fraction(self):
        task,free,hit=arrays((40,40,40));free.fill(3)
        free[16:24,16:24,16:24]=0
        c=self.metric(max_unknown_component_volume=1.)
        r=c.check(task,free,hit,0,boundary_trusted=True,task_fixed=True)
        self.assertGreater(r.explained_fraction,.97)
        self.assertIn('view_unknown_can_hide_important_object',r.reasons)
        self.assertFalse(r.complete)

    def test_long_thin_unknown_component_does_not_hide_in_high_fraction(self):
        task,free,hit=arrays((80,80,24));free.fill(3)
        free[2:78,40:42,10:12]=0
        c=self.metric(max_unknown_diameter=1.)
        r=c.check(task,free,hit,0,boundary_trusted=True,task_fixed=True)
        self.assertGreater(r.explained_fraction,.97)
        self.assertIn('view_unknown_component_too_large',r.reasons)

    def test_navigation_hold_not_exhausted_views(self):
        task,free,hit=arrays();c=self.metric()
        c.check(task,free,hit,0,boundary_trusted=True,task_fixed=True,navigation_hold='search_pending')
        r=c.check(task,free,hit,100,boundary_trusted=True,task_fixed=True,navigation_hold='search_pending')
        self.assertEqual(r.state,'EXPLORING')
        self.assertNotIn('view_unresolved_no_useful_safe_candidate',r.reasons)

    def test_timeout_partial_fault_aborted_neither_success(self):
        task,free,hit=arrays();free.fill(3)
        c=self.metric(timeout_seconds=2.)
        c.check(task,free,hit,0,boundary_trusted=True,task_fixed=True)
        r=c.check(task,free,hit,2,boundary_trusted=True,task_fixed=True)
        self.assertEqual(r.state,'PARTIAL_UNRESOLVED');self.assertFalse(r.complete)
        c=self.metric();r=c.check(task,free,hit,0,fault='lidar_stale')
        self.assertEqual(r.state,'ABORTED');self.assertFalse(r.complete)

    def test_material_change_restarts_confirmation_window(self):
        task,free,hit=arrays();free.fill(3);c=self.metric()
        c.check(task,free,hit,0,boundary_trusted=True,task_fixed=True)
        # Introduce an actually sealed cavity with no free contradiction and
        # preserve a fully explained task; the new inference resets stability.
        barrier=shell();inside=np.zeros_like(task);inside[3:9,3:9,3:9]=True
        free[barrier|inside]=0;hit[barrier]=3
        r=c.check(task,free,hit,4,boundary_trusted=True,task_fixed=True)
        self.assertEqual(r.state,'STABILIZING');self.assertEqual(r.stable_for_s,0.)
        r=c.check(task,free,hit,5,boundary_trusted=True,task_fixed=True)
        self.assertFalse(r.complete)

    def test_partial_task_weights_are_real_volume_not_padded_grid(self):
        task,free,hit=arrays((3,3,3));task[:]=False;task[2,2,2]=True;free[2,2,2]=3
        c=self.metric();r=c.check(task,free,hit,0,boundary_trusted=True,task_fixed=True)
        self.assertAlmostEqual(r.task_volume_m3,.05**3)
        self.assertAlmostEqual(r.observed_volume_m3,.05**3)
        self.assertEqual(r.observed_fraction,1.)

    def test_empty_task_never_complete_and_report_has_no_mask_arrays(self):
        task,free,hit=arrays();task[:]=False;c=self.metric()
        r=c.check(task,free,hit,0,boundary_trusted=True,task_fixed=True)
        self.assertFalse(r.complete);self.assertIn('empty_view_task',r.reasons)
        report=r.report()
        self.assertEqual(report['metric'],'sensor_view_coverage_v1')
        self.assertNotIn('unknown_mask',report)
        self.assertFalse(report['navigation_authorized_by_this_metric'])
        self.assertIsNone(report['raw_surface_diagnostics']['surface_fraction'])

    def test_inputs_nonmutating_and_validation(self):
        task,free,hit=arrays();free.fill(3);old=[a.copy() for a in (task,free,hit)]
        c=self.metric();c.check(task,free,hit,0,boundary_trusted=True,task_fixed=True)
        for a,b in zip((task,free,hit),old):np.testing.assert_array_equal(a,b)
        with self.assertRaises(ValueError):self.metric(observation_resolution=.075)
        with self.assertRaises(ValueError):c.check(task,free,hit,-1)
        with self.assertRaises(ValueError):c.evaluate_masks(task.astype(int),free,hit)
        with self.assertRaises(ValueError):c.evaluate_masks(task,free.astype(float),hit)


if __name__=='__main__':unittest.main()
