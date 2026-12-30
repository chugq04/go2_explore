"""Conditional finite-view saturation is separate from whole-volume success."""
from dataclasses import replace
from pathlib import Path
import sys,unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from exploration.observable_coverage import ObservableCoverage,ObservableContract,ViewAudit


def contract(**changes):
    args=dict(sensor_model='MID360 measured directions + calibrated mounting',range_m=6.,
              pose_spacing_m=.20,yaw_bins=8,height_band_m=(0.,2.5),
              body_model_id='Go2 general_slow declared frozen hash',
              collision_resolution_m=.05,observation_resolution_m=.10,gain_threshold_m3=.001)
    args.update(changes);return ObservableContract(**args)


def audit(**changes):
    args=dict(evidence_id='qualified-A',total_poses=100,known_safe_poses=40,
        known_occupied_poses=60,outside_task_poses=0,unknown_poses=0,unsupported_poses=0,
        reachable_safe_poses=35,scored_reachable_poses=35,enumeration_complete=True,
        reachability_complete=True,scoring_complete=True,best_gain_m3=0.)
    args.update(changes);return ViewAudit(**args)


def check(c,t=0.,**changes):
    args=dict(now=t,boundary_trusted=True,task_extent_complete=True,evidence_id='qualified-A',
        audit=audit(),surface_progress_id='surface-A',remaining_unknown_volume_m3=5.95,
        observed_surface_units=3000,path_support_complete=True)
    args.update(changes);return c.check(**args)


class ObservableTests(unittest.TestCase):
    def test_complete_only_after_stable_five_seconds_and_retains_unknown(self):
        c=ObservableCoverage(contract())
        self.assertEqual(check(c,0).state,'STABILIZING')
        self.assertFalse(check(c,4.99).complete)
        r=check(c,5.)
        self.assertTrue(r.complete);self.assertEqual(r.state,'OBSERVABLE_VIEW_COMPLETE')
        self.assertEqual(r.remaining_unknown_volume_m3,5.95)
        self.assertFalse(r.report()['whole_volume_complete'])
        self.assertFalse(r.report()['unknown_volume_erased'])
        self.assertTrue(r.report()['requires_independent_truth_surface_blindzone_acceptance'])

    def test_unknown_boundary_cannot_finish_with_no_actions(self):
        c=ObservableCoverage(contract())
        r=check(c,0,boundary_trusted=False)
        self.assertIn('observable_boundary_untrusted',r.reasons)
        self.assertFalse(check(c,100,boundary_trusted=False).complete)

    def test_incomplete_room_extent_blocks_even_trusted_local_patch(self):
        c=ObservableCoverage(contract());r=check(c,task_extent_complete=False)
        self.assertIn('observable_task_extent_incomplete',r.reasons)

    def test_hidden_room_and_unverified_portal_block(self):
        c=ObservableCoverage(contract())
        r=check(c,unknown_boundary_interfaces=1,unverified_portals=1)
        self.assertIn('observable_unknown_room_interface',r.reasons)
        self.assertIn('observable_unverified_portal',r.reasons)
        self.assertFalse(r.complete)

    def test_important_external_blind_spot_cannot_be_waived_by_tiny_gain(self):
        c=ObservableCoverage(contract())
        r=check(c,important_visible_blind_regions=1,audit=audit(best_gain_m3=.00001))
        self.assertFalse(r.complete)
        self.assertIn('observable_important_external_blind_region',r.reasons)

    def test_actual_important_gain_blocks_independent_of_threshold(self):
        c=ObservableCoverage(contract())
        r=check(c,audit=audit(important_gain_count=1,best_gain_m3=0.))
        self.assertIn('observable_critical_gain_remains',r.reasons)

    def test_useful_gain_requires_more_observation(self):
        c=ObservableCoverage(contract());r=check(c,audit=audit(best_gain_m3=.001))
        self.assertIn('observable_useful_reachable_view_remains',r.reasons)

    def test_surface_progress_and_evidence_changes_restart_stability(self):
        c=ObservableCoverage(contract());check(c,0)
        r=check(c,4.,surface_progress_id='surface-B')
        self.assertFalse(r.complete);self.assertEqual(r.stable_for_s,0.)
        r=check(c,8.,surface_progress_id='surface-B',evidence_id='qualified-B',audit=audit(evidence_id='qualified-B'))
        self.assertFalse(r.complete);self.assertEqual(r.stable_for_s,0.)
        self.assertTrue(check(c,13.,surface_progress_id='surface-B',evidence_id='qualified-B',audit=audit(evidence_id='qualified-B')).complete)

    def test_stale_snapshot_never_certifies_current_map(self):
        c=ObservableCoverage(contract());r=check(c,evidence_id='qualified-new',audit=audit())
        self.assertIn('observable_audit_stale',r.reasons)
        self.assertFalse(r.complete)

    def test_candidates_not_all_enumerated_is_not_no_frontier_completion(self):
        c=ObservableCoverage(contract());r=check(c,audit=audit(enumeration_complete=False))
        self.assertIn('observable_enumeration_incomplete',r.reasons)

    def test_classification_total_must_account_for_every_pose(self):
        c=ObservableCoverage(contract());r=check(c,audit=audit(total_poses=101))
        self.assertIn('observable_pose_accounting_incomplete',r.reasons)

    def test_unknown_pose_not_assumed_occupied_or_unreachable(self):
        c=ObservableCoverage(contract());r=check(c,audit=audit(known_occupied_poses=59,unknown_poses=1))
        self.assertIn('observable_unclassified_unknown_poses',r.reasons)
        self.assertFalse(r.complete)

    def test_support_unknown_and_unchecked_paths_block(self):
        c=ObservableCoverage(contract());r=check(c,path_support_complete=False,
            audit=audit(known_occupied_poses=59,unsupported_poses=1))
        self.assertIn('observable_path_support_incomplete',r.reasons)
        self.assertIn('observable_unsupported_candidate_poses',r.reasons)

    def test_astar_budget_and_unfinished_component_search_block(self):
        c=ObservableCoverage(contract());r=check(c,audit=audit(search_budget_exhausted=True,reachability_complete=False))
        self.assertIn('observable_search_budget_exhausted',r.reasons)
        self.assertIn('observable_reachability_search_incomplete',r.reasons)

    def test_every_reachable_heading_must_be_scored(self):
        c=ObservableCoverage(contract());r=check(c,audit=audit(scored_reachable_poses=34))
        self.assertIn('observable_view_scoring_incomplete',r.reasons)
        self.assertFalse(r.complete)

    def test_zero_reachable_views_not_vacuous_complete(self):
        c=ObservableCoverage(contract());r=check(c,audit=audit(reachable_safe_poses=0,scored_reachable_poses=0))
        self.assertIn('observable_reachable_component_invalid',r.reasons)

    def test_current_pose_conflict_and_navigation_hold_block(self):
        c=ObservableCoverage(contract());r=check(c,navigation_hold='map_conflict',audit=audit(unsafe_current_pose=True))
        self.assertIn('observable_current_pose_conflict',r.reasons)
        self.assertIn('observable_navigation_hold:map_conflict',r.reasons)

    def test_no_external_surface_observation_never_complete(self):
        c=ObservableCoverage(contract());r=check(c,observed_surface_units=0)
        self.assertIn('observable_no_external_surface_observation',r.reasons)

    def test_deadline_is_partial_fault_is_abort(self):
        c=ObservableCoverage(contract(),timeout_seconds=2.);check(c,0)
        r=check(c,2.)
        self.assertEqual(r.state,'PARTIAL_UNRESOLVED');self.assertFalse(r.complete)
        c=ObservableCoverage(contract());r=check(c,fault='stale_lidar')
        self.assertEqual(r.state,'ABORTED');self.assertFalse(r.complete)

    def test_terminal_return_or_later_failure_does_not_rewrite_view_result(self):
        c=ObservableCoverage(contract());check(c,0);r=check(c,5.)
        self.assertTrue(r.complete)
        later=check(c,6.,fault='return_failed')
        self.assertEqual(later,r)
        self.assertTrue(later.report()['return_success_not_claimed'])

    def test_explicit_model_and_physical_scales_are_reported(self):
        c=ObservableCoverage(contract());r=check(c)
        d=r.report();self.assertEqual(d['contract']['pose_spacing_m'],.2)
        self.assertEqual(d['contract']['yaw_bins'],8)
        self.assertEqual(d['metric'],'observable_view_saturation_v1')
        self.assertIn('discrete',d['completion_claim'])

    def test_invalid_inputs_and_time_reversal_are_rejected(self):
        with self.assertRaises(ValueError):contract(gain_threshold_m3=0.)
        with self.assertRaises(ValueError):contract(sensor_model='')
        with self.assertRaises(ValueError):audit(best_gain_m3=-1.)
        c=ObservableCoverage(contract());check(c,1.)
        with self.assertRaises(ValueError):check(c,0.)
        with self.assertRaises(ValueError):check(c,2.,remaining_unknown_volume_m3=-1.)


if __name__=='__main__':unittest.main()
