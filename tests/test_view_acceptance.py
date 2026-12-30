"""No rounded-up, averaged, manually assisted or unaudited view acceptance."""
import copy,unittest,json
import numpy as np
from tests.verify_view_coverage import judge


def fixture():
    evaluation=dict(surface=dict(matched_fraction=.99,distance_tolerance_m=.075),
        actual_free=dict(matched_fraction=.999,one_voxel_alignment_tolerance_m=.05,
                         missed=dict(ball_upper_diameter_m=.14,volume_m3=.01)),
        actual_ground=dict(matched_fraction=.99,declared_view_matched_fraction=.99))
    run=dict(run_state='PARTIAL_UNRESOLVED',reason='volume_unknown_remains',navigation_hold='current_pose_map_conflict',
        coverage_objective='view_3d',truth_used_for_planning=False,mode_events=[],
        view_coverage=dict(unknown_volume_m3=12.),physics_evaluation=dict(steps=1000,contacts=[],fell=False))
    return evaluation,run


class AcceptanceTests(unittest.TestCase):
    def test_independent_validation_does_not_relabel_online_volume_state(self):
        ev,run=fixture();original=copy.deepcopy(run);a=judge(ev,run)
        self.assertEqual(a['state'],'OFFLINE_SIMULATION_VIEW_COVERAGE_VALIDATED')
        self.assertEqual(a['online_run_state_unchanged'],'PARTIAL_UNRESOLVED')
        self.assertFalse(a['online_completion_certified']);self.assertFalse(a['whole_volume_complete_claimed'])
        self.assertEqual(run,original)

    def test_ground_just_below_threshold_cannot_be_rounded_or_averaged(self):
        ev,run=fixture();ev['actual_ground']['matched_fraction']=.9699283448842946
        self.assertEqual(judge(ev,run)['state'],'NOT_VALIDATED')

    def test_large_free_blind_region_blocks_high_overall_fraction(self):
        ev,run=fixture();ev['actual_free']['missed']['ball_upper_diameter_m']=.30
        self.assertEqual(judge(ev,run)['state'],'NOT_VALIDATED')
        ev['actual_free']['missed']=dict(ball_upper_diameter_m=.14,volume_m3=.031)
        self.assertEqual(judge(ev,run)['state'],'NOT_VALIDATED')

    def test_missing_safety_manual_or_truth_input_each_rejects(self):
        for change in ({'physics_evaluation':None},{'truth_used_for_planning':True},
                       {'mode_events':[dict(mode='manual')]},
                       {'physics_evaluation':dict(steps=1000,contacts=[['foot','cabinet']],fell=False)}):
            ev,run=fixture();run.update(change)
            self.assertEqual(judge(ev,run)['state'],'NOT_VALIDATED')

    def test_numpy_evaluation_scalars_produce_json_safe_checks(self):
        ev,run=fixture();ev['surface']['matched_fraction']=np.float64(.99)
        ev['actual_free']['missed']['ball_upper_diameter_m']=np.float64(.14)
        result=judge(ev,run)
        json.dumps(result)
        self.assertTrue(all(type(v) is bool for v in result['checks'].values()))

    def test_nan_cannot_pass(self):
        ev,run=fixture();ev['surface']['matched_fraction']=float('nan')
        self.assertEqual(judge(ev,run)['state'],'NOT_VALIDATED')


if __name__=='__main__':unittest.main()
