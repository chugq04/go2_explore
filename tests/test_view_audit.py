"""Finite sensor-map audit tests: no sampled shortlist may pretend to be exhaustive."""
from pathlib import Path
import sys,json,unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from exploration.planner import Explorer
from exploration.observable_coverage import ObservableContract
from exploration.view_audit import audit_reachable_views,qualified_evidence_id


def fixture():
    c=json.loads((ROOT/'exploration/config.json').read_text())
    c.update(map_extent_m=4.,task_bounds=[-.6,.6,-.6,.6],boundary_trusted=True,
             async_selection=False,coverage_period_s=0.)
    e=Explorer(c,(0,0,0));e.map.free.fill(1);e.map.free_scan_counts.fill(3);e.map.support_hits.fill(3)
    e.grid=e.map.query_2d();e.began=0.;e._candidate_gain=lambda xy,yaw=None:0.
    return e


def contract():return ObservableContract('test ray model',4.,.4,8,(0.,1.3),'test rectangle')


class AuditTests(unittest.TestCase):
    def test_complete_enumeration_keeps_all_evidence_unchanged(self):
        e=fixture();old=e.map.free.copy();a,detail=audit_reachable_views(e,contract(),10.)
        self.assertTrue(a.enumeration_complete)
        self.assertTrue(a.reachability_complete,detail)
        self.assertEqual(a.total_poses,3*3*8)
        self.assertEqual(a.known_safe_poses,a.total_poses)
        self.assertEqual(a.reachable_safe_poses,a.scored_reachable_poses)
        self.assertEqual(a.important_gain_count,0)
        np.testing.assert_array_equal(old,e.map.free)

    def test_budget_does_not_fake_unreachable_or_complete(self):
        e=fixture();a,detail=audit_reachable_views(e,contract(),0.)
        self.assertTrue(a.search_budget_exhausted)
        self.assertFalse(a.enumeration_complete)
        self.assertFalse(a.reachability_complete)
        self.assertEqual(a.known_occupied_poses,0)

    def test_unknown_candidate_poses_remain_explicit(self):
        e=fixture();e.map.free.fill(0)
        a,detail=audit_reachable_views(e,contract(),10.)
        self.assertTrue(a.enumeration_complete)
        self.assertGreater(a.unknown_poses,0)
        self.assertEqual(a.known_occupied_poses,0)

    def test_evidence_hash_changes_on_new_geometry_or_observation(self):
        e=fixture();one=qualified_evidence_id(e)
        e.map.hits[45,40,8]=1
        self.assertNotEqual(one,qualified_evidence_id(e))
        two=qualified_evidence_id(e);e.map.free_scan_counts[20,20,8]=0
        self.assertNotEqual(two,qualified_evidence_id(e))


if __name__=='__main__':unittest.main()
