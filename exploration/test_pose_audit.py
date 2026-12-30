import json,unittest
from pathlib import Path
import numpy as np
from .planner import Explorer


class PoseAuditTests(unittest.TestCase):
    def make(self):
        cfg=json.loads(Path(__file__).with_name('config.json').read_text())
        cfg.update(map_extent_m=4.,async_selection=False,coverage_metric='view_3d')
        e=Explorer(cfg,(0,0,0));e.map.free.fill(1);e.map.support_hits.fill(3)
        e.grid=e.map.query_2d();e.history=[[0.,0.,0.,0.]];e.selection_stats={}
        return e

    def test_safe_unvisited_pose_can_be_selected_without_fabricating_gain(self):
        e=self.make();clear=np.full(e.map.shape[:2],2.);old=e.map.free.copy()
        self.assertTrue(e._select_unvisited_view_pose(np.array([[.8,0.],[0.,.8]]),clear))
        self.assertEqual(e.selection_stats['status'],'SELECTED_VIEW_POSE_AUDIT')
        self.assertEqual(e.last_plan_info['predicted_information_m3'],0.)
        self.assertFalse(e.evidence.confirmed.any());self.assertIsNone(e.view_result)
        np.testing.assert_array_equal(e.map.free,old)
        self.assertTrue(all(e.valid(a,b) for a,b in zip(e.follower.path,e.follower.path[1:])))

    def test_visited_positions_do_not_repeat_forever(self):
        e=self.make();e.history.extend([[1.,.8,0.,0.],[2.,0.,.8,0.]])
        self.assertFalse(e._select_unvisited_view_pose(np.array([[.8,0.],[0.,.8]]),np.full(e.map.shape[:2],2.)))

    def test_unknown_pose_cannot_be_patrolled(self):
        e=self.make();e.map.free.fill(0);e.plan_free=None
        self.assertFalse(e._select_unvisited_view_pose(np.array([[.8,0.],[0.,.8]]),np.full(e.map.shape[:2],2.)))


if __name__=='__main__':unittest.main()
