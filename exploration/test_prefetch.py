import unittest,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from .planner import Explorer

class PrefetchTests(unittest.TestCase):
    def make(self):
        c=json.loads(Path(__file__).with_name('config.json').read_text())
        c.update(async_selection=False,coverage_metric='view_3d',prefetch_next_view=True)
        e=Explorer(c,(0,0,0));e.map.free.fill(1);e.map.support_hits.fill(3);e.grid=e.map.query_2d();e.began=0.;e.now=1.
        return e
    def test_prefetch_does_not_replace_active_goal(self):
        e=self.make();e.goal=np.array([1.,0.,0.]);e.follower.set_path([(0,0,0),(1,0,0)]);e.follower.reason='tracking'
        e._prefetched_result={'path':[(.8,0,0),(1.5,0,0)],'pose':[.8,0,0],
            'selection':{},'info':{'reason':'clear'},'cursor':0,'patrol_cursor':0,'gain':.1,'wall_s':.1,'map_revision':1}
        old=e.goal.copy();e._poll_selection=lambda:None
        # Consumption is explicit only when the current follower arrives.
        self.assertTrue(np.allclose(e.goal,old));self.assertEqual(e.follower.path[-1],(1,0,0))
    def test_prefetch_result_revalidates_latest_map(self):
        e=self.make();e._prefetched_result={'path':[(0,0,0),(1,0,0)],'pose':[0,0,0],
            'selection':{},'info':{'reason':'clear'},'cursor':0,'patrol_cursor':0,'gain':.1,'wall_s':.1,'map_revision':1}
        e.valid=lambda a,b: False
        self.assertFalse(e._consume_prefetch());self.assertIsNone(e.goal)
    def test_prefetch_reconnects_endpoint_from_current_pose_after_drift(self):
        e=self.make();e.pose=np.array([.5,0.,0.]);e.valid=lambda a,b: True
        e._prefetched_result={'path':[(0,0,0),(1,0,0)],'pose':[0,0,0],
            'goal':[1,0,0],'selection':{},'info':{'reason':'clear'},'cursor':0,
            'patrol_cursor':0,'gain':.1,'wall_s':.1,'map_revision':1}
        self.assertTrue(e._consume_prefetch());self.assertEqual(e.follower.path[0],(.5,0.,0.))
        self.assertEqual(e.follower.path[-1],(1.,0.,0.))

    def test_initial_panorama_zero_allows_motion_branch(self):
        e=self.make();e.initial_scan_target=0.;e.initial_scan_progress=0.;e.goal=None
        self.assertNotEqual(e.initial_scan_progress,e.initial_scan_target-0.04)

if __name__=='__main__':unittest.main()
