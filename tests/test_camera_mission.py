import unittest
import numpy as np
from tests.test_forward_handoffs import make,result
from exploration.camera_coverage import CameraCoverage
from exploration.async_select import snapshot

class MissionTests(unittest.TestCase):
    def setUp(self):
        e=self.e=make();e.camera_coverage=CameraCoverage();e.goal=np.array([.7,0.,0.])
        e.pose=np.array([.35,0.,0.]);e.last_plan_info={'search_space':'forward_corridor'}
        e.follower.set_path([(0.,0.,0.),tuple(e.goal)])
        self.r=result(e,[tuple(e.goal),(1.3,0.,0.)],'prefetch')
        self.r['info']=dict(e.last_plan_info)
    def test_collinear_continuation(self):
        self.assertTrue(self.e._extend_straight(self.r))
        self.assertAlmostEqual(self.e.goal[0],1.3)
        self.assertTrue(self.e.last_plan_info['merged_straight'])
    def test_never_cut_a_bend(self):
        self.r['path'][-1]=(1.3,.2,0.)
        self.assertFalse(self.e._extend_straight(self.r))
    def test_new_blocker_prevents_merge(self):
        self.e.map.hits[tuple(self.e.map.world_to_grid([1.2,0.,.3]))]=1
        self.assertFalse(self.e._extend_straight(self.r))
    def test_no_frame_history_in_scoring_worker(self):
        e=self.e;e.camera_coverage.observe([[1.,0.,0.]],np.zeros(3),1.)
        other=snapshot(e).camera_coverage
        self.assertEqual(other.records,e.camera_coverage.records)
        self.assertEqual(other.frames,0);self.assertEqual(e.camera_coverage.frames,1)
        other.records.clear();self.assertTrue(e.camera_coverage.records)
