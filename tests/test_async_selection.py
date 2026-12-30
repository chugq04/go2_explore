"""Asynchronous planning snapshots never authorize commands against an old map."""
from pathlib import Path
import sys,json,time,unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from exploration.planner import Explorer
from exploration.async_select import snapshot,AsyncSelector


def make():
    c=json.loads((ROOT/'exploration/config.json').read_text())
    c.update(map_extent_m=4.,async_selection=False,coverage_period_s=0.)
    e=Explorer(c,(0.,0.,0.));e.map.free.fill(1);e.map.support_hits.fill(1)
    e.grid=e.map.query_2d();e.began=0.;e.now=1.
    return e


class AsyncTests(unittest.TestCase):
    def test_snapshot_does_not_share_mutable_evidence_or_paths(self):
        e=make();s=snapshot(e)
        e.map.hits[40,40,10]=1;e.map.free[40,40,10]=0
        e.history.append([2.,0.,0.,0.]);e.failed.append((1.,1.,0.,2.))
        self.assertEqual(s.map.hits[40,40,10],0)
        self.assertEqual(s.map.free[40,40,10],1)
        self.assertFalse(s.history);self.assertFalse(s.failed)

    def test_worker_result_stays_guarded_by_latest_map(self):
        e=make();selector=AsyncSelector()
        try:
            self.assertTrue(selector.submit(e))
            self.assertFalse(selector.submit(e))
            deadline=time.perf_counter()+20.;result=None
            while result is None and time.perf_counter()<deadline:
                result=selector.poll()
                if result is None:time.sleep(.01)
            self.assertIsNotNone(result);self.assertIsNone(result['error'])
            self.assertTrue(result['path'])
            e._selector=selector
            # The caller's current evidence changes while the worker planned.
            cell=tuple(e.map.world_to_grid([.1,0.,.3]));e.map.hits[cell]=1
            e.follower.set_path(result['path']);e.goal=np.array(result['path'][-1])
            e.grid=e.map.query_2d()
            self.assertEqual(e.tick(2.),(0.,0.,0.))
            self.assertEqual(e.navigation_hold,'current_pose_map_conflict')
        finally:selector.close();e._selector=None

    def test_no_worker_fork_or_live_map_reference(self):
        e=make();s=snapshot(e)
        self.assertIsNone(s._selector)
        self.assertEqual(len(s.raw_observations),0)
        self.assertEqual(s.map._hit_meta,{})
        self.assertFalse(np.shares_memory(e.map.hits,s.map.hits))


if __name__=='__main__':unittest.main()
