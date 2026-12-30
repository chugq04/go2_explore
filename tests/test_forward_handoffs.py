"""Route generation and preview must agree with forward-only execution."""
from pathlib import Path
import sys,json,math,unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from exploration.planner import Explorer
from exploration.async_select import snapshot
from exploration.search import astar,wrap
from exploration.guidance import verify_guide,route_with_start_connectors


def forward(path):
    return all((b[0]-a[0])*math.cos(b[2])+(b[1]-a[1])*math.sin(b[2])>=-1e-8 for a,b in zip(path,path[1:]))


def make():
    c=json.loads((ROOT/'exploration/config.json').read_text())
    c.update(map_extent_m=4.,async_selection=False,coverage_metric='view_3d',allow_reverse=False)
    e=Explorer(c,(0,0,0));e.map.free.fill(1);e.map.support_hits.fill(3)
    e.grid=e.map.query_2d();e.now=2.;e.began=0.;return e


def result(e,path,mode='normal'):
    return dict(epoch=e._route_epoch,mode=mode,path=path,goal=path[-1],pose=path[0],
      selection={},cursor=0,patrol_cursor=0,wall_s=.1,map_revision=e.map.revision,gain=.1,info={'reason':'clear'})


class ForwardHandoffTests(unittest.TestCase):
    def test_astar_can_reach_behind_without_reverse(self):
        p,info=astar((0,0,0),(-.8,0,None),lambda a,b:True,allow_reverse=False)
        self.assertTrue(p,info);self.assertTrue(forward(p))
        self.assertTrue(any(abs(wrap(b[2]-a[2]))>.1 for a,b in zip(p,p[1:])))

    def test_guidance_never_selects_backward_heading(self):
        p,info=verify_guide((0,0,0),(-.8,0,None),[(0,0),(-.8,0)],lambda a,b:True,allow_reverse=False)
        self.assertTrue(p,info);self.assertTrue(forward(p));self.assertAlmostEqual(abs(p[-1][2]),math.pi)

    def test_no_reverse_means_no_reverse_start_connector(self):
        e=make();p,info=route_with_start_connectors(e.map,e.grid,(0,0,0),(-1,0,None),
          np.full(e.map.shape[:2],3.),lambda a,b:abs(a[2]-b[2])<1e-9,
          allow_reverse=False,offsets=(0.,-.9),max_wall_s=1.)
        self.assertFalse(p)

    def test_predicted_pose_cannot_bootstrap_its_own_unknown_shape(self):
        e=make();e.map.free.fill(0);e.map.current_pose=(0,0,0,0)
        s=snapshot(e,(.8,0,0))
        self.assertFalse(s.valid(s.pose,s.pose))
        self.assertEqual(tuple(s._physical_pose),(0.,0.,0.))
        self.assertEqual(tuple(s.pose),(.8,0.,0.))
        self.assertIsNone(s._selector);self.assertEqual(s.map.raw_hit_history.size,0)

    def test_forward_preview_starts_from_committed_terminal_pose(self):
        e=make();e.goal=np.array([1.,0.,0.]);e.follower.set_path([(0,0,0),(1,0,0)])
        e._selection_mode='prefetch';s=snapshot(e,e.goal)
        np.testing.assert_array_equal(s.pose,e.goal)
        self.assertTrue(s._preview_returns_to_committed_leg((.5,.1)))
        self.assertFalse(s._preview_returns_to_committed_leg((1.8,0)))
        np.testing.assert_array_equal(e.pose,(0,0,0))

    def test_completed_preview_handoff_without_inventing_coverage(self):
        e=make();e.pose=np.array([.94,0.,0.]);e.goal=np.array([1.,0.,0.])
        e.follower.set_path([(0,0,0),(1,0,0)]);e.follower.reason='arrived'
        r=result(e,[(1.,0.,0.),(2.,0.,0.)],'prefetch');r['prefetch_anchor']=[1.,0.,0.]
        e._prefetched_result=r;e.valid=lambda a,b:True
        self.assertTrue(e._consume_prefetch());self.assertEqual(e.follower.reason,'tracking')
        self.assertEqual(e.goal.tolist(),[2.,0.,0.]);self.assertIsNone(e.view_result)
        self.assertFalse(e.evidence.confirmed.any())

    def test_manual_invalidation_cannot_apply_worker_result(self):
        e=make();r=result(e,[(0,0,0),(1,0,0)])
        e.invalidate_route();e.manual=True
        class Worker:
            last_error=None
            def poll(self):return r
        e._selector=Worker();e._poll_selection()
        self.assertIsNone(e.goal);self.assertEqual(e._handoff_counts['discarded'],1)

    def test_reject_incompatible_reverse_result_before_motor_command(self):
        e=make();r=result(e,[(0,0,0),(-.4,0,0)])
        self.assertFalse(e._apply_selection_result(r));self.assertIsNone(e.goal)
        self.assertEqual(e.selection_stats['status'],'INCOMPATIBLE_DIRECTION')

    def test_failed_route_invalidates_its_pending_preview(self):
        e=make();e.goal=np.array([1.,0.,0.]);old=e._route_epoch
        e._prefetched_result=result(e,[(1,0,0),(2,0,0)])
        e.invalidate_route();self.assertGreater(e._route_epoch,old);self.assertIsNone(e._prefetched_result)


if __name__=='__main__':unittest.main()
