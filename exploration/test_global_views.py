import unittest,json
from pathlib import Path
import numpy as np
from .planner import Explorer
from .global_views import choose_reachable_view


def make():
    c=json.loads(Path(__file__).with_name('config.json').read_text())
    c.update(map_extent_m=4.,async_selection=False,coverage_period_s=0.,speed_mps=.15,yaw_speed_rps=.2)
    e=Explorer(c,(0,0,0));e.map.free.fill(1);e.map.support_hits.fill(3);e.grid=e.map.query_2d()
    e._candidate_gain=lambda xy,yaw=None:max(0.,xy[0])*.1
    return e


class GlobalTests(unittest.TestCase):
    def test_selected_path_is_reachable_and_every_edge_checked(self):
        e=make();calls=[]
        original=e.valid
        def valid(a,b):
            good=original(a,b)
            if good:calls.append((tuple(a),tuple(b)))
            return good
        e.valid=valid
        self.assertGreater(choose_reachable_view(e,max_wall_s=3.,max_expansions=50),0.)
        path=e.follower.path
        self.assertTrue(all((tuple(a),tuple(b)) in calls for a,b in zip(path,path[1:])))
        self.assertFalse(e.selection_stats['searched_all'])
        self.assertFalse(e.last_plan_info['global_exhaustion_proven'])

    def test_cannot_search_through_unknown_start(self):
        e=make();e.map.free.fill(0);e.map.support_hits.fill(0);e.map._support_cache=None
        self.assertEqual(choose_reachable_view(e,max_wall_s=1.),0.)
        self.assertEqual(e.follower.path,[])
        self.assertIn(e.selection_stats['status'],('CURRENT_MAP_CONFLICT','LOCAL_REACHABLE_EXHAUSTED'))
        self.assertFalse(e.selection_stats['searched_all'])

    def test_known_barrier_cannot_be_skipped_for_high_gain(self):
        e=make()
        def valid(a,b):return max(a[0],b[0])<=.25 and abs(a[1])<=.5 and abs(b[1])<=.5
        e.valid=valid
        choose_reachable_view(e,max_wall_s=1.,max_expansions=60)
        self.assertTrue(all(p[0]<=.25 for p in e.follower.path))


if __name__=='__main__':unittest.main()
