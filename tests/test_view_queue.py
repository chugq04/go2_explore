"""Search scheduling on synthetic measurement fixtures, never acceptance."""
import math
import unittest
from unittest.mock import patch

import numpy as np

from exploration import aisle,view_queue
from exploration.async_select import snapshot
from exploration.home_observation import unresolved
from tests.test_adaptive_route import fixture
from tests.test_forward_handoffs import result


class SurveyQueueTests(unittest.TestCase):
    def scene(self):
        e=fixture()
        e.cfg['local_navigation']=True
        e.selection_stats=dict(rejections={})
        return e

    def test_store_only_order_recompute_gain_and_route(self):
        e=self.scene()
        e.cfg.update(corridor_sweeps=False,grid_guidance=False,candidate_search_budget=1,
                     audit_unvisited_view_poses=False,deep_observation_search=False)
        with patch.object(e,'_candidate_gain',return_value=2.), \
             patch.object(e,'_select_probe',return_value=None), \
             patch('exploration.visual_route.inspect_turn',return_value=None), \
             patch('exploration.planner.astar',return_value=([],dict(reason='search_budget'))) as solve:
            e._select()
            page=e._next_view_page
            self.assertTrue(page.pending)
            self.assertEqual(solve.call_count,1)
        # In asynchronous operation the worker's local epoch is discarded
        # when it clears the failed path. Resume at the live epoch.
        e._route_epoch=page.epoch
        e._view_page=page
        with patch.object(e,'_candidate_gain',return_value=0.) as gain, \
             patch.object(e,'_select_probe',return_value=None) as probe, \
             patch('exploration.visual_route.inspect_turn',return_value=None), \
             patch('exploration.planner.astar',side_effect=AssertionError('stale gain')):
            e._select()
            self.assertEqual(e.selection_stats['queue_resumed'],len(page.pending))
            self.assertGreater(gain.call_count,0)
            self.assertFalse(e.selection_stats['searched_all'])
            self.assertEqual(probe.call_count,1)
            self.assertFalse(e.follower.path)

    def test_page_invalidated_by_motion_neighbourhood_and_epoch(self):
        e=self.scene()
        page=view_queue.Page.start(e)
        self.assertTrue(page.current(e))
        for name,value in (('_selection_mode','prefetch'),('_route_epoch',10),('now',e.now+9.),
                           ('pose',np.array([.13,0.,0.])),('pose',np.array([0.,0.,.13]))):
            with patch.object(e,name,value):
                self.assertFalse(page.current(e))
        e._moving_until=e.now+1.
        self.assertFalse(page.current(e))
        e._moving_until=e.now-1.
        cell=tuple(e.map.world_to_grid([.4,.2]))
        for key in ('obstacle','overhead','supported'):
            e.grid[key][cell]^=True
            self.assertFalse(page.current(e))
            e.grid[key][cell]^=True
        self.assertTrue(page.current(e))

    def test_only_filter_unfinishable_or_late_outward_surveys(self):
        e=self.scene()
        e.pose[0]=1.
        self.assertTrue(view_queue.possible(e,[3.,0.]))
        e.now=230.
        self.assertFalse(view_queue.possible(e,[3.,0.]))
        self.assertTrue(view_queue.possible(e,[1.1,0.]))
        self.assertFalse(view_queue.possible(e,[.2,0.],math.pi))
        self.assertTrue(view_queue.possible(e,[.2,0.],0.))

    def low_hit(self,n):
        e=self.scene()
        e.now=175.
        e.pose=np.array([3.,0.,math.pi])
        e.map.current_pose=(*e.pose,0.)
        for i in range(n):
            e.map.update(np.array([[.65,.025,.085]]),(-.5,.025,.085),stamp=i*.1)
        e.map.update(np.array([[.025,.025,.085]]),(-.5,.025,.085),stamp=.5)
        e.grid=e.map.query_2d()
        return e

    def test_subsequent_free_scans_cannot_fix_insufficient_prior(self):
        e=self.low_hit(2)
        for i in range(10):
            e.map.update(np.array([[.65,.025,.085]]),(-.5,.025,.085),stamp=1.+i*.1)
        current=e.map.hits.copy()
        self.assertTrue(len(aisle.home_hits(e)))
        self.assertFalse(unresolved(e))
        self.assertIsNone(aisle.inspect_home(snapshot(e)))
        np.testing.assert_array_equal(current,e.map.hits)

    def test_eligible_inspection_rechecked_against_live_evidence(self):
        e=self.low_hit(3)
        state=snapshot(e)
        self.assertFalse(state.map._hit_meta)
        path,gain,info=aisle.inspect_home(state)
        self.assertGreater(gain,0.)
        self.assertTrue(info['local_bypass'])
        e.map.update(np.array([[.025,.025,.085]]),(-.5,.025,.085),stamp=.8)
        self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
        self.assertEqual(e.selection_stats['status'],'HOME_REOBSERVATION_STALE')
        self.assertTrue(len(aisle.home_hits(e)))

    def test_pivot_only_reward_does_not_justify_approach(self):
        e=self.low_hit(3)
        with patch('exploration.residual_views.route_gains',return_value=[(80,0,0,0)]*2):
            self.assertIsNone(aisle.inspect_home(e))
        self.assertEqual(e.selection_stats['home_observation'],'no_moving_gain')
