"""Closing a survey is a planning preference, never a mission transition."""
import math
import unittest
from unittest.mock import patch

import numpy as np

from exploration import closing_views
from exploration.home_field import HomeField
from tests.test_adaptive_route import fixture


def setup():
    e=fixture()
    e.pose=np.array([-2.5,0.,0.])
    e.map.current_pose=(*e.pose,0.)
    e.history=[[1.,0.,0.,math.pi/2],[182.,-2.5,-.9,math.pi/2],[189.,-2.5,0.,0.],[190.,*e.pose]]
    e.now=210.
    e._home_field=HomeField(e,np.full(e.grid['obstacle'].shape,2.),e.grid['supported'])
    e._home_cost=e._home_field.estimate(e.pose[:2])
    return e


class ClosingTests(unittest.TestCase):
    def test_measured_braking_offsets_are_only_extra_candidates(self):
        e=setup()
        e.cfg['local_navigation']=True
        baseline=[2.5,2.,1.5]
        self.assertEqual(closing_views.closing_lengths(e,2.5,5.,False),baseline)
        extra=closing_views.closing_lengths(e,2.5,5.,True)
        self.assertEqual(extra[0],2.5)
        self.assertAlmostEqual(extra[1],2.5-.15*e.follower.horizon)
        self.assertEqual(closing_views.closing_lengths(e,2.5,1.1,True),[1.1])
        self.assertEqual(closing_views.closing_lengths(e,2.5,.1,True),[])
        e.cfg['local_navigation']=False
        self.assertEqual(closing_views.closing_lengths(e,2.5,5.,True),baseline)

    def test_verify_early_and_nominal_pivot_for_arbitrary_heading(self):
        e=setup()
        for yaw in (0.,-1.3,2.4):
            a=(-2.*math.cos(yaw),-2.*math.sin(yaw),yaw)
            b=(0.,0.,yaw)
            with patch('exploration.local_route.clear_pivot_disk',side_effect=[True,False]) as disk:
                self.assertFalse(closing_views.pivot_margin(e,a,b))
                np.testing.assert_allclose(disk.call_args_list[0].args[1],
                    [-.12*math.cos(yaw),-.12*math.sin(yaw),yaw])
                self.assertEqual(disk.call_args_list[1].args[1],b)
            with patch('exploration.local_route.clear_pivot_disk',return_value=False):
                self.assertFalse(closing_views.pivot_margin(e,a,b))

    def test_live_map_can_veto_a_previously_clear_closing_pivot(self):
        from tests.test_forward_handoffs import result
        e=setup()
        e.cfg['local_navigation']=True
        # After a linked view the selector must try the original closing
        # route rather than chaining another detour at the same stop.
        e.last_plan_info={'linked_view':{'full_targets':100}}
        path,_,info=closing_views.closing_view(e)
        self.assertTrue(info['closing_view']['arrival_pivot_checked'])
        with patch.object(closing_views,'pivot_margin',return_value=False):
            self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
        self.assertEqual(e.selection_stats['status'],'CLOSING_PIVOT_LOST')
        self.assertIsNone(e.goal)
        self.assertIsNone(e.active_result)
        self.assertFalse(e.camera_coverage.records)

    def test_large_outward_reorientation_needs_room_at_actual_position(self):
        from exploration.residual_views import pivot_room, fresh
        e=setup()
        e.cfg['local_navigation']=True
        e.pose=np.array([-.55,0.,0.])
        a=tuple(e.pose)
        b=(*a[:2],2.8)
        with patch('exploration.local_route.clear_pivot_disk',return_value=False):
            self.assertFalse(pivot_room(e,a,b))
            self.assertFalse(fresh(e,[a,b]))
            self.assertTrue(pivot_room(e,b,a))
            self.assertTrue(pivot_room(e,a,(*a[:2],.8)))
            e.cfg['local_navigation']=False
            self.assertTrue(pivot_room(e,a,b))

    def test_planner_uses_leg_without_setting_completion(self):
        from exploration.async_select import snapshot
        e=setup()
        s=snapshot(e)
        with patch('exploration.row_route.propose',side_effect=AssertionError), \
             patch('exploration.adaptive_route.propose',side_effect=AssertionError):
            self.assertGreater(s._select(),0.)
        self.assertEqual(s.selection_stats['status'],'SELECTED_CLOSING_VIEW')
        self.assertTrue(s.last_plan_info['closing_view']['leg_targets'])
        self.assertFalse(s.last_plan_info['guarded_preview'])
        self.assertIsNone(s.active_result)
        self.assertIsNone(e.goal)
        self.assertEqual(e.camera_coverage.frames,0)

    def test_real_observed_direct_route_does_not_trigger_return(self):
        e=setup()
        path,gain,info=closing_views.closing_view(e)
        self.assertTrue(info['closing_view']['leg_targets'])
        self.assertEqual(info['search_space'],'forward_corridor')
        self.assertTrue(info['adaptive'])
        self.assertEqual(len(path),2)
        self.assertGreater(gain,0)
        self.assertTrue(all(e.valid(a,b) for a,b in zip(path,path[1:])))
        self.assertIsNone(e.active_result)
        self.assertIsNone(e.goal)
        self.assertFalse(e.camera_coverage.records)

    def test_no_early_switch_or_unknown_home_approval(self):
        e=setup()
        with patch.object(closing_views,'plan_return',side_effect=AssertionError):
            e.now=45.
            self.assertIsNone(closing_views.closing_view(e))
            e.now=210.
            e.boundary_trusted=False
            self.assertIsNone(closing_views.closing_view(e))
        e.boundary_trusted=True
        e.map.free.fill(0)
        self.assertIsNone(closing_views.closing_view(e))

    def test_no_lookahead_motion_or_double_counting(self):
        e=setup()
        via=(-1.5,0.,0.)
        path=[tuple(e.pose),via,(0.,0.,0.)]
        with patch.object(closing_views,'plan_return',return_value=(path,dict(method='guide'))):
            proposal=closing_views.closing_view(e)
            self.assertEqual(proposal[0][-1],via)
            self.assertLess(proposal[2]['length_m'],2.5)
            e.camera_objective.targets.fill(False)
            self.assertIsNone(closing_views.closing_view(e))

    def test_no_partial_roof_or_blind_motion(self):
        e=setup()
        e.grid['overhead'][tuple(e.map.world_to_grid([-1.4,0.]))]=True
        self.assertIsNone(closing_views.closing_view(e))
        e.grid['overhead'].fill(False)
        with patch('exploration.adaptive_route.reserve',return_value=False):
            self.assertIsNone(closing_views.closing_view(e))

    def test_arc_preference_requires_open_space_and_a_preview(self):
        from tests.test_curve import setup as curve
        for sign in (-1,1):
            e=curve(sign)
            e._physical_pose=np.array([-1.45,0.,0.])
            path=e._prefetched_result['path']
            self.assertFalse(closing_views.arc_available(e,path))
            e._prefetch_anchor=e.goal
            self.assertTrue(closing_views.arc_available(e,path))
            e.grid['known_free'].fill(False)
            self.assertFalse(closing_views.arc_available(e,path))
            self.assertIsNone(e.corners.active)


class LinkedTests(unittest.TestCase):
    def scene(self):
        e=setup()
        e.cfg['local_navigation']=True
        return e

    def test_two_leg_ranking_dispatches_only_the_first(self):
        from tests.test_forward_handoffs import result
        from exploration.local_route import home_link_valid
        e=self.scene()
        path,gain,info=closing_views.closing_view(e)
        self.assertGreater(info['linked_view']['rate'],info['linked_view']['reference_rate'])
        self.assertGreater(info['linked_view']['full_targets'],gain)
        self.assertGreaterEqual(info['observation_exit']['motion_targets'],8)
        self.assertTrue(home_link_valid(e,path[-1],info['home_link']['path']))
        self.assertTrue(e._apply_selection_result(dict(result(e,path),info=info)))
        self.assertEqual(tuple(e.goal),path[-1])
        self.assertGreater(math.dist(e.goal[:2],e.start[:2]),.8)
        self.assertIsNone(e.active_result)
        self.assertFalse(e.camera_coverage.records)

    def test_turn_only_or_exhausted_targets_do_not_win(self):
        e=self.scene()
        def turn_only(e,a,routes):
            return [(100,20,5,3) for _ in routes]
        with patch.object(closing_views,'route_gains',side_effect=turn_only):
            self.assertIsNone(closing_views.linked_view(e))
        e.camera_objective.targets.fill(False)
        self.assertIsNone(closing_views.linked_view(e))

    def test_no_link_if_unknown_slab_or_new_overhead(self):
        from tests.test_forward_handoffs import result
        e=self.scene()
        path,_,info=closing_views.linked_view(e)
        q=info['home_link']['path'][-1]
        e.grid['overhead'][tuple(e.map.world_to_grid(q[:2]))]=True
        self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
        self.assertEqual(e.selection_stats['status'],'HOME_LINK_LOST')
        e=self.scene()
        e.map.free[e.map.world_to_grid([-.35,0.])[0],:,:]=0
        self.assertIsNone(closing_views.linked_view(e))
        self.assertFalse(e.camera_coverage.records)

    def test_lost_braking_tail_vetoes_a_previously_valid_observation(self):
        from tests.test_forward_handoffs import result
        e=self.scene()
        path,_,info=closing_views.linked_view(e)
        with patch('exploration.return_route.approach_tail',return_value=False):
            self.assertIsNone(closing_views.linked_view(e))
            self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
        self.assertEqual(e.selection_stats['status'],'HOME_LINK_LOST')
        self.assertIsNone(e.goal)
        self.assertIsNone(e.active_result)

    def test_no_offer_with_dynamic_evidence_or_insufficient_time(self):
        e=self.scene()
        e._moving_until=e.now+1.
        self.assertIsNone(closing_views.linked_view(e))
        e.now=235.
        self.assertIsNone(closing_views.linked_view(e))
