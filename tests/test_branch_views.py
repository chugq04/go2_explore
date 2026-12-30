"""Measured connection and counterfactual excursion tests."""
import math
import unittest
from unittest.mock import patch

import numpy as np

from exploration import branch_views as branch
from tests.test_adaptive_route import fixture


def setup(yaw=0.):
    e=fixture(yaw)
    a=tuple(e.pose)
    b=(2.*math.cos(yaw),2.*math.sin(yaw),yaw)
    e._home_cost=0.
    info=dict(adaptive=True,estimated_home_m=2.)
    return e,([a,b],20.,info)


def narrow(e):
    xy=e.map.grid_to_world(np.indices(e.map.shape[:2]).transpose(1,2,0))
    e.grid['known_free']=abs(xy@[-math.sin(e.pose[2]),math.cos(e.pose[2])])<.65


class BranchTests(unittest.TestCase):
    def test_rotation_and_mirror(self):
        for yaw in (0.,-.52,.52,2.1):
            e,(path,_,_)=setup(yaw)
            self.assertEqual(branch.passage_cut(e,*path),'alternative')
            narrow(e)
            before=e.grid['known_free'].copy()
            self.assertEqual(branch.passage_cut(e,*path),'single')
            np.testing.assert_array_equal(before,e.grid['known_free'])
            e.grid['known_free'].fill(False)
            self.assertEqual(branch.passage_cut(e,*path),'insufficient')

    def test_connection_never_licenses_unknown_or_overhead(self):
        for key in ('supported','overhead','obstacle'):
            e,(path,_,_)=setup()
            xy=e.map.grid_to_world(np.indices(e.map.shape[:2]).transpose(1,2,0))
            e.grid[key][abs(xy[...,0]-1.)<.1]=key!='supported'
            self.assertEqual(branch.passage_cut(e,*path),'insufficient')

    def test_do_not_interrupt_productive_motion_or_a_closing_view(self):
        e,p=setup()
        with patch.object(branch,'offer',side_effect=AssertionError):
            self.assertIs(branch.compare(e,p),p)
            e.now=210.
            p[2]['exit_prediction']={'end':[2.5,.5]}
            self.assertIs(branch.compare(e,p),p)
            narrow(e)
            p[2]['closing_view']={}
            self.assertIs(branch.compare(e,p),p)

    def test_sparse_single_passage_does_not_trigger_early_counterturn(self):
        e,p=setup()
        narrow(e)
        with patch.object(branch,'offer',side_effect=AssertionError):
            self.assertIs(branch.compare(e,p),p)
            self.assertEqual(p[2]['passage_connectivity'],'single')

    def test_defer_branch_if_budget_is_available_after_full_excursion(self):
        e,p=setup()
        narrow(e)
        for speed in (.18,.24,.50):
            e.cfg['speed_mps']=speed
            seconds=(2.+2.+2*e.camera_coverage.max_range)/min(.24,speed)
            seconds+=math.pi/e.cfg['yaw_speed_rps']
            e.now=e.cfg['exploration_time_limit_s']-seconds-1.
            with patch.object(branch,'offer',return_value=None) as f:
                self.assertIs(branch.compare(e,p),p)
                f.assert_not_called()
                e.now+=2.
                self.assertIs(branch.compare(e,p),p)
                f.assert_called_once()

    def test_dominating_observation_submits_only_turn(self):
        e,p=setup()
        narrow(e)
        e.now=210.
        a=p[0][0]
        local=([a,(*a[:2],1.5)],80.,dict(residual_view={}))
        with patch.object(branch,'offer',return_value=local), \
             patch.object(branch,'route_gains',return_value=[(80,50,0,0),(100,30,0,0),(105,38,0,0)]):
            q=branch.compare(e,p)
        self.assertIs(q,local)
        self.assertEqual(q[0][0][:2],q[0][1][:2])
        self.assertEqual(q[2]['branch_comparison']['connectivity'],'single')
        self.assertFalse(e.camera_coverage.records)
        self.assertIsNone(e.goal)
        self.assertIsNone(e.active_result)

    def test_use_better_of_two_turn_directions_for_excursion(self):
        e,p=setup()
        e.now=210.
        a=p[0][0]
        local=([a,(*a[:2],1.5)],80.,dict(residual_view={}))
        with patch.object(branch,'offer',return_value=local), \
             patch.object(branch,'route_gains',return_value=[(80,50,0,0),(12,3,0,0),(900,700,0,0)]):
            q=branch.compare(e,p)
        self.assertIs(q,p)
        self.assertEqual(len(q[0]),2)
        self.assertGreater(q[2]['branch_comparison']['excursion_rate'],
                           q[2]['branch_comparison']['local_rate'])

    def test_no_assumed_turnaround(self):
        e,p=setup()
        narrow(e)
        e.now=210.
        with patch.object(e,'valid',return_value=False), \
             patch.object(branch,'route_gains',side_effect=AssertionError):
            self.assertIs(branch.compare(e,p),p)
