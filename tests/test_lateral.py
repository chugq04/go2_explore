"""Sensor-only proposal, execution and safety regression checks."""
import math
import unittest
import numpy as np
from unittest.mock import patch
from exploration import lateral
from exploration.local_motion import MotionGuard, Track
from exploration.local_route import straight_refuge
from exploration.start_region import KnownStartRegion
from tests.test_adaptive_route import fixture
from tests.test_forward_handoffs import result


def room(yaw=.38):
    e=fixture(yaw)
    e.start=np.array([-2.,0.,yaw])
    e.cfg.update(lateral_observation=True,async_selection=True,local_navigation=True)
    lateral.qualify(e)
    return e


class Observation(unittest.TestCase):
    def test_signed_step_and_stale_receipt(self):
        for yaw,sign in [(.39,-1),(-2.84,1)]:
            e=room(yaw)
            # Independently forbid one side with an actual upper-body hit.
            p=lateral.offset(e.pose,-sign*.68)
            e.map.hits[tuple(e.map.world_to_grid([*p[:2],.3]))]=1
            e.grid=e.map.query_2d()
            path,gain,info=lateral.offer(e,None)
            self.assertEqual(np.sign(info['lateral']['distance_m']),sign)
            self.assertGreater(gain,0)
            self.assertEqual(path[0][2],path[1][2])
            e.camera_objective.targets.fill(False)
            self.assertFalse(e._apply_selection_result(dict(result(e,path),info=info)))
            self.assertEqual(e.selection_stats['status'],'LATERAL_VIEW_LOST')
            self.assertIsNone(e.goal)
            self.assertFalse(e.camera_coverage.records)

    def test_unknown_and_hit_at_tail_no_support_or_overhead(self):
        for kind in ('unknown','hit','support','roof'):
            e=room(0.)
            d=.4
            self.assertTrue(lateral.safe(e,e.pose,d))
            i,j,k=e.map.world_to_grid([0.,d+e.map.half_extents[1]+.17,.26])
            if kind=='unknown':
                e.map.free[i,j,k]=0
            if kind=='hit':
                e.map.hits[i,j,k]=1
            if kind=='support':
                e.map.support_hits.fill(0)
                e.map._support_cache=None
            e.grid=e.map.query_2d()
            if kind=='roof':
                e.grid['overhead'][i,j]=True
            self.assertFalse(lateral.safe(e,e.pose,d),kind)
            self.assertTrue(lateral.safe(e,e.pose,-d) or kind=='support')

    def prepare_exit(self,sign=1):
        e=room(.43*sign)
        p=lateral.offset(e.pose,-sign*.68)
        e.map.hits[tuple(e.map.world_to_grid([*p[:2],.3]))]=1
        e.grid=e.map.query_2d()
        path,_,info=lateral.offer(e,None)
        self.assertTrue(e._apply_selection_result(dict(result(e,path),info=info)))
        side=info['lateral']
        self.assertEqual(np.sign(side['distance_m']),sign)
        self.assertGreaterEqual(side['exit_preview']['motion_targets'],8)
        e.now+=.9
        self.assertEqual(lateral.command(e),(0.,sign*.15,0.))
        e.now+=abs(side['distance_m'])/.15
        e.pose=np.array(path[-1])+np.array([.01,-.01,.01])
        self.assertEqual(lateral.command(e),lateral.ZERO)
        self.assertEqual(side['result'],'reached')
        self.assertFalse(lateral.handoff(e))
        e.now+=.9
        self.assertEqual(lateral.command(e),lateral.ZERO)
        self.assertEqual(e.follower.reason,'arrived')
        return e,side

    def test_exit_rebuilds_from_settled_pose_both_signs(self):
        for sign in (-1,1):
            e,side=self.prepare_exit(sign)
            self.assertTrue(lateral.handoff(e),side)
            self.assertEqual(e.follower.path[0],tuple(e.pose))
            self.assertEqual(e.last_plan_info['search_space'],'forward_corridor')
            self.assertEqual(side['exit_status'],'SELECTED_LATERAL_EXIT')
            self.assertTrue(e.last_plan_info['observation_exit']['from_preview'])
            self.assertFalse(e.camera_coverage.records)

    def test_stale_or_blocked_exit_cannot_release_motion(self):
        for kind in ('stale','moving','obstacle','observed','manual'):
            e,side=self.prepare_exit()
            preview=side['exit_preview']
            q=lateral.exit_path(tuple(e.pose),preview['turn_rad'],preview['length_m'])[-1]
            if kind=='stale':
                e.now+=.8
            elif kind=='moving':
                e._moving_until=e.now+1.
            elif kind=='obstacle':
                e.map.hits[tuple(e.map.world_to_grid([*q[:2],.28]))]=1
                e.grid=e.map.query_2d()
            elif kind=='manual':
                e.manual=True
            else:
                e.camera_objective.targets.fill(False)
            self.assertFalse(lateral.handoff(e),kind)
            self.assertEqual(e.follower.reason,'arrived')
            self.assertIs(e.last_plan_info['lateral'],side)
            self.assertFalse(e.camera_coverage.records)

    def test_no_verified_exit_preserves_original_choice(self):
        e=room()
        with patch('exploration.local_route.reserve',return_value=False):
            self.assertIsNone(lateral.offer(e,None))
        self.assertGreater(e.selection_stats['lateral_exits'],0)
        self.assertFalse(e.camera_coverage.records)

    def test_profile_gates(self):
        e=room()
        for field,value in [('async_selection',False),('local_navigation',False),
                            ('allow_reverse',True),('planning_interpolation_m',.05)]:
            with patch.dict(e.cfg,{field:value}),self.assertRaises(ValueError):
                lateral.qualify(e)
        e.boundary_trusted=False
        self.assertIsNone(lateral.offer(e,None))

    def test_arrival_and_drift_never_rotate_or_reverse(self):
        for drift in (True,False):
            e=room()
            path,_,info=lateral.offer(e,None)
            self.assertTrue(e._apply_selection_result(dict(result(e,path),info=info)))
            self.assertEqual(lateral.command(e),lateral.ZERO)
            e.now+=.9
            cmd=lateral.command(e)
            self.assertEqual((cmd[0],abs(cmd[1]),cmd[2]),(0.,.15,0.))
            e.pose=np.array(path[-1])
            if drift:
                e.pose[2]+=.12
            self.assertEqual(lateral.command(e),lateral.ZERO)
            self.assertEqual(e.follower.reason,'tracking')
            e.now+=.9
            self.assertEqual(lateral.command(e),lateral.ZERO)
            self.assertEqual(e.follower.reason,'unsafe_swept_horizon' if drift else 'arrived')
            self.assertFalse(e.camera_coverage.records)
            self.assertIsNone(lateral.offer(e,None))

    def test_change_during_step_stops(self):
        e=room()
        path,_,info=lateral.offer(e,None)
        self.assertTrue(e._apply_selection_result(dict(result(e,path),info=info)))
        e.now+=1.
        self.assertNotEqual(lateral.command(e),lateral.ZERO)
        e.map.free.fill(0)
        e.grid=e.map.query_2d()
        self.assertEqual(lateral.command(e),lateral.ZERO)
        self.assertEqual(info['lateral']['result'],'sweep_changed')

    def test_traffic_predicts_side_and_blocks_on_stale_frames(self):
        e=room(math.pi/2)
        guard=MotionGuard()
        track=Track(7,np.array([-1.33,0.]),.26,e.now)
        track.P.fill(0)
        track.moving=True
        guard.tracks=[track]
        self.assertEqual(guard.conflict(e,(0.,.15,0.)),7)
        self.assertIsNone(guard.conflict(e,(0.,-.15,0.)))
        self.assertEqual(guard.filter(e,(0.,-.15,0.),e.now,e.now),lateral.ZERO)
        guard.last=e.now
        self.assertEqual(guard.filter(e,(0.,.15,0.),e.now,e.now),lateral.ZERO)
        self.assertEqual(guard.status,'yield')

    def test_straight_escape_does_not_change_unknown_or_skip_braking(self):
        for yaw in (0.,-.52):
            e=fixture(yaw)
            e.start_region=KnownStartRegion(e.map,e.start,.8,.7)
            path=[tuple(e.pose),(2.*math.cos(yaw),2.*math.sin(yaw),yaw)]
            info=dict(adaptive=True,search_space='forward_corridor')
            before=e.map.free.copy()
            self.assertTrue(straight_refuge(e,path,info))
            self.assertTrue(info['straight_refuge'])
            np.testing.assert_array_equal(before,e.map.free)
            e.map.hits[tuple(e.map.world_to_grid([*path[-1][:2],.25]))]=1
            self.assertFalse(straight_refuge(e,path,info))
            self.assertFalse(e.camera_coverage.records)
