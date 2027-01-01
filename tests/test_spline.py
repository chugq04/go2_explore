"""Measured-grid proposals, timed references and fail-closed execution."""
import json
import math
import time
import unittest
from unittest.mock import patch

import numpy as np
from scipy.interpolate import BSpline

from exploration import spline
from exploration.curve import arc_pose,ZERO
from exploration.local_route import reconnect,reserve
from tests.test_curve import setup
from tests.test_local_route import sample,obstruction
from tests.test_forward_handoffs import result


class Detours(unittest.TestCase):
    def guide(self,side=1):
        return [(0.,0.),(1.4,side*.8),(2.2,side*.8),(3.6,0.)]

    def test_intervals_include_isolated_samples(self):
        self.assertEqual(spline._spans([]),[])
        self.assertEqual(spline._spans([0,1,2,7,9,10]),[(0,2),(7,7),(9,10)])

    def test_mirrored_rebound_and_full_span_timing(self):
        for sign in (1,-1):
            e=sample()
            obstruction(e)
            before=e.map.hits.copy()
            path,stats=spline.detour(e,self.guide(sign),time.perf_counter()+1.)
            self.assertTrue(path,stats)
            self.assertTrue(stats['passes'][0]['blocked_s'])
            self.assertGreater(stats['planes'],0)
            self.assertFalse(stats['passes'][-1]['blocked_s'])
            self.assertGreater(max(sign*p[1] for p in path),.5)
            ref=stats['reference']
            curve=BSpline(ref['knots_s'],ref['control_xy_m'],ref['degree'])
            times=np.linspace(0.,ref['duration_s'],2001)
            np.testing.assert_allclose(curve(times[[0,-1]]),[[0,0],[3.6,0]],atol=1.e-10)
            for order,field,limit in ((1,'speed_bound_mps',.5),(2,'acceleration_bound_mps2',.4)):
                observed=np.linalg.norm(curve(times,nu=order),axis=1)
                self.assertLessEqual(observed.max(),ref[field]+1.e-10)
                self.assertLessEqual(ref[field],limit+1.e-10)
            for knot in np.unique(curve.t)[1:-1]:
                for order in (0,1,2):
                    np.testing.assert_allclose(curve(knot-1.e-8,nu=order),
                                               curve(knot+1.e-8,nu=order),atol=1.e-6)
            json.dumps(stats,allow_nan=False)
            np.testing.assert_array_equal(e.map.hits,before)
            self.assertFalse(e.camera_coverage.records)

    def test_retime_sharp_curve(self):
        curve=BSpline([0.]*4+[.1]*4,[[0.,0.],[1.,0.],[2.,1.],[2.,2.]],3)
        timed,limits=spline.retime(curve)
        self.assertGreater(timed.t[-1],curve.t[-1])
        self.assertLessEqual(limits['acceleration_bound_mps2'],.40000001)
        self.assertLessEqual(limits['speed_bound_mps'],.50000001)

    def test_sealed_unknown_roof_and_support(self):
        for layer in ('known_free','overhead','supported'):
            e=sample()
            i=e.map.world_to_grid([1.7,0.])[0]
            e.grid[layer][i,:]=(layer=='overhead')
            path,stats=spline.detour(e,self.guide(),time.perf_counter()+1.)
            self.assertFalse(path,layer)
            self.assertNotIn('reference',stats)

    def test_expired_fit_and_degenerate_guides(self):
        e=sample()
        for guide in ([],[(0.,0.)]*4,[(0.,0.),(np.nan,1.),(1.,2.)]):
            self.assertFalse(spline.detour(e,guide,math.inf)[0])
        path,stats=spline.detour(e,self.guide(),time.perf_counter()-1.)
        self.assertFalse(path)
        self.assertEqual(stats['reason'],'time_budget')
        with patch('exploration.spline.minimize',side_effect=TimeoutError):
            self.assertFalse(spline.detour(e,self.guide(),math.inf)[0])

    def test_live_veto_after_spline_selected(self):
        e=sample()
        obstruction(e)
        path,info=reconnect(e,e.goal,budget=5.)
        self.assertTrue(reserve(e,path))
        self.assertEqual(info['guide_method'],'spline',info)
        self.assertTrue(any(t.get('selected') and t['verified'] for t in info['spline_attempts']))
        r=dict(result(e,path,'repair'),info=info)
        stop=max(path,key=lambda p:abs(p[1]))
        e.map.hits[tuple(e.map.world_to_grid([*stop[:2],.25]))]=1
        e.grid=e.map.query_2d()
        self.assertFalse(e._apply_selection_result(r))
        self.assertFalse(e.selection_events[-1]['accepted'])
        self.assertEqual(e.selection_events[-1]['guide_method'],'spline')
        self.assertFalse(e.camera_coverage.records)


class Preview(unittest.TestCase):
    def test_calibrated_templates_use_measured_speed_and_checked_horizon(self):
        for sign in (1,-1):
            p=(.5,.2,3.10)
            w=.18*sign
            c,record=spline.turn_reference(p,w,7.9)
            self.assertEqual(record['degree'],3)
            np.testing.assert_allclose(record['curvature_pm'],1.5*sign,atol=.002)
            pose=arc_pose(p,w,2.)
            slow,fast,clipped=[spline.turn_preview(c,2.,pose,w,v,h)
                               for v,h in ((.08,2.),(.25,2.),(.25,.18))]
            self.assertLess(slow['lookahead_s'],fast['lookahead_s'])
            self.assertLessEqual(clipped['lookahead_s'],.18)
            self.assertTrue(slow['allowed'])
            self.assertTrue(fast['allowed'])
            self.assertAlmostEqual(slow['projected_cross_m'],0.,places=6)

    def test_live_deviation_and_swept_veto(self):
        for reason in ('spline_tracking','sweep_changed'):
            e=setup()
            e.cfg['local_navigation']=True
            self.assertEqual(e.corners.command(e),(.12,0.,.18))
            e.now+=.1
            e.pose=np.array(arc_pose(e.start,.18,.1))
            if reason=='spline_tracking':
                e.pose[1]+=.075
            else:
                e.map.free[tuple(e.map.world_to_grid([-.14,.42,.4]))]=0
                e.grid=e.map.query_2d()
            self.assertEqual(e.corners.command(e),ZERO)
            self.assertIsNone(e.goal)
            self.assertEqual(e.corners.events[-1]['reason'],reason)
            json.dumps(e.corners.events,allow_nan=False)

    def test_turn_delay_can_only_request_the_existing_slow_approach(self):
        e=setup()
        e.cfg['local_navigation']=True
        e.pose[0]=-.714
        self.assertEqual(e.corners.command(e),(.15,0.,0.))
        self.assertIsNone(e.corners.active)
        e.pose[0]=-.699
        e.now+=.1
        self.assertEqual(e.corners.command(e),(.12,0.,.18))
        self.assertEqual(e.corners.events[-1]['spline']['degree'],3)
        self.assertFalse(e.camera_coverage.records)


class PhysicalAudit(unittest.TestCase):
    def test_origin_aligned_to_command_and_interrupted_arc_preserved(self):
        from tests.spline_study import turns
        curve,spec=spline.turn_reference((0.,0.,0.),.18,3.)
        enter=dict(event='enter',t=4.,pose=[0.,0.,0.],omega=.18,expected_s=3.,spline=spec,tracking=[])
        events=[enter,dict(t=5.,event='stop',reason='sweep_changed')]
        t=np.arange(10)/10.
        commands=np.array([[4.2+s,.12,0.,.18] for s in t])
        poses=np.array([[4.2+s,*arc_pose(enter['pose'],.18,s)] for s in t])
        detail,traces=turns(events,commands,poses,10.)
        self.assertEqual(len(traces),1)
        self.assertEqual(detail[0]['abort'],'sweep_changed')
        self.assertEqual(detail[0]['applied_samples'],10)
        self.assertLess(detail[0]['errors']['cross_max_m'],1.e-5)
        self.assertLess(detail[0]['errors']['yaw_max_rad'],1.e-5)
        commands[:,1]=0.
        detail,traces=turns(events,commands,poses,10.)
        self.assertFalse(traces)
        self.assertIsNone(detail[0]['errors'])

    def test_unqualified_and_unattributed_turns_rejected(self):
        from tests.spline_study import turns
        for speed in (.12,.25):
            with self.assertRaises(ValueError):
                turns([],np.array([[1.,speed,0.,.18]]),np.zeros((2,4)),5.)
