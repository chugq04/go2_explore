"""Discrete visual mission regression fixtures. No ROS, scene or simulator."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np

from exploration.planner import Explorer
from exploration.camera_objective import mission_state


def fixture():
    cfg = json.loads((Path(__file__).parents[1]/'exploration/office_camera_fast.json').read_text())
    cfg.update(async_selection=False, map_extent_m=4., known_start_region=None,
               task_bounds=[-1.,1.,-1.,1.], boundary_trusted=True)
    e = Explorer(cfg, (0.,0.,0.))
    e.view_masks = dict(task=np.ones((2,2,2),bool), observed=np.ones((2,2,2),bool))
    e.camera_objective.add_geometry(np.array([[.51,.01,.01],[.51,.01,.73]]))
    return e


class CameraObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.e = fixture()
        self.obj = self.e.camera_objective
        self.cam = self.e.camera_coverage
        self.pts = [[.51,.01,.01],[.51,.01,.73]]

    def sample(self, i, points=None):
        self.cam.observe(self.pts if points is None else points,[0,0,.4],i*.2)
        return self.obj.update(self.e,i*.2)

    def test_lidar_and_home_cannot_finish(self):
        for state in ['PARTIAL_UNRESOLVED','COVERAGE_COMPLETE','STABILIZING']:
            self.e.view_result=SimpleNamespace(state=state)
            r=self.sample(1,[])
            self.assertEqual(self.e.active_result.state,'EXPLORING')
            self.assertEqual(r.audit['floor']['missing'],1)
            self.assertEqual(r.audit['low_roof_floor']['missing'],1)
            self.assertEqual(r.audit['nonfloor']['missing'],1)
            self.assertIsNone(r.report()['fraction'])

    def test_no_floor_credit_from_leg_or_split_bins(self):
        for i in range(4):
            r=self.sample(i,[[.51,.01,.08],[.51,.01,.73],[.51,.01,.01 if i%2 else -.01]])
        self.assertEqual(r.audit['floor']['missing'],1)
        self.assertEqual(r.audit['nonfloor']['missing'],0)
        self.assertEqual(self.cam.records[(5,0,0)],4)
        self.assertEqual(self.cam.floor_records[(5,0,0)],2)
        self.assertEqual(self.cam.nonfloor_records[(5,0,0)],4)

    def test_geometry_unknown_boundary_and_no_camera(self):
        for i in range(4):self.sample(i)
        self.e.view_masks['observed'][1,0,0]=False
        self.assertIn('unresolved_geometry',self.sample(4).reasons)
        self.e.view_masks['observed'].fill(True)
        self.e.boundary_trusted=False
        self.assertIn('boundary_unconfirmed',self.sample(5).reasons)
        self.e.boundary_trusted=True
        self.assertIn('camera_stale_or_absent',self.obj.update(self.e,9.).reasons)
        self.assertEqual(self.sample(60).stable_for_s,0.)

    def test_real_clock_budget_overrides_last_frame(self):
        for i in range(28):self.sample(i)
        r=self.obj.update(self.e,5.5,'exploration_budget')
        self.assertEqual(r.state,'PARTIAL_UNRESOLVED')
        self.assertEqual(r.reasons[0],'exploration_budget')
        self.assertEqual(mission_state(r,SimpleNamespace(success=True),None,None),'PARTIAL_UNRESOLVED')

    def test_strict_completion_and_invalidation(self):
        for i in range(27):
            self.assertNotEqual(self.sample(i).state,'COVERAGE_COMPLETE')
        r=self.sample(27)
        self.assertEqual(r.state,'COVERAGE_COMPLETE')
        self.obj.add_geometry(np.array([[.51,.21,.01]]))
        self.assertEqual(self.sample(28).state,'EXPLORING')
        self.obj.reset()
        self.assertIsNone(self.e.active_result)
        self.assertEqual(self.sample(29).audit['floor']['missing'],1)

    def test_success_requires_verified_home_and_clean_physics(self):
        for i in range(30):r=self.sample(i)
        home=SimpleNamespace(done=True,success=True,reason='operator_request')
        clean={'contacts':[],'fell':False}
        self.assertEqual(mission_state(r,home,clean,None),'PARTIAL_UNRESOLVED')
        home.reason='camera_coverage_complete'
        self.assertEqual(mission_state(r,home,None,None),'AWAITING_PHYSICS_EVALUATION')
        self.assertEqual(mission_state(r,home,clean,None),'MISSION_COMPLETE')
        home.success=False
        self.assertEqual(mission_state(r,home,clean,None),'RETURN_FAILED')
        self.assertEqual(mission_state(r,home,dict(clean,fell=True),None),'ABORTED')
        self.assertEqual(mission_state(r,home,clean,'fault'),'ABORTED')

    def test_tick_lidar_partial_does_not_freeze_camera(self):
        e=self.e
        e.manual=True
        e.observe(np.asarray(self.pts),np.array([0.,0.,.4]),e.pose,1.)
        e.tick(1.)
        e.view_result=SimpleNamespace(state='PARTIAL_UNRESOLVED')
        e.tick(2.5)
        self.assertEqual(e.active_result.state,'EXPLORING')
        self.assertEqual(e.active_result.observed_at,2.5)
        e.tick(241.)
        self.assertEqual(e.active_result.state,'PARTIAL_UNRESOLVED')
        self.assertEqual(e.active_result.reasons[0],'exploration_time_budget')


if __name__=='__main__':unittest.main()
