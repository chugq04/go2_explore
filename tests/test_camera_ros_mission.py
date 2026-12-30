"""Exercise the ROS command dispatcher without starting DDS or a simulator.

Use system Python with ROS Humble and lio_ws/install/local_setup.bash sourced.
Synthetic measurements test transitions only. They are not a coverage run.
"""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import numpy as np

from exploration.mission_progress import MissionProgress
from exploration.recovery import StopEvidence
from tests.test_camera_objective import fixture


class CameraDispatchTests(unittest.TestCase):
    def setUp(self):
        from exploration.ros import ExplorationMapping
        env=TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(env.cleanup)
        e=self.e=fixture()
        e.cfg['inspect_interior']=False
        e.map.free.fill(1)
        e.map.support_hits.fill(3)
        e.grid=e.map.query_2d()
        e.began=0.
        e.motion_evidence=StopEvidence(.8,(0.,0.,0.),True,True)
        e._refresh_geometry=Mock()
        self.node=SimpleNamespace(explorer=e, config=e.cfg, home_requested=False,
            progress=MissionProgress(e.cfg),progress_at=None,progress_cells=0,
            last_camera_count=2,gap=None,home_control=None,attempt_number=1,
            folder=Path(env.name),departure=None)
        self.dispatch=lambda t: ExplorationMapping._mission_command(self.node,t)

    def sample(self,i,points=None):
        e=self.e
        e.now=i*.2
        e.camera_coverage.observe(points if points is not None else
            [[.51,.01,.01],[.51,.01,.73]],[0.,0.,.4],e.now)
        e.camera_objective.update(e,e.now)
        e.tick=Mock(return_value=(.15,0.,0.))
        return self.dispatch(e.now)

    def test_checkpoint_is_evidence_only(self):
        from exploration.ros import ExplorationMapping
        self.sample(0)
        ExplorationMapping._camera_checkpoint(self.node,45.)
        self.sample(1)
        ExplorationMapping._camera_checkpoint(self.node,90.)
        with np.load(self.node.folder/'camera_checkpoint.npz',allow_pickle=False) as z:
            meta=json.loads(str(z['metadata_json']))
            self.assertTrue(meta['checkpoint_only'])
            self.assertEqual(meta['stamp_s'],90.)
            self.assertIsNone(meta['fraction'])
            self.assertEqual(meta['frames'],2)
            self.assertEqual(int(z['floor_counts'].sum()),2)
        self.assertFalse((self.node.folder/'camera_checkpoint.pending.npz').exists())

    def test_partial_return_never_upgrades(self):
        for i in range(5):
            self.assertEqual(self.sample(i,[[.51,.01,.01]]),(.15,0.,0.))
        self.assertIsNone(self.node.home_control)
        self.node.home_requested=True
        self.assertEqual(self.sample(5),(0.,0.,0.))
        self.assertEqual(self.node.departure['trigger'],'operator_request')
        self.assertEqual(self.e.active_result.state,'PARTIAL_UNRESOLVED')
        self.dispatch(1.1)
        self.dispatch(1.8)
        self.assertTrue(self.node.home_control.success)
        self.assertEqual(self.e.active_result.state,'PARTIAL_UNRESOLVED')

    def test_full_stability_triggers_home_and_revalidation(self):
        for i in range(28):self.sample(i)
        self.assertEqual(self.node.departure['trigger'],'camera_coverage_complete')
        self.assertTrue((self.node.folder/'camera_at_return.npz').is_file())
        self.assertEqual(self.e.active_result.state,'COVERAGE_COMPLETE')
        self.e.camera_objective.add_geometry(np.array([[.33,.72,.51]]))
        self.dispatch(5.5)
        self.assertEqual(self.e.active_result.state,'PARTIAL_UNRESOLVED')
        self.assertEqual(self.e.active_result.reasons[0],'coverage_invalidated_on_return')
        self.assertEqual(self.node.departure['coverage']['state'],'COVERAGE_COMPLETE')

    def test_late_blockage_is_always_partial_on_return(self):
        self.sample(0)
        self.e._blocked_return=True
        self.assertEqual(self.sample(1),(0.,0.,0.))
        self.assertEqual(self.node.departure['trigger'],'persistent_blockage_partial')
        self.dispatch(.3)
        self.dispatch(1.)
        self.assertTrue(self.node.home_control.success)
        self.assertEqual(self.e.active_result.state,'PARTIAL_UNRESOLVED')
