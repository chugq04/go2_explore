"""Sensor-only sweep proposals cannot convert occupancy/unknown into permission."""
from pathlib import Path
import sys,json,unittest
import numpy as np
from scipy import ndimage as ndi
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from exploration.planner import Explorer
from exploration.sweep import choose_sweep


def make():
    c=json.loads((ROOT/'exploration/office_view_coverage.json').read_text())
    c.update(map_extent_m=8.,async_selection=False,corridor_sweeps=True)
    e=Explorer(c,(0.,0.,0.));e.map.free.fill(1);e.map.support_hits.fill(3)
    e.grid=e.map.query_2d();e.history=[[0.,0.,0.,0.]];e.selection_stats={};return e


class SweepTests(unittest.TestCase):
    def test_long_forward_leg_and_all_actual_edges_are_checked(self):
        e=make();before=e.map.free.copy();calls=[];original=e.valid
        def valid(a,b):
            good=original(a,b)
            if good:calls.append((tuple(a),tuple(b)))
            return good
        e.valid=valid
        proposal=choose_sweep(e,np.full(e.map.shape[:2],3.))
        self.assertIsNotNone(proposal);path,gain,info=proposal
        self.assertGreater(info['length_m'],2.)
        self.assertAlmostEqual(path[-1][2],0.)
        self.assertTrue(all((tuple(a),tuple(b)) in calls for a,b in zip(path,path[1:])))
        np.testing.assert_array_equal(e.map.free,before)
        self.assertFalse(e.evidence.confirmed.any())

    def test_occupied_midpoint_is_not_a_safe_corridor(self):
        e=make();i=e.map.world_to_grid([1.,0.,.3])[0];e.map.hits[i,:,:]=1
        e.grid=e.map.query_2d();clear=ndi.distance_transform_edt(~e.grid['obstacle'])*e.map.resolution
        proposal=choose_sweep(e,clear)
        if proposal:
            path,_,_=proposal
            self.assertTrue(all(e.valid(a,b) for a,b in zip(path,path[1:])))
            self.assertLess(path[-1][0],1.)

    def test_unknown_future_cannot_become_a_safe_pose_by_prediction(self):
        e=make();e.map.free.fill(0);e.pose=np.array([.7,0.,0.]);e._physical_pose=np.zeros(3)
        proposal=choose_sweep(e,np.full(e.map.shape[:2],3.))
        self.assertIsNone(proposal)

    def test_roof_cannot_be_entered_as_a_partial_goal(self):
        e=make();roof=np.zeros(e.map.shape[:2],bool)
        ix=e.map.world_to_grid([1.,0.]);roof[ix[0]:,:]=True;e.grid['overhead']=roof
        proposal=choose_sweep(e,np.full(e.map.shape[:2],3.))
        if proposal:self.assertFalse(roof[tuple(e.map.world_to_grid(proposal[0][-1][:2]))])


if __name__=='__main__':unittest.main()
