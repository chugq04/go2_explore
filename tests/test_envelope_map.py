"""Measured multi-layer geometry changes collision volume, never observation evidence."""
from pathlib import Path
import sys,unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from exploration.envelope_map import EnvelopeVoxelMap
from exploration.voxel import VoxelMap


class EnvelopeMapTests(unittest.TestCase):
    def grid(self,profile='general_slow'):
        m=EnvelopeVoxelMap((-1,-1,-.2),.025,(80,80,44),profile=profile)
        # A fully observed, supported fixture; online acquisition is tested independently.
        m.free.fill(1);m.support_hits.fill(1)
        return m

    def test_fast_cells_match_independent_sat(self):
        m=self.grid()
        a=m.envelope_cells(.013,.007,.237)
        b=m.envelope.cells(m,.013,.007,.237,0)
        b=b[m.origin[2]+(b[:,2]+1)*m.resolution>.06+1e-9]
        self.assertEqual(set(map(tuple,a)),set(map(tuple,b)))

    def test_high_rear_void_is_not_body(self):
        m=self.grid();p=(-.35,.20,.60)
        m.hits[tuple(m.world_to_grid(p))]=1
        self.assertTrue(m.check_pose(0,0,0))
        old=VoxelMap(m.origin,m.resolution,m.shape);old.free.fill(1);old.support_hits.fill(1)
        old.hits[:]=m.hits
        self.assertEqual(old.check_pose(0,0,0).reason,'occupied')

    def test_lidar_top_is_preserved(self):
        m=self.grid();m.hits[tuple(m.world_to_grid((.18,0,.57)))]=1
        self.assertEqual(m.check_pose(0,0,0).reason,'occupied')

    def test_low_can_straight_not_turn_general_rejects_narrow(self):
        m=self.grid('low_speed_straight')
        x,z=np.meshgrid(np.arange(-.8,.81,.025),np.arange(.08,.63,.025))
        for y in (-.27,.27):
            points=np.column_stack((x.ravel(),np.full(x.size,y),z.ravel()))
            cells=m.world_to_grid(points);m.hits[tuple(cells.T)]=1
        self.assertTrue(m.check_segment((-.2,0,0),(.2,0,0)))
        self.assertEqual(m.check_segment((0,0,0),(0,0,.1)).reason,'profile_constraint')
        general=self.grid();general.hits[:]=m.hits
        self.assertEqual(general.check_pose(0,0,0).reason,'occupied')

    def test_unknown_and_missing_support_remain_blocked(self):
        m=self.grid();m.free.fill(0)
        self.assertEqual(m.check_pose(0,0,0).reason,'unknown')
        m.free.fill(1);m.support_hits.fill(0);m._support_cache=None
        self.assertEqual(m.check_pose(0,0,0).reason,'unsupported')

    def test_self_overlap_never_authorizes_new_unknown_front_volume(self):
        m=self.grid('low_speed_straight')
        point=(.4375,0.,.33)
        self.assertFalse(m.envelope.contains([point])[0])
        self.assertTrue(m.envelope.contains([[point[0]-.05,point[1],point[2]]])[0])
        m.free[tuple(m.world_to_grid(point))]=0
        old=m.free.copy()
        result=m.check_segment((0,0,0),(.05,0,0),current_pose=(0,0,0))
        self.assertEqual(result.reason,'unknown')
        np.testing.assert_array_equal(m.free,old)

    def test_general_rejects_unvalidated_mixed_arc(self):
        m=self.grid()
        self.assertEqual(m.check_segment((0,0,0),(.1,0,.1)).reason,'profile_constraint')
        self.assertTrue(m.check_segment((0,0,0),(0,0,.1)))


if __name__=='__main__':unittest.main()
