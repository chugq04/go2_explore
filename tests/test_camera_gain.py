"""Camera prediction may use map geometry, never count it as camera evidence."""
import json,unittest
from pathlib import Path
import numpy as np
from exploration.planner import Explorer
from exploration.camera_gain import optical_rays

class CameraGainTests(unittest.TestCase):
    def make(self):
        c=json.loads((Path(__file__).parents[1]/'exploration/office_camera_coverage.json').read_text())
        c.update(map_extent_m=6.,async_selection=False)
        return Explorer(c,(0.,0.,0.))
    def test_clustered_union_counts_repeated_view_once(self):
        from exploration.camera_gain import surface_union
        e=self.make();ledger=e.camera_coverage
        pts=np.array([[.21,.02,.01],[.31,.02,.01],[.91,.02,.01]])
        score,n=surface_union(ledger,pts)
        self.assertEqual(n,2);self.assertGreater(score,0.)
        self.assertEqual(surface_union(ledger,np.vstack((pts,pts))),(score,n))
        for stamp in range(3):ledger.observe(pts,np.zeros(3),stamp)
        self.assertEqual(surface_union(ledger,pts),(0.,0))

    def test_optical_rectangle_and_forward_axis(self):
        rays=optical_rays()
        self.assertTrue((rays[:,2]>0).all())
        np.testing.assert_allclose(np.linalg.norm(rays,axis=1),1.)
        self.assertGreater(np.ptp(rays[:,0]),np.ptp(rays[:,1]))
    def test_lidar_returns_never_fill_camera_ledger(self):
        e=self.make();e.map.free.fill(1);e.map.support_hits.fill(3)
        ix=e.map.world_to_grid([1.,0.,.4])[0];e.map.hits[ix,:,:]=3
        before=e.camera_coverage.report()
        self.assertGreater(e._candidate_gain((0.,0.),0.),0.)
        self.assertEqual(before,e.camera_coverage.report())
    def test_unknown_occludes_known_wall_prediction(self):
        e=self.make();e.map.hits[e.map.world_to_grid([1.,0.,.4])[0],:,:]=3
        self.assertEqual(e._candidate_gain((0.,0.),0.),0.)
    def test_wall_behind_camera_is_not_camera_gain(self):
        e=self.make();e.map.free.fill(1)
        ix=e.map.world_to_grid([-1.,0.,.4])[0];e.map.hits[ix,:,:]=3
        self.assertEqual(e._candidate_gain((0.,0.),0.),0.)
        self.assertGreater(e._candidate_gain((0.,0.),np.pi),0.)

if __name__=='__main__':unittest.main()
