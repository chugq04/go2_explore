import json
from pathlib import Path
import unittest
import numpy as np
from .planner import Explorer
from .start_region import KnownStartRegion
from .voxel import VoxelMap


class StartRegionTests(unittest.TestCase):
    def cfg(self):
        c=json.loads(Path(__file__).with_name('config.json').read_text())
        c['map_extent_m']=4.;c['known_start_region']={'radius_m':.8,'height_m':.7}
        return c

    def test_prior_authorizes_local_initialization_but_is_not_observation(self):
        e=Explorer(self.cfg(),(0,0,0))
        self.assertTrue(e.valid((0,0,0),(.2,0,0)))
        self.assertEqual(e.map.free.sum(),0)
        self.assertEqual(e.map.support_hits.sum(),0)
        self.assertFalse(e.evidence.confirmed.any())
        self.assertFalse(e.valid((0,0,0),(1.2,0,0)))

    def test_prior_cannot_override_observed_collision(self):
        e=Explorer(self.cfg(),(0,0,0))
        e.map.hits[tuple(e.map.world_to_grid([.2,0,.4]))]=1
        self.assertFalse(e.valid((0,0,0),(.2,0,0)))

    def test_prior_does_not_follow_robot(self):
        e=Explorer(self.cfg(),(0,0,0));before=e.start_region.free.copy()
        e.observe(np.empty((0,3)),(.3,0,.5),(.3,0,0),1.)
        np.testing.assert_array_equal(before,e.start_region.free)
        self.assertEqual(e.start_region.report()['center'],[0.,0.])

    def test_full_voxels_not_only_centres_must_be_inside(self):
        v=VoxelMap((-1,-1,-.2),.05,(40,40,24))
        p=KnownStartRegion(v,(0,0),.8,.7)
        ids=np.argwhere(p.free)
        xyz=v.grid_to_world(ids)
        self.assertTrue((np.linalg.norm(abs(xyz[:,:2])+.025,axis=1)<=.8+1e-9).all())
        self.assertTrue((xyz[:,2]-.025>=-1e-9).all())


if __name__=='__main__':unittest.main()
