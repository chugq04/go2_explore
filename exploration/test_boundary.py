import unittest
import numpy as np
from .boundary import UpperWallBoundary
from .voxel import VoxelMap


class BoundaryTests(unittest.TestCase):
    def room(self,missing=False,z=2.3):
        v=VoxelMap((-1,-1,-.2),.05,(200,200,54))
        k=v.world_to_grid([0,0,z])[2]
        v.hits[20,20:181,k]=1
        if not missing:v.hits[180,20:181,k]=1
        v.hits[20:181,20,k]=1;v.hits[20:181,180,k]=1
        return v

    def test_requires_stability_and_observer_baseline(self):
        b=UpperWallBoundary();v=self.room()
        self.assertFalse(b.update(v,(1,1),0).trusted)
        self.assertFalse(b.update(v,(1,1),8).trusted)
        r=b.update(v,(1.5,1),9)
        self.assertTrue(r.trusted,r)
        np.testing.assert_allclose(r.bounds,[0,8.05,0,8.05])

    def test_missing_side_not_guessed(self):
        b=UpperWallBoundary();v=self.room(missing=True)
        self.assertFalse(b.update(v,(1,1),0).trusted)
        self.assertFalse(b.update(v,(2,1),8).trusted)

    def test_furniture_height_not_a_room(self):
        b=UpperWallBoundary();v=self.room(z=1.9)
        self.assertEqual(b.update(v,(1,1),0).reason,'insufficient_upper_wall_evidence')

    def test_new_extent_resets_stability(self):
        b=UpperWallBoundary();v=self.room()
        b.update(v,(1,1),0);self.assertTrue(b.update(v,(2,1),8).trusted)
        k=v.world_to_grid([0,0,2.3])[2]
        v.hits[188,20:181,k]=1
        self.assertFalse(b.update(v,(2,1),9).trusted)

    def test_rays_do_not_create_wall_or_free_evidence(self):
        v=self.room();a=v.free.copy();h=v.hits.copy()
        b=UpperWallBoundary();b.update(v,(1,1),0)
        np.testing.assert_array_equal(v.free,a);np.testing.assert_array_equal(v.hits,h)


if __name__=='__main__':unittest.main()
