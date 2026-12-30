"""Information prediction is optimistic, execution/coverage are never optimistic."""
import json
from pathlib import Path
import unittest
import numpy as np
from .planner import Explorer


class ViewGainTests(unittest.TestCase):
    def make(self):
        c=json.loads(Path(__file__).with_name('config.json').read_text())
        c.update(map_extent_m=4.,coverage_metric='view_3d',view_height_band_m=[0.,1.3],
                 async_selection=False,coverage_period_s=0.)
        e=Explorer(c,(0,0,0));e.gain_rays=np.array([[1.,0.,0.]])@e.lidar_mount[:3,:3]
        shape=tuple((n+1)//2 for n in e.map.shape)
        mask=np.zeros(shape,bool)
        x=e.map.origin[0]+(np.arange(shape[0])+.5)*.1
        mask[x>1.2,:,:]=True
        e.view_masks={'unknown':mask}
        return e

    def test_unknown_ray_can_predict_information_but_never_authorize_motion(self):
        e=self.make();free=e.map.free.copy();hits=e.map.hits.copy()
        self.assertGreater(e._candidate_gain((0,0),0),0.)
        self.assertFalse(e.valid((0,0,0),(.1,0,0)))
        np.testing.assert_array_equal(e.map.free,free);np.testing.assert_array_equal(e.map.hits,hits)
        self.assertFalse(e.evidence.confirmed.any())

    def test_known_occupied_surface_occludes_unknown_behind(self):
        e=self.make();i=e.map.world_to_grid([1.,0.,.5])[0]
        e.map.hits[i,:,:]=3
        self.assertEqual(e._candidate_gain((0,0),0),0.)

    def test_floor_endpoint_reward_requires_new_real_ground_evidence(self):
        e=self.make();e.cfg['ground_view_gain_weight']=.1
        e.cfg['task_bounds']=[-1.5,1.5,-1.5,1.5]
        e.view_masks['unknown'].fill(False)
        direction=np.array([1.,0.,-.5]);direction/=np.linalg.norm(direction)
        e.gain_rays=direction[None,:]@e.lidar_mount[:3,:3]
        self.assertGreater(e._candidate_gain((0,0),0),0.)
        self.assertEqual(int(e.map.support_hits.sum()),0)
        e.map.support_hits.fill(3)
        self.assertEqual(e._candidate_gain((0,0),0),0.)

    def test_reobserving_known_view_bins_is_not_new_view_gain(self):
        e=self.make();e.view_masks['unknown'].fill(False)
        self.assertEqual(e._candidate_gain((0,0),0),0.)


if __name__=='__main__':unittest.main()
