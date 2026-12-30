"""Camera ledger tests: no MuJoCo, renderer, ROS or scene truth required."""
import copy
import json
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np
from exploration.camera_coverage import CameraCoverage


class CameraCoverageTests(unittest.TestCase):
    def test_range_finite_and_boundary_filtering(self):
        c=CameraCoverage(min_range=.2,max_range=5.)
        p=[[.199,0,0],[.2,0,0],[5.,0,0],[5.001,0,0],[np.nan,0,0],[np.inf,0,0]]
        c.observe(p,[0,0,0],1.)
        # Queries address cells, so 5.001 shares the valid 5.0 hit's cell.
        np.testing.assert_array_equal(c.counts(p),[0,1,1,1,0,0])
        self.assertEqual(len(c.records),2)
        self.assertEqual(c.counts([[5.2,0,0]])[0],0)

    def test_each_cell_one_vote_per_stamp_even_split_and_out_of_order(self):
        c=CameraCoverage();p=[[1.01,0,0],[1.02,0,0]]
        c.observe(p,[0,0,0],1.)
        c.observe(p,[0,0,0],2.)
        c.observe(p+[[1.21,0,0]],[0,0,0],1.)
        np.testing.assert_array_equal(c.counts([[1.01,0,0],[1.21,0,0]]),[2,1])
        self.assertEqual(c.frames,2)
        c.observe(p,[0,0,0],3.)
        self.assertTrue(c.seen(p).all())
        self.assertFalse(c.report()['distinct_viewpoints_claimed'])

    def test_world_zero_lattice_including_negative_coordinates(self):
        c=CameraCoverage(min_range=0)
        c.observe([[-.01,0,0],[.01,0,0]],[0,0,0],1.)
        self.assertEqual(set(c.records),{(-1,0,0),(0,0,0)})
        np.testing.assert_array_equal(c.export()['origin'],[0,0,0])

    def test_seen_requires_confirmation_and_same_pose_is_valid_repeat(self):
        c=CameraCoverage();p=[[1.,.2,.3]]
        for i in range(3):
            c.observe(p,[0,0,0],i)
            self.assertEqual(bool(c.seen(p)[0]),i==2)
            self.assertEqual(c.counts(p)[0],i+1)
        self.assertEqual(c.report()['confirmed_surface_voxels'],1)
        self.assertAlmostEqual(c.report()['sampled_surface_area_proxy_m2'],.01)
        self.assertIsNone(c.report()['fraction'])
        self.assertIn('PROXY',c.report()['surface_area_measure'])

    def test_gain_monotone_and_nonmutating_with_lidar_candidates(self):
        c=CameraCoverage();p=[[1.,0,0]];scores=[]
        for i in range(4):
            before=pickle.dumps(c)
            gain=c.predict_gain(p)
            self.assertIsInstance(gain,float)
            self.assertEqual(pickle.dumps(c),before)
            scores.append(gain)
            c.observe(p,[0,0,0],i)
        self.assertEqual(scores,[3.,2.,1.,0.])
        unseen=[[2.,0,0]];before=pickle.dumps(c)
        self.assertEqual(c.predict_gain(unseen),3.)
        self.assertFalse(c.seen(unseen)[0]);self.assertEqual(pickle.dumps(c),before)

    def test_weighted_gain_deduplicates_and_invalid_points_ignored(self):
        c=CameraCoverage();p=[[1.01,0,0],[1.02,0,0],[2.,0,0],[np.nan,0,0]]
        self.assertEqual(c.predict_gain(p,[1,2,.5,100]),7.5)
        for weights in ([1],[-1,0,0,0],[np.inf,0,0,0]):
            with self.assertRaises(ValueError):c.predict_gain(p,weights)

    def test_empty_frame_is_not_coverage(self):
        c=CameraCoverage()
        c.observe([],[0,0,0],1)
        c.observe(np.empty((0,3)),[0,0,0],1)
        c.observe([[100,0,0]],[0,0,0],2)
        self.assertEqual(c.frames,2);self.assertFalse(c.records)
        self.assertEqual(c.report()['confirmed_surface_voxels'],0)
        self.assertEqual(c.counts([]).shape,(0,));self.assertEqual(c.seen([]).dtype,bool)
        self.assertEqual(c.predict_gain([]),0.)

    def test_pickle_deepcopy_and_export_are_independent(self):
        c=CameraCoverage();c.observe([[1,0,0]],[0,0,0],1)
        for other in (pickle.loads(pickle.dumps(c)),copy.deepcopy(c),copy.copy(c),c.snapshot()):
            other.observe([[1,0,0]],[0,0,0],1)
            self.assertEqual(other.counts([[1,0,0]])[0],1)
            other.observe([[1,0,0]],[0,0,0],2)
            self.assertEqual(c.counts([[1,0,0]])[0],1)
        a=c.export();a['counts'][:]=99;a['cells'][:]=99
        self.assertEqual(c.counts([[1,0,0]])[0],1)

    def test_save_npz_and_json_metadata(self):
        c=CameraCoverage();c.observe([[1,0,0]],[0,0,0],1)
        with tempfile.TemporaryDirectory() as d:
            for target in (Path(d)/'folder',Path(d)/'explicit.npz'):
                p=c.save(target)
                self.assertTrue(p.is_file())
                meta=json.loads(p.with_suffix('.json').read_text())
                self.assertIsNone(meta['fraction']);self.assertFalse(meta['unknown_free_observed_claimed'])
                with np.load(str(p),allow_pickle=False) as z:
                    np.testing.assert_array_equal(z['counts'],[1])
                    self.assertEqual(json.loads(str(z['metadata_json'])),meta)

    def test_occlusion_and_frustum_are_explicitly_upstream(self):
        c=CameraCoverage();r=c.report()
        self.assertIn('upstream',r['visibility']);self.assertIn('occlusion',r['visibility'])
        self.assertFalse(r['lidar_counts_as_camera']);self.assertFalse(r['normals_used'])
        # It is not a raycaster: caller must not supply an occluded endpoint.
        from exploration import camera_coverage
        self.assertIn('first visible',camera_coverage.__doc__)

    def test_invalid_arguments_do_not_mutate(self):
        for kwargs in ({'resolution':0},{'required_frames':0},{'required_frames':2.5},{'required_frames':True},
                       {'min_range':-1},{'max_range':.1},{'resolution':float('nan')}):
            with self.assertRaises(ValueError):CameraCoverage(**kwargs)
        c=CameraCoverage();before=pickle.dumps(c)
        for p,o,t in (([[1,2]],[0,0,0],1),([[1,0,0]],[np.nan,0,0],1),([], [0,0,0],float('inf'))):
            with self.assertRaises(ValueError):c.observe(p,o,t)
        self.assertEqual(pickle.dumps(c),before)


if __name__=='__main__':unittest.main()
