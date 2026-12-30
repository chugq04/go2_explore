"""Conservative opt-in outlier cleanup; no simulator or ROS dependencies."""
import unittest
import numpy as np
from exploration.voxel import VoxelMap


class Outliers(unittest.TestCase):
    hit=np.array([.025,.025,.085])

    def make(self,enabled=True,prior=3,support=True):
        m=VoxelMap((-1,-1,-.2),.05,(60,60,40),outlier_cleanup=enabled,ray_batch=1)
        if support:m.update(np.array([[.025,.025,0.]]),(.025,.025,.025),stamp=-1.)
        for i in range(prior):self.beam(m,i*.1,0.)
        m.update(self.hit[None,:],(-.5,.025,.085),stamp=.5)
        return m

    def beam(self,m,stamp,dy=0.,offset_z=0.,extra=.5):
        sensor=np.array([-.5,.025+dy,.085+offset_z])
        target=self.hit+np.array([0,0,offset_z])
        direction=target-sensor;direction/=np.linalg.norm(direction)
        endpoint=target+extra*direction
        m.update(endpoint[None,:],sensor,stamp=stamp)

    def evidence(self,m):return m.conflict_evidence(m.world_to_grid(self.hit)[None,:])[0]
    def active(self,m):return bool(m.hits[tuple(m.world_to_grid(self.hit))])

    def test_single_hit_clears_only_after_all_gates(self):
        m=self.make();self.assertTrue(self.active(m))
        for t,y in [(0.6,0.),(.9,.04),(1.2,.08)]:self.beam(m,t,y)
        self.assertTrue(self.active(m))
        self.beam(m,1.6,.12)
        self.assertFalse(self.active(m));e=self.evidence(m)
        self.assertTrue(e['cleared']);self.assertEqual(e['frame_count'],1)
        self.assertEqual(e['counterframes'],4);self.assertGreaterEqual(e['baseline_m'],.1)
        self.assertEqual(m.raw_hit_history[tuple(m.world_to_grid(self.hit))],1)
        self.assertGreater(m.free[tuple(m.world_to_grid(self.hit))],0)

    def test_disabled_keeps_persistent_occupancy(self):
        m=self.make(False)
        for i in range(8):self.beam(m,1.+i*.2,i*.04)
        self.assertTrue(self.active(m))

    def test_no_prior_free_cannot_clear(self):
        m=self.make(prior=2)
        for i in range(8):self.beam(m,1.+i*.2,i*.04)
        self.assertTrue(self.active(m))

    def test_no_actual_same_column_support_cannot_clear(self):
        m=self.make(support=False)
        for i in range(8):self.beam(m,1.+i*.2,i*.04)
        self.assertTrue(self.active(m))
        self.assertFalse(self.evidence(m)['floor_support'])

    def test_repeated_positive_resets_and_protects(self):
        m=self.make()
        for i in range(3):self.beam(m,.7+i*.1,.04*i)
        m.update(self.hit[None,:],(-.5,.025,.085),stamp=1.1)
        self.assertEqual(self.evidence(m)['counterframes'],0)
        for i in range(8):self.beam(m,1.5+i*.2,i*.04)
        self.assertTrue(self.active(m));self.assertEqual(self.evidence(m)['frame_count'],2)

    def test_three_voxel_structure_protected(self):
        m=self.make()
        extra=np.array([self.hit+[.05,0,0],self.hit+[0,.05,0]])
        m.update(extra,(-.5,.025,.085),stamp=.55)
        for i in range(8):self.beam(m,1.+i*.2,i*.04)
        self.assertTrue(self.active(m));self.assertEqual(self.evidence(m)['structure_size'],3)

    def test_same_stamp_batches_never_count_multiple_frames(self):
        m=self.make()
        for i in range(9):self.beam(m,1.6,i*.04)
        self.assertTrue(self.active(m));self.assertEqual(self.evidence(m)['counterframes'],1)
        # Existing free counter does not count duplicates of one scan either.
        self.assertLessEqual(self.evidence(m)['free_scan_counts'],5)

    def test_need_baseline_and_time(self):
        m=self.make()
        for i in range(5):self.beam(m,.6+i*.05,i*.04)
        self.assertTrue(self.active(m))
        n=self.make()
        for i in range(8):self.beam(n,1.+i*.2,0.)
        self.assertTrue(self.active(n));self.assertEqual(self.evidence(n)['baseline_m'],0.)

    def test_wrong_height_ray_and_short_termination_not_counterevidence(self):
        for offset,extra in [(.03,.5),(0.,.05)]:
            m=self.make()
            for i in range(8):self.beam(m,1.+i*.2,i*.04,offset,extra)
            self.assertTrue(self.active(m));self.assertEqual(self.evidence(m)['counterframes'],0)

    def test_single_frame_many_beams_counts_once(self):
        m=VoxelMap((-1,-1,-.2),.05,(60,60,40),outlier_cleanup=True,ray_batch=1)
        beam=np.tile([[.8,.025,.085]],(30,1))
        m.update(beam,(-.5,.025,.085),stamp=0.)
        cell=tuple(m.world_to_grid(self.hit))
        self.assertEqual(m.free_scan_counts[cell],1)
        m.update(beam,(-.5,.025,.085),stamp=0.)
        self.assertEqual(m.free_scan_counts[cell],1)

    def test_high_single_hit_is_never_cleanup_candidate(self):
        old=self.hit.copy()
        try:
            self.hit=np.array([.025,.025,.20])
            m=self.make()
            # Match exact high hit with later through-beams, not floor projection.
            for i in range(8):
                origin=np.array([-.5,.025+i*.04,.20]);direction=self.hit-origin
                direction/=np.linalg.norm(direction)
                m.update((self.hit+.5*direction)[None,:],origin,stamp=1.+i*.2)
            self.assertTrue(self.active(m))
        finally:self.hit=old

    def test_no_stamp_does_not_clear(self):
        m=self.make()
        for i in range(8):self.beam(m,None,i*.04)
        self.assertTrue(self.active(m));self.assertEqual(self.evidence(m)['counterframes'],0)

    def test_distinct_free_counter_and_unknown_unchanged(self):
        m=self.make();before=m.free.copy();unknown=m.free==0
        # Empty observations do not free volume, age alone cannot clear.
        for t in [2.,3.,4.,5.]:m.update(np.empty((0,3)),(-.5,0,.5),stamp=t)
        self.assertTrue(self.active(m));self.assertTrue(np.array_equal(before,m.free))
        self.assertTrue(np.array_equal(unknown,m.free==0))
        e=self.evidence(m);self.assertEqual(e['prior_free_scans'],3)


if __name__=='__main__':unittest.main()
