"""Run: python -m unittest exploration.test_voxel -v (no ROS, files or model assets)."""
import unittest
import numpy as np
from .voxel import VoxelMap


class VoxelTests(unittest.TestCase):
    def make(self, known=True, support=True, **kwargs):
        m = VoxelMap((-2.,-2.,-.2), .05, (80,80,40), **kwargs)
        if known:
            # Ideal, already observed volume for isolated collision/support tests.
            # Online carving and history are tested independently below.
            m.free.fill(1)
        if support:
            xy = np.arange(-1.7,1.71,.05)
            x,y = np.meshgrid(xy,xy)
            floor = np.column_stack((x.ravel(),y.ravel(),np.zeros(x.size)))
            m.update(floor,(0.,0.,.5))
        return m

    @staticmethod
    def plane(z, lo=-1., hi=1., step=.05):
        xy=np.arange(lo,hi+step*.1,step)
        x,y=np.meshgrid(xy,xy)
        return np.column_stack((x.ravel(),y.ravel(),np.full(x.size,z)))

    def test_table_overhead_is_not_wall(self):
        m=self.make()
        m.update(self.plane(.75),(-1.,0.,.5))
        self.assertEqual(m.check_pose(0,0,0).reason,'clear')
        self.assertTrue(m.check_segment((-.5,0,0),(.5,0,0)))
        q=m.query_2d()
        i,j=m.world_to_grid([0.,0.])
        self.assertTrue(q['overhead'][i,j])
        self.assertFalse(q['obstacle'][i,j])

    def test_low_crossbar_rejected(self):
        m=self.make()
        m.update(self.plane(.58,lo=-.2,hi=.2),(-1.,0.,.4))
        self.assertEqual(m.check_pose(0,0,0).reason,'occupied')
        self.assertEqual(m.check_segment((-.8,0,0),(.8,0,0)).reason,'occupied')

    def test_thin_leg_retains_hit_against_ground_rays(self):
        m=self.make()
        leg=np.column_stack((np.full(12,.2),np.full(12,.1),np.linspace(.08,.62,12)))
        m.update(leg,(-1.,0.,.5))
        for i in range(8):m.update(self.plane(0),(-1.,0.,.6))
        self.assertEqual(m.check_pose(0,0,0).reason,'occupied')
        self.assertGreater(m.hits.sum(),0)

    def test_no_support_rejects_known_volume(self):
        m=self.make(support=False)
        self.assertEqual(m.check_pose(0,0,0).reason,'unsupported')

    def test_unknown_body_rejected_with_floor(self):
        m=self.make(known=False)
        r=m.check_pose(0,0,0)
        self.assertEqual(r.reason,'unknown')
        self.assertGreater(r.details['unknown_fraction'],0.)
        self.assertGreater(m.query_2d()['unknown_fraction'].max(),.9)

    def test_narrow_corridor_allows_straight_not_turn(self):
        m=self.make()
        x,z=np.meshgrid(np.arange(-1.3,1.31,.04),np.arange(.08,.71,.04))
        for y in (-.35,.35):m.update(np.column_stack((x.ravel(),np.full(x.size,y),z.ravel())),(0,0,.4))
        self.assertTrue(m.check_segment((-.6,0,0),(.6,0,0)))
        self.assertEqual(m.check_pose(0,0,np.pi/2).reason,'occupied')
        r=m.check_segment((0,0,0),(0,0,np.pi/2))
        self.assertEqual(r.reason,'occupied')
        self.assertGreater(r.details['fraction'],0.)
        self.assertLess(r.details['fraction'],1.)

    def test_current_bootstrap_does_not_paint_evidence(self):
        m=self.make(known=False,support=False)
        points=np.empty((0,3))
        m.update(points,(0,0,.5),base_pose=(0,0,0),stamp=3.)
        self.assertTrue(m.check_pose(0,0,0))
        self.assertEqual(m.check_pose(.05,0,0).reason,'unknown')
        self.assertEqual(m.check_pose(.5,0,0).reason,'unsupported')
        self.assertEqual(m.free.sum(),0)
        self.assertEqual(m.support_hits.sum(),0)
        m.update(np.array([[.1,0,.4]]),(-1.,0.,.4))
        self.assertEqual(m.check_pose(0,0,0).reason,'occupied')

    def test_support_is_only_local_neighbourhood(self):
        m=self.make(known=False,support=False,support_radius=.12)
        p=np.array([[0.,0.,0.]])
        original=p.copy();sensor=np.array([0.,0.,.5]);scopy=sensor.copy()
        m.update(p,sensor)
        q=m.query_2d(); centre=m.world_to_grid([0.,0.])
        self.assertEqual(q['support'].sum(),1)
        self.assertLess(q['supported'].sum(),30)
        self.assertTrue(q['supported'][tuple(centre+[1,0])])
        self.assertFalse(q['supported'][tuple(centre+[3,0])])
        self.assertEqual(q['height'][tuple(centre)],0.)
        self.assertTrue(np.array_equal(p,original) and np.array_equal(sensor,scopy))

    def test_ray_stops_before_return_and_keeps_history(self):
        m=self.make(known=False,support=False)
        m.update(np.array([[1.,0.,.4]]),(-1.,0.,.4))
        a,b=m.world_to_grid([[0.,0.,.4],[1.3,0.,.4]])
        self.assertGreater(m.free[tuple(a)],0)
        self.assertEqual(m.free[tuple(b)],0)
        old=m.free.copy();m.update(np.array([[0.,1.,.4]]),(0.,-1.,.4))
        self.assertTrue(np.all(m.free>=old))
        self.assertTrue(m.hits[tuple(m.world_to_grid([1.,0.,.4]))])

    def test_outside_map_unknown(self):
        m=self.make()
        self.assertEqual(m.check_pose(1.9,0,0).reason,'unknown')
        self.assertEqual(m.check_pose(0,0,0,ground_z=2.).reason,'unknown')

    def test_unknown_policy_is_explicit_per_column(self):
        m=self.make(max_unknown_fraction=.2)
        m.free[:,:,7]=0
        r=m.check_pose(0,0,0)
        self.assertTrue(r)
        self.assertGreater(r.details['unknown_fraction'],0)
        self.assertEqual(m.query_2d()['known_free'].dtype,np.dtype(bool))
        self.assertFalse(m.query_2d()['known_free'][39,39])
        self.assertTrue(m.query_2d()['permissive_free'][39,39])
        m.free[39,39,:]=0
        self.assertEqual(m.check_pose(0,0,0).reason,'unknown')

    def test_local_evidence_is_nonmutating_and_bounds_count_unknown(self):
        m=self.make(known=False,support=False)
        centre=m.world_to_grid([0.,0.,.4])
        q=tuple(centre)
        m.free[q]=1
        world=m.grid_to_world(centre[None,:])
        before=m.free.copy()
        out=m.local_evidence(world,radius=.05)
        self.assertTrue(out['center_free'][0])
        self.assertAlmostEqual(out['free_fraction'][0],1/27,places=6)
        self.assertTrue(np.array_equal(m.free,before))
        m.hits[q]=1
        out=m.local_evidence(world,radius=.05)
        self.assertFalse(out['center_free'][0])
        self.assertTrue(out['center_occupied'][0])
        self.assertEqual(out['free_fraction'][0],0.)
        out=m.local_evidence(np.array([[50,0,.4]]))
        self.assertFalse(out['inside'][0])
        self.assertEqual(out['unknown_fraction'][0],1.)

    def test_support_wrong_floor_rejected(self):
        m=self.make()
        self.assertEqual(m.check_pose(0,0,0,ground_z=.3).reason,'unsupported')

    def test_distinct_floor_beams_one_endpoint_and_one_vote_per_frame(self):
        origin=(0.,0.,.5)
        rays=np.array([[1.001,.101,0.],[1.049,.149,0.]])
        ordinary=self.make(False,False)
        dense=self.make(False,False)
        ordinary.update(rays,origin,stamp=1.)
        for _ in range(2):
            dense.update(rays,origin,stamp=1.,dense_ground=True)
        self.assertEqual(dense.free_scan_counts.max(),1)
        self.assertEqual(dense.support_hits.max(),1)
        new=np.argwhere((dense.free>0)&(ordinary.free==0))
        self.assertTrue(len(new))
        # Independent slab intersection with the actual finite beams.
        for cell in new:
            lo=dense.origin+cell*dense.resolution
            hi=lo+dense.resolution
            direction=rays-origin
            a,b=(lo-origin)/direction,(hi-origin)/direction
            begin=np.maximum(0.,np.min([a,b],axis=0).max(axis=1))
            end=np.minimum(1.-.01/np.linalg.norm(direction,axis=1),np.max([a,b],axis=0).min(axis=1))
            self.assertTrue((begin<=end).any())
        dense.update(rays,origin,stamp=2.,dense_ground=True)
        self.assertTrue((dense.free_scan_counts[tuple(new.T)]==2).all())

    def test_dense_ground_respects_occlusion_and_never_erases_hits(self):
        m=self.make(False,False)
        sensor=(0.,0.,.5)
        obstacle=(.8,.025,.10)
        m.update([obstacle],sensor,stamp=1.,dense_ground=True)
        self.assertEqual(m.free[tuple(m.world_to_grid([.93,.03,.035]))],0)
        m.update([[1.,.03,0.]],sensor,stamp=2.,dense_ground=True)
        self.assertEqual(m.hits[tuple(m.world_to_grid(obstacle))],1)
        self.assertEqual(m.free[tuple(m.world_to_grid([1.06,.03,.0]))],0)


if __name__=='__main__':unittest.main()
