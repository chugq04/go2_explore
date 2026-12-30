"""Exact pre/post checker equivalence, including mutable maps and geometry copies.

No timing assertions: performance varies with host load. The frozen reference is
only a test oracle, not an alternate production safety path. No semantics relax.
"""
import copy
from pathlib import Path
import sys,types,unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from exploration.envelope_map import EnvelopeVoxelMap
from exploration.body_envelope import BodyEnvelope,Margins

REFERENCE=ROOT/'tests/performance_queries/reference_envelope_map.py.txt'
module=types.ModuleType('exploration._envelope_reference')
module.__package__='exploration'
exec(compile(REFERENCE.read_text(),str(REFERENCE),'exec'),module.__dict__)
Reference=module.EnvelopeVoxelMap


def pair(profile='general_slow',resolution=.05):
    shape=tuple(int(round(x/resolution)) for x in (4,4,1.5))
    a=EnvelopeVoxelMap((-2,-2,-.2),resolution,shape,profile=profile)
    b=Reference((-2,-2,-.2),resolution,shape,profile=profile)
    return a,b


class ExactGeometryTests(unittest.TestCase):
    def test_randomized_cells_preserve_exact_array_order(self):
        rng=np.random.default_rng(938)
        for profile in ('general_slow','low_speed_straight'):
            for r in (.05,.025):
                a,b=pair(profile,r)
                for i in range(55):
                    pose=(*rng.uniform(-.8,.8,2),rng.uniform(-np.pi,np.pi),rng.uniform(-.01,.01))
                    np.testing.assert_array_equal(a.envelope_cells(*pose),b.envelope_cells(*pose))
                    np.testing.assert_array_equal(a.envelope_cells(*pose),b.envelope_cells(*pose))

    def test_queries_preserve_results_after_map_changes(self):
        a,b=pair()
        for m in (a,b):m.free.fill(1);m.support_hits.fill(1)
        poses=[(0,0,0),(.017,-.011,.237),(.2,.1,-.9)]
        for p in poses:
            self.assertEqual(a.check_pose(*p),b.check_pose(*p))
        voxel=tuple(a.envelope_cells(*poses[1])[123])
        for m in (a,b):m.hits[voxel]=1
        self.assertEqual(a.check_pose(*poses[1]),b.check_pose(*poses[1]))
        self.assertEqual(a.check_pose(*poses[1]).reason,'occupied')
        for m in (a,b):m.hits[voxel]=0;m.free[voxel]=0
        self.assertEqual(a.check_pose(*poses[1]),b.check_pose(*poses[1]))
        self.assertEqual(a.check_pose(*poses[1]).reason,'unknown')
        for m in (a,b):m.free.fill(0)
        for p in poses:
            self.assertEqual(a.check_pose(*p,current_pose=(0,0,0)),b.check_pose(*p,current_pose=(0,0,0)))

    def test_segment_preserves_first_failure_and_sampling(self):
        a,b=pair()
        for m in (a,b):m.free.fill(1);m.support_hits.fill(1)
        for start,end in [((0,0,0),(.15,0,0)),((0,0,0),(0,0,.4)),((.1,0,.2),(.3,0,.2))]:
            self.assertEqual(a.check_segment(start,end),b.check_segment(start,end))
        cell=tuple(a.world_to_grid([.44,0,.33]))
        for m in (a,b):m.hits[cell]=1
        self.assertEqual(a.check_segment((0,0,0),(.15,0,0)),b.check_segment((0,0,0),(.15,0,0)))

    def test_copy_with_reduced_geometry_cannot_use_original_cells(self):
        a,b=pair();p=(.013,.007,.237,0.)
        original=a.envelope_cells(*p).copy()
        aa,bb=copy.copy(a),copy.copy(b)
        from dataclasses import replace
        for m in (aa,bb):m.envelope=BodyEnvelope('general_slow',margins=replace(m.envelope.margins,tracking_xy=0.))
        np.testing.assert_array_equal(aa.envelope_cells(*p),bb.envelope_cells(*p))
        self.assertFalse(np.array_equal(original,aa.envelope_cells(*p)))
        np.testing.assert_array_equal(a.envelope_cells(*p),original)
        for m in (aa,bb):m.envelope=BodyEnvelope('low_speed_straight');m.profile='low_speed_straight'
        np.testing.assert_array_equal(aa.envelope_cells(*p),bb.envelope_cells(*p))

    def test_inplace_geometry_origin_resolution_shape_are_keyed(self):
        a,b=pair();p=(.013,.007,.237,0.)
        a.envelope_cells(*p)
        for m in (a,b):
            m.envelope.primitives=m.envelope.primitives.copy()
            m.envelope.primitives[0,1,0]+=.07
        np.testing.assert_array_equal(a.envelope_cells(*p),b.envelope_cells(*p))
        for m in (a,b):m.origin[:2]+=.007
        np.testing.assert_array_equal(a.envelope_cells(*p),b.envelope_cells(*p))
        for m in (a,b):m.resolution=.0499
        np.testing.assert_array_equal(a.envelope_cells(*p),b.envelope_cells(*p))
        for m in (a,b):m.shape=(10,10,10)
        with self.assertRaises(ValueError):a.envelope_cells(*p)
        with self.assertRaises(ValueError):b.envelope_cells(*p)

    def test_returned_array_cannot_corrupt_cache(self):
        a,b=pair();p=(.013,.007,.237,0.)
        first=a.envelope_cells(*p);first.fill(-9)
        np.testing.assert_array_equal(a.envelope_cells(*p),b.envelope_cells(*p))
        for i in range(300):a.envelope_cells(.001*i,0,0)
        self.assertLessEqual(len(a._cell_cache),256)


if __name__=='__main__':unittest.main()
