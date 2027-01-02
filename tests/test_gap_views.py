"""Gap visibility and unknown-space regression tests."""
import unittest
import numpy as np
from exploration.gap_views import clear_ray, floor_components, visible_floor
from exploration.camera_objective import measured_geometry
from exploration.async_select import snapshot
from tests.test_camera_objective import fixture


class GapViewTests(unittest.TestCase):
    def setUp(self):
        self.e=fixture()
        self.m=self.e.map
        self.m.free.fill(1)
        self.e.grid=self.m.query_2d()

    def test_unseen_near_field_and_occupied_occlude(self):
        m=self.m
        a=np.array([-.72,.20,.32])
        b=np.array([.3,.21,0.])
        self.assertTrue(clear_ray(m,a,b))
        idx=tuple(m.world_to_grid(a))
        m.free[idx]=0
        self.assertFalse(clear_ray(m,a,b))
        m.free[idx]=1
        m.hits[tuple(m.world_to_grid((a+b)*.5))]=1
        self.assertFalse(clear_ray(m,a,b))
        self.assertFalse(clear_ray(m,a,[6.,0.,0.]))

    def test_fov_range_and_map_do_not_vote(self):
        e=self.e
        self.assertTrue(visible_floor(e,[-.95,0],0.,[.95,0.]))
        self.assertFalse(visible_floor(e,[-.95,0],np.pi,[.95,0.]))
        self.assertFalse(visible_floor(e,[-.95,0],0.,[-.50,0.]))
        self.assertEqual(e.camera_coverage.frames,0)

    def test_open_and_overhead_components_survive_separate(self):
        e=self.e
        xy=np.array([[-.35,.05],[-.25,.05],[-.15,.05],[.55,.85]])
        ix=self.m.world_to_grid(xy)
        self.m.support_hits[tuple(ix.T)]=3
        e.grid['overhead'][tuple(ix[2])]=True
        gaps=floor_components(e)
        self.assertEqual(sorted(g['cells'] for g in gaps),[1,1,2])
        self.assertEqual(sum(g['overhead'] for g in gaps),1)
        for i in range(3):
            e.camera_coverage.observe([[-.15,.05,0.]],[0.,0.,.4],i)
        self.assertFalse(any(g['overhead'] for g in floor_components(e)))
        other=snapshot(e)
        self.assertIsNone(other.camera_objective)
        self.assertEqual(floor_components(other),floor_components(e))
        e.boundary_trusted=False
        self.assertEqual(floor_components(e),[])

    def test_geometry_matches_raw_lidar_blocks(self):
        e,m=self.e,self.m
        rng=np.random.default_rng(42)
        m.free_scan_counts[:]=rng.integers(0,4,m.shape)
        m.raw_hit_history[:]=rng.integers(0,4,m.shape)
        m.support_hits[:]=rng.integers(0,4,m.shape[:2])
        task=e.task()
        task[:15,:]=False
        task[25:33,33:45]=False
        v=e.view_coverage
        counts=m.raw_hit_history.copy()
        idx=m.world_to_grid([0.,0.,0.])[2]
        counts[:,:,idx]=np.maximum(counts[:,:,idx],m.support_hits)
        original=v.evaluate_masks(e.task_volume() & task[:,:,None],m.free_scan_counts,counts)
        actual,diagnostic=measured_geometry(m,task,e.camera_objective.band,v.factor)
        for key in ['observed','task']:
            np.testing.assert_array_equal(original[key],actual[key])
        np.testing.assert_array_equal(actual['unknown'],actual['task']&~actual['observed'])
        self.assertFalse(actual['inferred'].any())
        self.assertLessEqual(diagnostic['fraction'],1.)


class InspectionOrderTests(unittest.TestCase):
    def test_measured_chord_penalizes_reversal_but_keeps_the_only_exit(self):
        from tests.test_window_route import turn_fixture
        from exploration.gap_views import inspection_order
        e,path=turn_fixture()
        e.cfg.update(local_navigation=True,camera_route='adaptive',penalize_retrace=True)
        back=(10.,path[-1],{})
        side=(8.,(0.,1.5,np.pi/2),{})
        self.assertEqual(inspection_order(e,[back,side]),[side,back])
        self.assertTrue(e.selection_stats['gap_departures']['reordered'])
        self.assertEqual(inspection_order(e,[back]),[back])
        e.history=e.history[41:]
        self.assertEqual(inspection_order(e,[back,side]),[back,side])
