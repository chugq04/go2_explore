"""Run: python -m unittest exploration.test_coverage -v (NumPy/SciPy only)."""
import unittest
import numpy as np

from exploration.coverage import (Coverage, CoverageState as S, Candidate,
                                  UnresolvedRegion, ObservationEvidence)


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.task = np.ones((100, 100), dtype=bool)
        self.clear = np.ones_like(self.task)
        self.solid = np.zeros_like(self.task)

    def check(self, coverage, now, **kw):
        return coverage.check(self.task, self.clear, self.solid,
                              boundary_trusted=True, now=now, **kw)

    def test_simple_complete_waits_five_seconds(self):
        c = Coverage(.05)
        self.assertEqual(self.check(c, 0).state, S.EXPLORING)
        self.assertEqual(self.check(c, 5).state, S.STABILIZING)
        self.assertEqual(self.check(c, 9.99).state, S.STABILIZING)
        self.assertTrue(self.check(c, 10).complete)

    def test_unknown_boundary_cannot_complete_at_start(self):
        c = Coverage(.05)
        for t in (0, 10, 100):
            r = c.check(self.task, self.clear, self.solid, now=t)
            self.assertFalse(r.complete)
            self.assertIn('boundary_untrusted', r.reasons)

    def test_fixed_task_needs_trust_but_no_boundary_delay(self):
        c = Coverage(.05)
        self.assertEqual(self.check(c, 0, task_fixed=True).state, S.STABILIZING)
        self.assertTrue(self.check(c, 5, task_fixed=True).complete)

    def test_large_blind_region_behind_cabinet(self):
        # Only 1% unknown, but 0.25 m² and >=0.30 m inscribed diameter.
        self.clear[30:40, 30:40] = False
        r = self.check(Coverage(.05), 0, task_fixed=True)
        self.assertGreater(r.fraction, .97)
        self.assertIn('unknown_component_too_large', r.reasons)
        self.assertIn('unknown_can_hide_object', r.reasons)

    def test_long_narrow_blind_strip(self):
        self.clear[30:32, 20:80] = False
        r = self.check(Coverage(.05), 0, task_fixed=True)
        self.assertLess(r.max_unknown_diameter, .30)
        self.assertIn('unknown_component_too_large', r.reasons)
        self.assertFalse(r.complete)

    def test_diameter_independent_of_area_threshold(self):
        self.clear[30:36, 30:36] = False
        r = self.check(Coverage(.05, max_unknown_area=1.), 0, task_fixed=True)
        self.assertNotIn('unknown_component_too_large', r.reasons)
        self.assertIn('unknown_can_hide_object', r.reasons)

    def test_unreachable_unknown_never_shrinks_denominator(self):
        c = Coverage(.05, unresolved_seconds=5.)
        self.clear[20:40, 20:40] = False
        region = ~self.clear
        r = self.check(c, 0, unresolved=[UnresolvedRegion('temporarily_blocked', region)])
        self.assertEqual(r.denominator_cells, 10000)
        shrunk = self.task & ~region
        r = c.check(shrunk, self.clear, self.solid, True, 5,
                    unresolved=[UnresolvedRegion('temporarily_blocked', region)])
        self.assertEqual(r.denominator_cells, 10000)
        self.assertIn('task_shrink_rejected', r.reasons)
        self.assertEqual(r.state, S.PARTIAL_UNRESOLVED)

    def test_meaningful_reachable_candidate_keeps_exploring(self):
        c = Coverage(.05)
        for t in (0, 10, 20):
            r = self.check(c, t, candidates=[Candidate(True, .2)], task_fixed=True)
            self.assertEqual(r.state, S.EXPLORING)
        self.assertEqual(self.check(c, 21, task_fixed=True).state, S.STABILIZING)
        self.assertTrue(self.check(c, 26, task_fixed=True).complete)

    def test_critical_small_viewpoint_overrides_gain(self):
        r = self.check(Coverage(.05), 0, candidates=[Candidate(True, .001, True)], task_fixed=True)
        self.assertEqual(r.meaningful_reachable, 1)

    def test_boundary_change_restarts_stability(self):
        c = Coverage(.05, boundary_stable_seconds=1.)
        self.check(c, 0)
        self.check(c, 1)
        self.task[0] = False
        r = self.check(c, 4)
        self.assertFalse(r.complete)
        self.assertIn('task_shrink_rejected', r.reasons)
        self.task[0] = True
        self.assertEqual(self.check(c, 5).state, S.EXPLORING)
        self.assertEqual(self.check(c, 6).state, S.STABILIZING)
        self.assertTrue(self.check(c, 11).complete)

    def test_reachable_gain_resets_stability(self):
        c = Coverage(.05)
        self.check(c, 0, task_fixed=True)
        self.check(c, 4, task_fixed=True, candidates=[Candidate(True, .2)])
        self.assertFalse(self.check(c, 5, task_fixed=True).complete)
        self.assertTrue(self.check(c, 10, task_fixed=True).complete)

    def test_timeout_is_partial_even_with_high_coverage(self):
        c = Coverage(.05, timeout_seconds=4.)
        self.check(c, 0, task_fixed=True)
        self.assertEqual(self.check(c, 4, task_fixed=True).state, S.PARTIAL_UNRESOLVED)
        self.assertFalse(self.check(c, 20, task_fixed=True).complete)

    def test_temporarily_unreachable_useful_candidate_is_partial_not_complete(self):
        c = Coverage(.05, unresolved_seconds=6.)
        views = [Candidate(False, .2)]
        r = self.check(c, 0, task_fixed=True, candidates=views)
        self.assertEqual(r.state, S.EXPLORING)
        self.assertIn('useful_viewpoint_unreachable', r.reasons)
        self.assertFalse(self.check(c, 5, task_fixed=True, candidates=views).complete)
        self.assertEqual(self.check(c, 6, task_fixed=True, candidates=views).state,
                         S.PARTIAL_UNRESOLVED)

    def test_explicit_fault_is_aborted(self):
        c = Coverage(.05)
        r = self.check(c, 0, fault='localization_jump')
        self.assertEqual(r.state, S.ABORTED)
        self.assertEqual(self.check(c, 100).state, S.ABORTED)

    def test_return_is_not_part_of_coverage(self):
        c = Coverage(.05, stable_seconds=0)
        r = self.check(c, 0, task_fixed=True)
        self.assertTrue(r.complete)
        # Subsequent return failure belongs to a separate mission state machine.
        self.assertTrue(self.check(c, 1, fault='return_failed').complete)
        c.reset()
        self.assertEqual(self.check(c, 0, fault='sensor_timeout').state, S.ABORTED)

    def test_unknown_layers_override_flat_confirmed(self):
        blind = np.zeros_like(self.task)
        blind[10:20, 10:20] = True
        r = self.check(Coverage(.05), 0, unknown_masks={'overhead': blind}, task_fixed=True)
        self.assertEqual(r.covered_cells, 9900)
        self.assertFalse(r.complete)

    def test_confirmed_solid_exclusion_not_unreachable_exclusion(self):
        self.solid[10:20, 10:20] = True
        self.clear[10:20, 10:20] = False
        r = self.check(Coverage(.05, stable_seconds=0), 0, task_fixed=True)
        self.assertEqual(r.denominator_cells, 9900)
        self.assertTrue(r.complete)

    def test_empty_task_is_never_complete(self):
        self.task[:] = False
        self.assertFalse(self.check(Coverage(.05, stable_seconds=0), 0, task_fixed=True).complete)

    def test_fixed_task_expansion_and_solid_change_reset_confirmation(self):
        self.task[-1] = False
        c = Coverage(.05)
        self.check(c, 0, task_fixed=True)
        self.task[-1] = True
        self.assertFalse(self.check(c, 5, task_fixed=True).complete)
        self.solid[10:15, 10:15] = True
        self.assertFalse(self.check(c, 9, task_fixed=True).complete)
        self.assertFalse(self.check(c, 13, task_fixed=True).complete)
        self.assertTrue(self.check(c, 14, task_fixed=True).complete)

    def test_clock_and_mask_validation(self):
        c = Coverage(.05)
        self.check(c, 2)
        with self.assertRaises(ValueError):
            self.check(c, 1)
        with self.assertRaises(TypeError):
            Coverage(.05).check(self.task.astype(int), self.clear, self.solid)


class EvidenceTests(unittest.TestCase):
    def test_same_location_three_frames_only_confirms_ordinary_cells(self):
        e = ObservationEvidence((2, 2))
        mask = np.ones((2, 2), dtype=bool)
        mv = np.array([[True, False], [False, False]])
        for t in range(3):
            result = e.update(mask, (0, 0), mv, now=t)
        self.assertFalse(result[0, 0])
        self.assertTrue(result[1, 1])
        result = e.update(mask, (.399, 0), now=3)
        self.assertFalse(result[0, 0])
        result = e.update(mask, (.4, 0), now=4)
        self.assertTrue(result.all())

    def test_unobserved_cells_are_not_confirmed_by_robot_motion(self):
        e = ObservationEvidence((2, 2))
        mask = np.array([[True, False], [False, False]])
        for t in range(5):
            e.update(mask, (t, 0), now=t)
        self.assertTrue(e.confirmed[0, 0])
        self.assertFalse(e.confirmed[1, 1])

    def test_repeated_timestamp_is_not_another_frame(self):
        e = ObservationEvidence((1, 1))
        mask = np.ones((1, 1), dtype=bool)
        e.update(mask, (0, 0), now=1)
        with self.assertRaises(ValueError):
            e.update(mask, (0, 0), now=1)
        self.assertEqual(e.count[0, 0], 1)


if __name__ == '__main__':
    unittest.main()
