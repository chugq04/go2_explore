"""Synthetic strict gate tests and optional saved-online-evidence audit.

    python -B -m unittest tests.test_portals
    python -B tests/test_portals.py --replay

The replay only reads the selected online logs, never MJCF, room geometry or
reference scan masks. Its reports are written exclusively in portal_results/.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exploration.envelope_map import EnvelopeVoxelMap
from exploration.portals import find_portals


RUNS = ('20261226_013126_268270', '20261226_202028_644951',
        '20261226_000943_631186', '20261226_200837_013748')


def fixture():
    m = EnvelopeVoxelMap((-2.4, -2.4, -.2), .05, (96, 96, 36), profile='general_slow')
    m.free.fill(1)
    m.support_hits.fill(3)
    return m


def fingerprint(m):
    h = hashlib.sha256()
    for v in (m.free, m.hits, m.support_hits, m.height_sum, m.free_scan_counts,
              m.raw_hit_history, m.origin, m.half_extents, m.envelope.primitives):
        h.update(v.tobytes())
    h.update(repr((m.current_pose, m.resolution, m.envelope.margins)).encode('utf-8'))
    return h.hexdigest()


class PortalTests(unittest.TestCase):
    def test_two_directions_both_axes_full_exterior_and_exact_callback(self):
        m = fixture()
        m.hits[38:58, 42:54, 18] = 3  # 1 m x .60 m roof, measured at z=.725 m
        calls = set()
        def valid(p, q):
            calls.add((p, q))
            return m.check_segment(p, q)
        before = fingerprint(m)
        paths, stats = find_portals(m, m.query_2d(), valid)
        self.assertEqual(fingerprint(m), before)
        self.assertEqual({(p['axis'], p['direction']) for p in paths},
                         {('x', 1), ('x', -1), ('y', 1), ('y', -1)})
        self.assertFalse(stats['truncated'])
        self.assertEqual(stats['validator_calls'], 3*len(paths))
        for p in paths:
            a, b = p['entry'], p['exit']
            self.assertIn((a, a), calls); self.assertIn((b, b), calls); self.assertIn((a, b), calls)
            self.assertEqual(a[2], b[2])
            self.assertGreaterEqual(p['overhead_cells']*m.resolution, .6)
            direction = np.array([math.cos(a[2]), math.sin(a[2])])
            np.testing.assert_allclose(np.subtract(b[:2], a[:2]), direction*p['length_m'], atol=1e-10)
            half = .5 if p['axis'] == 'x' else .3
            front = m.envelope.primitives[:, 1, 0].max()
            back = -m.envelope.primitives[:, 0, 0].min()
            self.assertAlmostEqual(float(np.dot(a[:2], direction))+front, -half-.1)
            self.assertAlmostEqual(float(np.dot(b[:2], direction))-back, half+.1)

    def test_offcentre_drawer_aperture_and_gap_smaller_than_cell_step(self):
        m = fixture()
        m.hits[29:67, 40:56, 18] = 3
        m.hits[29:51, 40:56, 5:14] = 3  # blocks even the roof centroid
        m.hits[63:67, 40:56, 5:14] = 3  # 12 free columns = 60 cm
        paths, stats = find_portals(m, m.query_2d(), m.check_segment)
        self.assertTrue(paths, stats)
        self.assertEqual({(p['axis'], p['direction']) for p in paths}, {('y', 1), ('y', -1)})
        for p in paths:
            self.assertTrue(.43 < p['entry'][0] < .47)
            self.assertEqual(p['entry'][0], p['exit'][0])
            self.assertAlmostEqual(p['gap_m'], .60)
        m.hits[62, 40:56, 5:14] = 3  # 55 cm is narrower than the expanded body
        self.assertEqual(find_portals(m, m.query_2d(), m.check_segment)[0], [])

    def test_longitudinal_only_route_and_blocking_midspan_hit(self):
        m = fixture()
        m.hits[23:73, 40:56, 18] = 3
        m.hits[23:73, 40:42, 5:14] = 3
        m.hits[23:73, 54:56, 5:14] = 3
        paths, stats = find_portals(m, m.query_2d(), m.check_segment)
        self.assertTrue(paths, stats)
        self.assertTrue(all(p['axis'] == 'x' and p['span_m'] == 2.5 for p in paths))
        m.hits[50, 48, 10] = 1  # above the cheap projected-strip layers
        paths, stats = find_portals(m, m.query_2d(), m.check_segment)
        self.assertFalse(paths)
        self.assertGreater(stats['rejected']['segment:occupied'], 0)

    def test_unknown_and_unsupported_not_exempted(self):
        for reason in ('unknown', 'unsupported'):
            m = fixture(); m.hits[43:53, 40:56, 18] = 3
            if reason == 'unknown':
                m.free[:, 48, 9] = 0
            else:
                m.support_hits[:, 44:52] = 0
            before = fingerprint(m)
            paths, stats = find_portals(m, m.query_2d(), m.check_segment)
            self.assertFalse(paths)
            if reason == 'unknown':
                self.assertGreater(stats['rejected']['segment:unknown'], 0)
            self.assertEqual(fingerprint(m), before)

    def test_measured_return_and_min_span_are_both_mandatory(self):
        m = fixture(); grid = m.query_2d()
        grid['overhead'][35:55, 35:55] = True
        self.assertFalse(find_portals(m, grid, m.check_segment)[0], 'fake mask lacks active 3D returns')
        m.hits[43:54, 43:54, 18] = 1
        self.assertFalse(find_portals(m, m.query_2d(), m.check_segment)[0], '11 cells < .60 m')
        m.hits[43:54, 55, 18] = 1
        paths, _ = find_portals(m, m.query_2d(), m.check_segment, max_portals=1)
        self.assertTrue(paths)
        self.assertEqual(paths[0]['overhead_cells'], 12)

    def test_open_stations_cannot_be_on_neighbouring_roof_or_map_edge(self):
        m = fixture(); m.hits[45:51, 0:24, 18] = 3
        paths, stats = find_portals(m, m.query_2d(), m.check_segment)
        self.assertFalse(paths); self.assertGreater(stats['rejected']['off_map'], 0)
        m = fixture(); m.hits[45:51, 25:38, 18] = 3; m.hits[45:51, 45:58, 18] = 3
        paths, _ = find_portals(m, m.query_2d(), m.check_segment)
        self.assertTrue(paths)
        self.assertTrue(all(p['span_m'] >= 33*m.resolution and p['overhead_cells'] == 26 for p in paths))

    def test_all_three_validation_stages_and_budgets(self):
        m = fixture(); m.hits[45:51, 40:56, 18] = 3; grid = m.query_2d()
        def no_segment(p, q):return p == q
        paths, stats = find_portals(m, grid, no_segment)
        self.assertFalse(paths)
        self.assertEqual(stats['rejected']['segment:validator_rejected'], stats['candidates'])
        for args in ({'max_checks':0}, {'max_wall_s':0.}, {'max_portals':0}):
            paths, stats = find_portals(m, grid, m.check_segment, **args)
            self.assertFalse(paths); self.assertTrue(stats['truncated']); self.assertEqual(stats['checked'], 0)
        paths, stats = find_portals(m, grid, m.check_segment, max_portals=1)
        self.assertEqual(len(paths), 1); self.assertTrue(stats['truncated'])
        with self.assertRaises(ValueError):find_portals(m, grid, no_segment, min_span_m=.5)


def replay(names):
    from tests.audit_view_run import restore
    out = ROOT/'tests/portal_results'; out.mkdir(exist_ok=True)
    records = []
    for name in names:
        run = ROOT/'mapping_output'/name
        if not run.is_dir():run = ROOT/'tests/view_coverage_results'/name
        e, a = restore(run)
        assert e.map.profile == 'general_slow'
        assert e.cfg['planning_interpolation_m'] == 0.
        before = fingerprint(e.map)
        actual_clear = e.valid(e.pose, e.pose)
        paths, fast = find_portals(e.map, e.grid, e.valid)
        full, audit = find_portals(e.map, e.grid, e.valid, audit=True)
        assert full == paths and not audit['truncated'] and not fast['truncated']
        assert audit['validator_calls'] == 3*audit['checked']
        assert audit['validated_despite_shortcut'] == 0
        for p in paths:
            x, y = p['entry'], p['exit']
            assert e.valid(x, x) and e.valid(y, y) and e.valid(x, y)
        assert fingerprint(e.map) == before
        causes = Counter(); between = Counter(); blockers = Counter()
        for d in audit['directions'].values():
            causes.update({k.split(':')[1]:v for k,v in d['validator_failures'].items() if k.startswith('segment:')})
            between.update(d['segment_after_open_ends']); blockers.update(d['segment_first_hit'])
        rec = dict(run=name, source='saved online evidence via tests.audit_view_run.restore; no geometry truth',
                   free_interpolation_m=e.cfg['planning_interpolation_m'], support_radius_m=e.map.support_radius,
                   profile=e.map.profile, expanded_profile_sha256=a['body_envelope']['expanded_sha256'],
                   map_sha256=hashlib.sha256((run/'view_evidence.npz').read_bytes()).hexdigest(),
                   actual_final_pose_clear=bool(actual_clear), candidate_start_is_entry_not_final_pose=True,
                   evidence_and_margins_unchanged=True, physical_traversal_claimed=False,
                   segment_first_failure=dict(causes), segment_after_both_ends_pass=dict(between),
                   segment_first_hit=dict(blockers), portals=paths, fast=fast, audit=audit)
        records.append(rec)
        print(name, 'candidates', audit['candidates'], 'accepted', len(paths), 'segment', dict(causes),
              'both endpoints clear', dict(between), 'fast/audit sec', fast['elapsed_s'], audit['elapsed_s'], flush=True)
    (out/'report.json').write_text(json.dumps(records, indent=2)+'\n')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--replay']:replay(sys.argv[2:] or RUNS)
    else:unittest.main()
