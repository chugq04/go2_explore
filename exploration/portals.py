"""Find straight, fully checked passages under measured overhead returns.

World x/y correspond to indices 0/1. No scene coordinates, obstacle clearing,
unknown interpolation, synthetic support, or navigation from the current pose.
A portal is an independent directed edge, NOT a route to its entry. The caller
must connect to it and check live evidence before executing the edge.
"""
import math
import time
from collections import Counter

import numpy as np


def _critical_section(m):
    """One guaranteed continuous lateral strip of the axial swept volume.

    Over a full crossing *every* longitudinal section of the robot moves past
    each roof station. Project the expanded boxes onto Y separately in each Z
    voxel layer, without ever bridging a gap in their union. A hit in any layer
    containing the selected strip is a necessary collision for that straight
    sweep. This is a rejection accelerator, never an acceptance test.
    """
    r = m.resolution
    base = m.ground_z
    floor = base + m.robot_height[0]
    if hasattr(m, 'envelope'):
        boxes = m.envelope.primitives
    else:
        a, b = m.half_extents
        boxes = np.array([[[-a, -b, m.robot_height[0]], [a, b, m.robot_height[1]]]])
    strips = []
    for k in range(m.shape[2]):
        z = m.origin[2] + k*r
        if z+r <= floor+1e-9:
            continue
        active = boxes[(boxes[:, 0, 2]+base < z+r) & (boxes[:, 1, 2]+base > z)]
        merged = []
        for lo, hi in sorted(map(tuple, active[:, :, 1])):
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(hi, merged[-1][1])
            else:
                merged.append([lo, hi])
        strips.extend((lo, hi, k) for lo, hi in merged if lo < 0 < hi)
    if not strips:
        raise ValueError('No body cross section on this map')
    left, right, _ = max(strips, key=lambda t: t[1]-t[0])
    layers = [k for lo, hi, k in strips if lo <= left and hi >= right]
    extent = boxes[:, 0, :2].min(0), boxes[:, 1, :2].max(0)
    return extent, (float(left), float(right)), layers


def _groups(indices, max_gap):
    """Half-open runs. A gap can join evidence but is never counted as a hit."""
    if indices.size:
        cuts = np.flatnonzero(np.diff(indices) > max_gap+1)+1
        for part in np.split(indices, cuts):
            yield int(part[0]), int(part[-1])+1


def _check(valid, a, b):
    result = valid(a, b)
    if result:
        return None, None
    detail = getattr(getattr(valid, '__self__', None), 'last_rejection', None) or {}
    reason = getattr(result, 'reason', None) or detail.get('reason', 'validator_rejected')
    details = getattr(result, 'details', None) or detail.get('details', {})
    voxel = details.get('voxel')
    return reason, None if voxel is None else tuple(map(int, voxel))


def find_portals(grid_map, grid2d, valid, *, min_span_m=.60, clearance_m=.10,
                 max_gap_m=.10, max_portals=None, max_checks=None,
                 max_wall_s=None, audit=False):
    """Return ``(portals, stats)``; supply the original bound ``Explorer.valid``.

    Scan *every* transverse cell in both axes, including outer lanes. Require
    at least min_span_m worth of distinct measured, supported roof stations
    on the centreline, not merely a wide overhead bounding box. For each sign
    try the midpoint of the part of that lane that fits the projected body.
    Entry/exit lie beyond the measured roof across the whole body width by the
    actual front/rear extents plus clearance_m; they need observed support and
    full 3-D validity, not permission to turn on the spot. No centroid targets.

    audit=True also sends geometrically blocked lanes through all three valid
    calls for diagnosis. max_checks limits attempted triples; max_wall_s is a
    soft wall limit between lanes. A cap or an empty list is never a global
    impossibility proof. Inputs, including current_pose, are never patched.
    """
    started = time.perf_counter()
    m = grid_map
    if not all(math.isfinite(v) for v in (min_span_m, clearance_m, max_gap_m)) or (
            min_span_m < .6 or clearance_m < 0 or max_gap_m < 0):
        raise ValueError('Require min_span_m >= .60 and nonnegative clearances')
    if max_wall_s is not None and (not math.isfinite(max_wall_s) or max_wall_s < 0):
        raise ValueError('Invalid wall budget')
    for cap in (max_portals, max_checks):
        if cap is not None and (not isinstance(cap, int) or cap < 0):
            raise ValueError('Invalid portal or validation budget')
    r = float(m.resolution)
    roof = np.asarray(grid2d['overhead'], bool)
    support = np.asarray(grid2d['supported'], bool)
    if roof.shape != m.shape[:2] or support.shape != roof.shape:
        raise ValueError('Expected overhead and supported masks on the map lattice')
    # Confirm that the overhead mask actually has high returns in the 3-D map.
    # Do not require or consult raw_hit_history (not part of worker snapshots).
    upper = m.origin[2] + r*(np.arange(m.shape[2])+1)
    ks = np.flatnonzero(upper > m.ground_z+m.robot_height[1]+1e-9)
    if not len(ks):
        raise ValueError('Map does not contain the overhead height band')
    high = m.hits[:, :, ks[0]:].any(axis=2)
    roof = roof & high
    observed = roof & support
    (lo, hi), section, layers = _critical_section(m)
    lower, upper = section
    critical = m.hits[:, :, layers].any(axis=2)
    front, rear = float(hi[0]), float(-lo[0])
    # No full-body waiting station can fit between nearer roof strips.
    join_gap = max(0, int(math.floor((front+rear+clearance_m)/r+1e-9)))
    min_hits = int(math.ceil(min_span_m/r-1e-9))
    gap = int(math.floor(max_gap_m/r+1e-9))
    stats = dict(profile=getattr(m, 'profile', 'rectangular'), resolution_m=r,
                 min_span_m=min_span_m, clearance_m=clearance_m,
                 measured_supported_overhead_cells=int(observed.sum()),
                 critical_layers=layers, critical_width_m=upper-lower,
                 directions={}, validator_calls=0, checked=0, truncated=False,
                 rejected={}, audit=bool(audit), validated_despite_shortcut=0,
                 candidates=0, min_measured_cells=min_hits, max_gap_m=max_gap_m)
    rejected = Counter()
    proposals = []
    for axis in (0, 1):
        across = 1-axis
        lines = observed if axis == 0 else observed.T
        top = roof if axis == 0 else roof.T
        hits = critical if axis == 0 else critical.T
        lanes = np.flatnonzero(lines.sum(0) >= min_hits)
        for sign in (1, -1):
            key = ('+' if sign > 0 else '-') + 'xy'[axis]
            side = sign if axis == 0 else -sign
            yaw = ((0., math.pi) if axis == 0 else (math.pi/2, -math.pi/2))[sign < 0]
            sl, sr = sorted((side*lower, side*upper))
            body_lo, body_hi = sorted((side*lo[1], side*hi[1]))
            detail = stats['directions'][key] = dict(lanes=0, blocked_strip=0,
                off_map=0, unsupported_end=0, checks=0, accepted=0,
                occupied_on_center=0, narrow_gap=0, side_blocked=0,
                widest_narrow_gap_m=0., validator_failures={}, examples=[],
                valid_both_ends=0, segment_after_open_ends={}, segment_first_hit={})
            seen = set()
            for j in lanes:
                for a, b in _groups(np.flatnonzero(lines[:, j]), gap):
                    if np.count_nonzero(lines[a:b, j]) < min_hits:
                        continue
                    # Work in distances from map origin; clipped aperture phases
                    # also sample off-centre openings missed by a centred lattice.
                    barrier = hits[a:b].any(axis=0)
                    below = np.flatnonzero(barrier[:j+1])
                    above = np.flatnonzero(barrier[j:])
                    low = int(below[-1]+1) if len(below) else 0
                    high = int(j+above[0]) if len(above) else len(barrier)
                    width = max(0, high-low)*r
                    start = max(j*r, low*r-sl)
                    end = min((j+1)*r, high*r-sr)
                    blocked = start >= end-1e-9
                    lateral = (j+.5)*r if blocked else .5*(start+end)
                    il = int(math.floor((lateral+body_lo-1e-9)/r))
                    ih = int(math.floor((lateral+body_hi+1e-9)/r))+1
                    # Include adjacent shoulder returns and any intervening
                    # strips that leave no room for a complete body outside.
                    band = top[:, max(il, 0):min(ih, top.shape[1])].any(axis=1)
                    left, right = next((i, k) for i, k in _groups(np.flatnonzero(band), max(join_gap, gap))
                                       if i <= a and k >= b)
                    token = (left, right, int(j), float(lateral))
                    if token in seen:
                        continue
                    seen.add(token)
                    detail['lanes'] += 1
                    stats['candidates'] += 1
                    if blocked:
                        detail['blocked_strip'] += 1
                        if barrier[j]:
                            detail['occupied_on_center'] += 1
                        elif len(below) and len(above) and width <= sr-sl+1e-9:
                            detail['narrow_gap'] += 1
                            detail['widest_narrow_gap_m'] = max(detail['widest_narrow_gap_m'], width)
                        else:
                            # A gap can be wide but its centre is beside the
                            # roof, not under it. Do not slide the beam there.
                            detail['side_blocked'] += 1
                    first = left*r if sign > 0 else right*r
                    last = right*r if sign > 0 else left*r
                    u = first-sign*(front+clearance_m)
                    v = last+sign*(rear+clearance_m)
                    ext = (min(u-sign*rear, v+sign*front), max(u-sign*rear, v+sign*front))
                    if il < 0 or ih > top.shape[1] or ext[0] <= 0 or ext[1] >= len(top)*r:
                        detail['off_map'] += 1
                        rejected['off_map'] += 1
                        continue
                    def point(t):
                        xy = [0., 0.]
                        xy[axis] = float(m.origin[axis]+t)
                        xy[across] = float(m.origin[across]+lateral)
                        return xy[0], xy[1], yaw
                    entry, exit_ = point(u), point(v)
                    ends = m.world_to_grid(np.asarray([entry[:2], exit_[:2]]))
                    supported = bool(support[tuple(ends.T)].all())
                    if not supported:
                        detail['unsupported_end'] += 1
                    only = 'unsupported_end' if not supported else ('occupied_strip' if blocked else None)
                    if only and not audit:
                        rejected[only] += 1
                        continue
                    item = dict(entry=entry, exit=exit_, axis='xy'[axis], direction=sign,
                                length_m=abs(v-u), span_m=(right-left)*r,
                                overhead_cells=int(lines[left:right, j].sum()),
                                crossing_cells=(a, b), lane=int(j), gap_m=width)
                    proposals.append((only, key, item))
    # For a bounded background request, try less constrained lines first.
    proposals.sort(key=lambda p: (p[0] is not None, -p[2]['gap_m'], -p[2]['overhead_cells']))
    accepted = []
    for excluded, key, item in proposals:
        if ((max_checks is not None and stats['checked'] >= max_checks) or
                (max_portals is not None and len(accepted) >= max_portals) or
                (max_wall_s is not None and time.perf_counter()-started >= max_wall_s)):
            stats['truncated'] = True
            break
        detail = stats['directions'][key]
        detail['checks'] += 1
        stats['checked'] += 1
        a, b = item['entry'], item['exit']
        failure = None
        for stage, p, q in (('entry', a, a), ('exit', b, b), ('segment', a, b)):
            cause, voxel = _check(valid, p, q)
            if stage == 'segment':
                if failure is None:
                    detail['valid_both_ends'] += 1
                    passes = detail['segment_after_open_ends']
                    passes[cause or 'clear'] = passes.get(cause or 'clear', 0)+1
                if cause == 'occupied' and voxel is not None:
                    votes = int(m.hits[voxel])
                    kind = 'multi_hit' if votes > 1 else 'single_hit'
                    blockers = detail['segment_first_hit']
                    blockers[kind] = blockers.get(kind, 0)+1
            stats['validator_calls'] += 1
            if cause is not None:
                reason = stage+':'+cause
                counts = detail['validator_failures']
                counts[reason] = counts.get(reason, 0)+1
                if failure is None:
                    failure = reason
                if not audit:
                    break
        if excluded and not failure:
            stats['validated_despite_shortcut'] += 1
        if excluded or failure:
            rejected[excluded or failure] += 1
            if len(detail['examples']) < 2:
                detail['examples'].append(dict(entry=a, exit=b, reason=excluded or failure,
                                               validator=failure, gap_m=item['gap_m']))
            continue
        detail['accepted'] += 1
        accepted.append(item)
    stats['rejected'] = dict(rejected)
    stats['accepted'] = len(accepted)
    stats['elapsed_s'] = time.perf_counter()-started
    return accepted, stats
