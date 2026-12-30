"""Online coverage completion, independent of ROS, MuJoCo and ground-truth geometry.

Masks describe the SAME 2-D task lattice (resolution in metres). A mask may also
represent a named height layer; the caller must supply genuine observations of
that layer, not the XY projection of an unrelated ray. The state machine never
changes map evidence or decides that an unreachable unknown is solid.

Typical use::

    coverage = Coverage(resolution=.05)
    result = coverage.check(task, confirmed, solid, boundary_trusted=True,
                            now=simulation_seconds, candidates=[Candidate(True, .2)])

Completion and return-to-start are independent: COVERAGE_COMPLETE says nothing
about successful return. Terminal states are latched until reset(). All clocks
are monotonic SIMULATION seconds, not wall-clock time.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage


class CoverageState(str, Enum):
    EXPLORING = 'EXPLORING'
    STABILIZING = 'STABILIZING'
    COVERAGE_COMPLETE = 'COVERAGE_COMPLETE'
    PARTIAL_UNRESOLVED = 'PARTIAL_UNRESOLVED'
    ABORTED = 'ABORTED'


@dataclass(frozen=True)
class Candidate:
    """A safety-checked viewpoint. Gain is new reliable observation area, m².

    meaningful=True overrides the ordinary gain threshold for small but critical
    blind regions; meaningful=False explicitly rejects a redundant viewpoint.
    """
    reachable: bool
    gain_m2: float
    meaningful: Optional[bool] = None


@dataclass(frozen=True)
class UnresolvedRegion:
    """Map-side explanation, never permission to remove cells from the task.

    mask, if supplied, is OR'ed into unknown evidence; important=True blocks
    completion even when its numeric size is small. temporary is reporting only:
    a temporary planning failure cannot establish geometric impossibility.
    """
    reason: str
    mask: Optional[np.ndarray] = None
    important: bool = True
    temporary: bool = True


@dataclass(frozen=True)
class CoverageResult:
    state: CoverageState
    fraction: float
    denominator_cells: int
    covered_cells: int
    unknown_area: float
    largest_unknown_area: float
    max_unknown_diameter: float
    meaningful_reachable: int
    reasons: Tuple[str, ...]
    stable_for: float

    @property
    def complete(self):
        # type: () -> bool
        return self.state == CoverageState.COVERAGE_COMPLETE


_TERMINAL = (CoverageState.COVERAGE_COMPLETE, CoverageState.PARTIAL_UNRESOLVED,
             CoverageState.ABORTED)


def _mask(value, shape=None):
    # type: (np.ndarray, Optional[Tuple[int, int]]) -> np.ndarray
    array = np.asarray(value)
    if array.ndim != 2 or (shape is not None and array.shape != shape):
        raise ValueError('Masks must share one 2-D shape')
    if array.dtype != np.bool_:
        raise TypeError('Masks must be boolean; convert occupancy labels explicitly')
    return array


def _regions(mask, resolution):
    # type: (np.ndarray, float) -> Tuple[float, float]
    """Largest 8-connected area and conservative largest inscribed disk diameter.

    EDT on four-times subdivided cell squares yields an upper bound, including
    possible disk centres between samples. Bounding boxes bound temporary memory;
    an isolated cell is not silently reduced to a point. Unknown outside the
    task is excluded, not asserted to be observed.
    """
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    if not count:
        return 0., 0.
    sizes = np.bincount(labels.ravel())[1:]
    diameter = 0.
    for index, sl in enumerate(ndimage.find_objects(labels), start=1):
        component = labels[sl] == index
        fine = np.pad(np.repeat(np.repeat(component, 4, axis=0), 4, axis=1), 1)
        spacing = resolution / 4.
        radius = (ndimage.distance_transform_edt(fine).max() * spacing
                  - .5 * spacing + spacing / np.sqrt(2.))
        diameter = max(diameter, 2. * radius)
    return float(sizes.max()) * resolution**2, float(diameter)


class Coverage:
    """Conjunctive completion checks with a non-shrinking task denominator.

    The first submitted task is retained; subsequent masks can only EXPAND it.
    Reclassifying a region as unreachable never removes it. Only caller-confirmed
    solid excludes physical material, never the entire footprint of an overhang.
    A changing/untrusted boundary resets confirmation. A fixed task still needs
    boundary_trusted=True, but need not wait a separate boundary-stability timer.
    """
    def __init__(self, resolution, min_fraction=.97, max_unknown_area=.15,
                 max_unknown_diameter=.30, min_gain_m2=.10, stable_seconds=5.,
                 boundary_stable_seconds=5., timeout_seconds=None,
                 unresolved_seconds=15.):
        # type: (float, float, float, float, float, float, float, Optional[float], float) -> None
        values = [resolution, min_fraction, max_unknown_area, max_unknown_diameter,
                  min_gain_m2, stable_seconds, boundary_stable_seconds, unresolved_seconds]
        if not np.isfinite(values).all() or resolution <= 0 or not 0 < min_fraction <= 1:
            raise ValueError('Invalid coverage parameters')
        if any(v < 0 for v in values[2:]):
            raise ValueError('Thresholds and durations cannot be negative')
        if timeout_seconds is not None and (not np.isfinite(timeout_seconds) or timeout_seconds <= 0):
            raise ValueError('timeout_seconds must be positive or None')
        self.resolution = float(resolution)
        self.min_fraction = float(min_fraction)
        self.max_unknown_area = float(max_unknown_area)
        self.max_unknown_diameter = float(max_unknown_diameter)
        self.min_gain_m2 = float(min_gain_m2)
        self.stable_seconds = float(stable_seconds)
        self.boundary_stable_seconds = float(boundary_stable_seconds)
        self.timeout_seconds = timeout_seconds
        self.unresolved_seconds = float(unresolved_seconds)
        self.reset()

    def reset(self):
        # type: () -> None
        self._task = None
        self._boundary = None
        self._domain = None
        self._boundary_since = None
        self._stable_since = None
        self._blocked_since = None
        self._started = self._last_now = None
        self._result = None

    def check(self, task_mask, confirmed, solid, boundary_trusted=False, now=0.,
              candidates=(), unknown_masks=None, unresolved=(), task_fixed=False,
              timed_out=False, fault=None, navigation_hold=None):
        # type: (np.ndarray, np.ndarray, np.ndarray, bool, float, Iterable[Candidate], Optional[object], Iterable[UnresolvedRegion], bool, bool, Optional[str]) -> CoverageResult
        """Evaluate one map snapshot; call periodically even when the map is unchanged.

        unknown_masks may be a boolean mask, an iterable of masks, or a mapping
        of layer names to masks. Unknown overrides confirmed evidence, but not
        explicitly confirmed solid material. important unresolved regions prevent
        success and eventually produce PARTIAL_UNRESOLVED if no useful safe goal
        exists. Deadline expiry is always partial, never a shortcut to success.
        """
        if not np.isfinite(now):
            raise ValueError('now must be finite simulation seconds')
        now = float(now)
        if self._last_now is not None and now < self._last_now:
            raise ValueError('Simulation clock moved backwards; reset coverage')
        self._last_now = now
        if self._result is not None and self._result.state in _TERMINAL:
            # A later execution failure is a separate mission/return outcome.
            return self._result
        task = _mask(task_mask)
        confirmed = _mask(confirmed, task.shape)
        solid = _mask(solid, task.shape)
        if self._task is not None and task.shape != self._task.shape:
            raise ValueError('Map lattice changed; explicitly remap evidence and reset')
        if self._started is None:
            self._started = now
        self._task = task.copy() if self._task is None else self._task | task
        boundary_changed = self._boundary is None or not np.array_equal(task, self._boundary)
        if boundary_changed:
            self._boundary = task.copy()
        if not boundary_trusted or boundary_changed:
            self._boundary_since = now if boundary_trusted else None
        if boundary_trusted and self._boundary_since is None:
            self._boundary_since = now
        domain = self._task & ~solid
        domain_changed = self._domain is None or not np.array_equal(domain, self._domain)
        if boundary_changed or domain_changed:
            self._stable_since = None
        self._domain = domain.copy()
        unknown = domain & ~confirmed
        if unknown_masks is not None:
            masks = ([unknown_masks] if isinstance(unknown_masks, np.ndarray) else
                     unknown_masks.values() if isinstance(unknown_masks, Mapping) else unknown_masks)
            for mask in masks:
                unknown |= domain & _mask(mask, task.shape)
        unresolved = tuple(unresolved)
        for region in unresolved:
            if region.mask is not None:
                unknown |= domain & _mask(region.mask, task.shape)
        denominator = int(domain.sum())
        covered = denominator - int(unknown.sum())
        fraction = float(covered) / denominator if denominator else 0.
        area, diameter = _regions(unknown, self.resolution)
        meaningful = 0
        unreachable_useful = 0
        for view in candidates:
            if not np.isfinite(view.gain_m2) or view.gain_m2 < 0:
                raise ValueError('Candidate gain must be finite and non-negative')
            useful = view.meaningful if view.meaningful is not None else view.gain_m2 >= self.min_gain_m2
            meaningful += bool(view.reachable and useful)
            unreachable_useful += bool(not view.reachable and useful)
        reasons = []
        if not boundary_trusted:
            reasons.append('boundary_untrusted')
        elif not task_fixed and now - self._boundary_since < self.boundary_stable_seconds:
            reasons.append('boundary_unstable')
        if not np.array_equal(task, self._task):
            reasons.append('task_shrink_rejected')
        if not denominator:
            reasons.append('empty_task')
        if fraction < self.min_fraction:
            reasons.append('coverage_below_threshold')
        if area > self.max_unknown_area:
            reasons.append('unknown_component_too_large')
        if diameter >= self.max_unknown_diameter and unknown.any():
            reasons.append('unknown_can_hide_object')
        if navigation_hold:
            reasons.append('navigation_hold:'+str(navigation_hold))
        if meaningful:
            reasons.append('meaningful_reachable_viewpoint')
        if unreachable_useful:
            reasons.append('useful_viewpoint_unreachable')
        important = [r for r in unresolved if r.important]
        if important:
            reasons.append('important_unresolved_region')
        no_view_blocked = not navigation_hold and not meaningful and bool(unknown.any() or important or unreachable_useful)
        if no_view_blocked:
            if self._blocked_since is None:
                self._blocked_since = now
        else:
            self._blocked_since = None
        expired = timed_out or (self.timeout_seconds is not None and
                                now - self._started >= self.timeout_seconds)
        if fault:
            state = CoverageState.ABORTED
            reasons.append('fault:' + str(fault))
        elif expired:
            state = CoverageState.PARTIAL_UNRESOLVED
            reasons.append('exploration_timeout')
        elif (reasons and no_view_blocked and self._blocked_since is not None and
              now-self._blocked_since >= self.unresolved_seconds):
            state = CoverageState.PARTIAL_UNRESOLVED
            reasons.append('unresolved_without_safe_viewpoint')
        elif reasons:
            state = CoverageState.EXPLORING
        else:
            if self._stable_since is None:
                self._stable_since = now
            state = (CoverageState.COVERAGE_COMPLETE if now-self._stable_since >= self.stable_seconds
                     else CoverageState.STABILIZING)
        if reasons:
            self._stable_since = None
        stable_for = 0. if self._stable_since is None else now-self._stable_since
        self._result = CoverageResult(state, fraction, denominator, covered,
                                      float(unknown.sum())*self.resolution**2,
                                      area, diameter, meaningful, tuple(reasons), stable_for)
        return self._result


class ObservationEvidence:
    """Accumulate actual per-layer observations, never inferred XY free-ray coverage.

    Three distinct frames confirm ordinary cells. Cells in multiview_mask also
    need observations separated by baseline metres; yaw changes at one location
    alone do not satisfy this spatial-baseline requirement. Positions use one
    consistent metric frame. Frame times, if provided, must strictly increase.
    """
    def __init__(self, shape, required_frames=3, baseline=.4):
        # type: (Sequence[int], int, float) -> None
        if len(shape) != 2 or min(shape) <= 0 or required_frames < 1:
            raise ValueError('Expected positive 2-D shape and frame count')
        if not np.isfinite(baseline) or baseline <= 0:
            raise ValueError('baseline must be positive')
        self.required_frames, self.baseline = int(required_frames), float(baseline)
        self.count = np.zeros(shape, dtype=np.uint32)
        self.anchor = np.full(tuple(shape)+(2,), np.nan)
        self.multiview = np.zeros(shape, dtype=bool)
        self.requires_multiview = np.zeros(shape, dtype=bool)
        self._now = None

    @property
    def confirmed(self):
        # type: () -> np.ndarray
        return ((self.count >= self.required_frames) &
                (~self.requires_multiview | self.multiview))

    def update(self, observed_mask, position, multiview_mask=None, now=None):
        # type: (np.ndarray, Sequence[float], Optional[np.ndarray], Optional[float]) -> np.ndarray
        observed = _mask(observed_mask, self.count.shape)
        xy = np.asarray(position, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError('position must be finite metric XY')
        if now is not None:
            if not np.isfinite(now) or (self._now is not None and now <= self._now):
                raise ValueError('Distinct frames need strictly increasing timestamps')
            self._now = float(now)
        if multiview_mask is not None:
            self.requires_multiview |= _mask(multiview_mask, self.count.shape)
        first = observed & (self.count == 0)
        self.anchor[first] = xy
        distance = np.linalg.norm(self.anchor - xy, axis=-1)
        self.multiview |= observed & (distance >= self.baseline-1e-10)
        self.count[observed] = np.minimum(self.count[observed], self.required_frames) + 1
        return self.confirmed
