"""Conditional *observable-view* saturation certificate, NOT whole-volume coverage.

A literal occupied/free 3-D task ledger may correctly retain opaque cabinet
interiors as UNKNOWN. That is not a reason to erase them, nor to claim sensors
have seen through material. This separate state machine certifies only that an
EXPLICIT finite, safely reachable pose grid and declared sensor/range model have
no remaining useful observation actions, while the external-surface observation
has stabilized. The full UNKNOWN volume is still reported unchanged.

The checker does not create the audit or assume failure means occupied. Its caller
must enumerate/classify the task pose lattice, finish reachability search, score
ALL reachable safe views against current evidence, and identify unknown room
interfaces/portals/important external blind regions. A sampled frontier list or
budget-exhausted A* is insufficient. evidence_id should identify the qualified
geometry/observation masks, not merely an ever-increasing scan counter.

OBSERVABLE_VIEW_COMPLETE is conditional on this declared discrete model. It does
NOT assert WHOLE_VOLUME_COMPLETE, continuous-space observability, no hidden room,
real-robot safety, successful return, or a 97% physical truth result. Independent
simulation evaluation of external surfaces and important blind zones is still
required before presenting it as the user's full-coverage goal.
"""
from dataclasses import dataclass,asdict
from enum import Enum
import math
from typing import Optional,Tuple


class ObservableState(str,Enum):
    EXPLORING='EXPLORING'
    STABILIZING='STABILIZING'
    OBSERVABLE_VIEW_COMPLETE='OBSERVABLE_VIEW_COMPLETE'
    PARTIAL_UNRESOLVED='PARTIAL_UNRESOLVED'
    ABORTED='ABORTED'


@dataclass(frozen=True)
class ObservableContract:
    sensor_model: str
    range_m: float
    pose_spacing_m: float
    yaw_bins: int
    height_band_m: Tuple[float,float]
    body_model_id: str
    collision_resolution_m: float=.05
    observation_resolution_m: float=.10
    gain_threshold_m3: float=.001
    pose_grid_alignment: str='fixed task-origin XY grid, all declared yaw bins'
    gain_definition: str='new genuinely visible observation units, first unknown/occupied ray termination'

    def __post_init__(self):
        if not self.sensor_model or not self.body_model_id or not self.pose_grid_alignment or not self.gain_definition:
            raise ValueError('Sensor, robot and discrete-grid/gain contract must be declared')
        if (len(self.height_band_m)!=2 or not all(math.isfinite(x) for x in self.height_band_m)
                or self.height_band_m[0]>=self.height_band_m[1]):
            raise ValueError('Declare a finite ordered height interval')
        numbers=(self.range_m,self.pose_spacing_m,self.collision_resolution_m,
                 self.observation_resolution_m,self.gain_threshold_m3)
        if not all(math.isfinite(x) and x>0 for x in numbers):
            raise ValueError('Positive finite physical contract scales required')
        if not isinstance(self.yaw_bins,int) or self.yaw_bins<1:
            raise ValueError('Declare the number of tested yaw bins')


@dataclass(frozen=True)
class ViewAudit:
    """Accounting from a complete pose-grid audit, not generic no-frontier status.

    Unknown/unsupported states cannot be discarded. A pose with a confirmed
    collision may be counted in known_occupied even when other parts are unknown;
    the actual positive collision is its exclusion certificate. Conversely an
    UNKNOWN check failure cannot be labelled occupied or unreachable.

    reachable_safe_poses is the connected safe component under fully checked
    motion edges. Other known-safe disconnected poses remain reported; caller
    must not treat a limited search as a completed component proof.
    """
    evidence_id: str
    total_poses: int
    known_safe_poses: int
    known_occupied_poses: int
    outside_task_poses: int
    unknown_poses: int
    unsupported_poses: int
    reachable_safe_poses: int
    scored_reachable_poses: int
    enumeration_complete: bool
    reachability_complete: bool
    scoring_complete: bool
    best_gain_m3: float
    important_gain_count: int=0
    search_budget_exhausted: bool=False
    unsafe_current_pose: bool=False
    failed_pose_checks: int=0
    geometry_source: str='online measured map and declared robot envelope'

    def __post_init__(self):
        fields=('total_poses','known_safe_poses','known_occupied_poses','outside_task_poses',
                'unknown_poses','unsupported_poses','reachable_safe_poses',
                'scored_reachable_poses','important_gain_count','failed_pose_checks')
        if any(not isinstance(getattr(self,k),int) or getattr(self,k)<0 for k in fields):
            raise ValueError('Audit pose/count fields must be nonnegative integers')
        if not self.evidence_id or not self.geometry_source:
            raise ValueError('Evidence identity and provenance required')
        if not math.isfinite(self.best_gain_m3) or self.best_gain_m3<0:
            raise ValueError('Gain must be a finite nonnegative physical volume')


@dataclass(frozen=True)
class ObservableResult:
    state: ObservableState
    reasons: tuple
    stable_for_s: float
    remaining_unknown_volume_m3: float
    observed_surface_units: int
    audit: dict
    contract: dict

    @property
    def complete(self):return self.state==ObservableState.OBSERVABLE_VIEW_COMPLETE

    def report(self):
        result=asdict(self)
        result.update(metric='observable_view_saturation_v1',
            completion_claim='declared discrete reachable-view/sensor-model saturation ONLY',
            whole_volume_complete=False,return_success_not_claimed=True,
            unknown_volume_erased=False,material_inference_not_performed=True,
            requires_independent_truth_surface_blindzone_acceptance=True)
        return result


_TERMINAL=(ObservableState.OBSERVABLE_VIEW_COMPLETE,ObservableState.PARTIAL_UNRESOLVED,
           ObservableState.ABORTED)


class ObservableCoverage:
    def __init__(self,contract,stable_seconds=5.,timeout_seconds=None):
        if not isinstance(contract,ObservableContract):raise TypeError('Explicit ObservableContract required')
        if not math.isfinite(stable_seconds) or stable_seconds<0:raise ValueError('Invalid stability interval')
        if timeout_seconds is not None and (not math.isfinite(timeout_seconds) or timeout_seconds<=0):
            raise ValueError('Invalid time budget')
        self.contract=contract;self.stable_seconds=float(stable_seconds)
        self.timeout_seconds=timeout_seconds;self.reset()

    def reset(self):
        self._started=None;self._last_now=None;self._stable_since=None
        self._signature=None;self._result=None

    def check(self,now,boundary_trusted,task_extent_complete,evidence_id,audit,
              surface_progress_id,remaining_unknown_volume_m3,observed_surface_units,
              path_support_complete=False,unknown_boundary_interfaces=0,
              unverified_portals=0,important_visible_blind_regions=0,
              navigation_hold=None,timed_out=False,fault=None):
        """Evaluate an externally produced, exhaustive finite audit.

        `surface_progress_id` fingerprints genuinely observed external surfaces;
        repeating frames without new observations must not fake its change.
        Support of the reachable audited paths must be genuinely measured, not
        inferred from a missing floor ray. Boundary/portal unknowns and important
        external blinds block the observable certificate even at high raw volume
        coverage. The original full-volume UNKNOWN ledger remains caller-owned.
        """
        if (not math.isfinite(now) or (self._last_now is not None and now<self._last_now)
                or not math.isfinite(remaining_unknown_volume_m3) or remaining_unknown_volume_m3<0):
            raise ValueError('Monotone simulation clock and nonnegative UNKNOWN volume required')
        for value in (observed_surface_units,unknown_boundary_interfaces,unverified_portals,important_visible_blind_regions):
            if not isinstance(value,int) or value<0:raise ValueError('Invalid surface/interface count')
        if not isinstance(audit,ViewAudit):raise TypeError('ViewAudit required')
        if not evidence_id or not surface_progress_id:raise ValueError('Current map/surface identities required')
        self._last_now=float(now)
        if self._result is not None and self._result.state in _TERMINAL:return self._result
        if self._started is None:self._started=float(now)
        reasons=[]
        if not boundary_trusted:reasons.append('observable_boundary_untrusted')
        if not task_extent_complete:reasons.append('observable_task_extent_incomplete')
        if not path_support_complete:reasons.append('observable_path_support_incomplete')
        if audit.evidence_id!=evidence_id:reasons.append('observable_audit_stale')
        classified=(audit.known_safe_poses+audit.known_occupied_poses+audit.outside_task_poses+
                    audit.unknown_poses+audit.unsupported_poses)
        if not audit.total_poses or classified!=audit.total_poses:
            reasons.append('observable_pose_accounting_incomplete')
        if not audit.enumeration_complete:reasons.append('observable_enumeration_incomplete')
        if audit.unknown_poses:reasons.append('observable_unclassified_unknown_poses')
        if audit.unsupported_poses:reasons.append('observable_unsupported_candidate_poses')
        if audit.failed_pose_checks:reasons.append('observable_pose_checks_failed')
        if not audit.reachability_complete:reasons.append('observable_reachability_search_incomplete')
        if audit.search_budget_exhausted:reasons.append('observable_search_budget_exhausted')
        if audit.unsafe_current_pose:reasons.append('observable_current_pose_conflict')
        if not 0<audit.reachable_safe_poses<=audit.known_safe_poses:
            reasons.append('observable_reachable_component_invalid')
        if (not audit.scoring_complete or audit.scored_reachable_poses!=audit.reachable_safe_poses):
            reasons.append('observable_view_scoring_incomplete')
        if audit.best_gain_m3>=self.contract.gain_threshold_m3:
            reasons.append('observable_useful_reachable_view_remains')
        if audit.important_gain_count:reasons.append('observable_critical_gain_remains')
        if unknown_boundary_interfaces:reasons.append('observable_unknown_room_interface')
        if unverified_portals:reasons.append('observable_unverified_portal')
        if important_visible_blind_regions:reasons.append('observable_important_external_blind_region')
        if not observed_surface_units:reasons.append('observable_no_external_surface_observation')
        if navigation_hold:reasons.append('observable_navigation_hold:'+str(navigation_hold))
        signature=(evidence_id,surface_progress_id)
        if signature!=self._signature:
            self._stable_since=None;self._signature=signature
        expired=timed_out or (self.timeout_seconds is not None and now-self._started>=self.timeout_seconds)
        if fault:state=ObservableState.ABORTED;reasons.append('observable_fault:'+str(fault))
        elif expired:state=ObservableState.PARTIAL_UNRESOLVED;reasons.append('observable_time_budget')
        elif reasons:state=ObservableState.EXPLORING
        else:
            if self._stable_since is None:self._stable_since=float(now)
            state=ObservableState.OBSERVABLE_VIEW_COMPLETE if now-self._stable_since>=self.stable_seconds else ObservableState.STABILIZING
        if reasons:self._stable_since=None
        stable=0. if self._stable_since is None else float(now-self._stable_since)
        self._result=ObservableResult(state,tuple(reasons),stable,float(remaining_unknown_volume_m3),
                                      observed_surface_units,asdict(audit),asdict(self.contract))
        return self._result
