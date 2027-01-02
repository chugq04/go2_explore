"""Sensor-only exploration coordinator; all arrays use VoxelMap XY indexing.

Strict mode is the default. Optional bounded free-neighbour interpolation is a
separate planning assumption for smooth static indoor environments, NEVER added
as observed evidence or used to raise coverage scores. This is SCAN-inspired
volumetric/heading checking, not an implementation of SCAN's B-spline optimizer.
"""
from dataclasses import asdict
import json
import hashlib
from pathlib import Path
import math
import time
from collections import deque
import numpy as np
from scipy import ndimage as ndi

from .coverage import Coverage, ObservationEvidence, Candidate, UnresolvedRegion
from .search import astar, PathFollower, wrap
from .voxel import VoxelMap
from .boundary import UpperWallBoundary
from .start_region import KnownStartRegion
from .recovery import plan_front_margin_retreat,validate_front_margin_retreat
from .timing import measured,summary as timing_summary
from .view_coverage import ViewCoverage
from .guidance import route_with_start_connectors
from .local_route import reserved_approach
from .sweep import choose_sweep, choose_portal
from . import aisle


class Explorer:
    def __init__(self, config, start):
        self.cfg=dict(config)
        if self.cfg.get('camera_route')=='adaptive' and self.cfg.get('row_sweeps'):
            raise ValueError('Adaptive and row-guided selection are mutually exclusive')
        r=config['resolution'];n=int(round(config['map_extent_m']/r))
        profile=config.get('body_envelope','rectangular')
        if profile=='rectangular':
            map_type=VoxelMap;extra={}
        elif profile in ('general_slow','low_speed_straight','general_cruise','general_fast'):
            from .envelope_map import EnvelopeVoxelMap
            root=Path(__file__).resolve().parents[1]
            manifest=json.loads((root/'exploration/body_envelope_manifest.json').read_text())
            changed=[name for name,expected in manifest['source_sha256'].items()
                     if not (root/name).is_file() or hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected]
            if changed:raise ValueError('Measured envelope sources changed; reprofile first: '+', '.join(changed))
            limit=.50 if profile=='general_fast' else .25 if profile=='general_cruise' else .15
            if not 0<config['speed_mps']<=limit or not 0<config['yaw_speed_rps']<=.20:
                raise ValueError('Requested velocity exceeds the selected measured envelope')
            if profile in ('general_cruise','general_fast') and (config['speed_mps'] not in (.15,.25,.50) or config.get('allow_reverse',False)):
                raise ValueError('Cruise requires forward-only measured speed')
            map_type=EnvelopeVoxelMap;extra={'profile':profile}
        else:raise ValueError('Unknown body envelope profile')
        self.map=map_type((start[0]-n*r/2,start[1]-n*r/2,-.2),r,(n,n,int(math.ceil(2.7/r))),
                          robot_half_extents=config['robot_half_extents_m'],
                          robot_height=config['robot_height_m'],
                          support_radius=config['support_radius_m'],
                          outlier_cleanup=config.get('outlier_cleanup',True),**extra)
        bounds=config.get('task_bounds')
        if bounds is not None:
            b=np.asarray(bounds,float)
            if (b.shape!=(4,) or not np.isfinite(b).all() or b[0]>=b[1] or b[2]>=b[3]
                    or b[0]<self.map.origin[0] or b[1]>self.map.upper[0]
                    or b[2]<self.map.origin[1] or b[3]>self.map.upper[1]):
                raise ValueError('Task bounds must be finite, ordered and entirely inside the voxel map; no clipping allowed')
        self.evidence=ObservationEvidence((n,n),required_frames=3,baseline=.4)
        self.coverage=Coverage(r,min_fraction=config['min_fraction'],min_gain_m2=config['candidate_min_gain_m2'],
                               stable_seconds=config['stable_seconds'],
                               timeout_seconds=config['max_duration_s'],
                               unresolved_seconds=config['no_progress_partial_s'])
        self.follower=PathFollower(config['speed_mps'],config['yaw_speed_rps'],horizon=1.12 if profile in ('general_cruise','general_fast') else .6,
                                   separate_turns=profile!='rectangular',allow_reverse=config.get('allow_reverse',False),
            heading_tolerance=.07 if profile in ('general_cruise','general_fast') else .12,
            turn_threshold=.14 if profile in ('general_cruise','general_fast') else .18,
            turn_release=.045 if profile in ('general_cruise','general_fast') else .06)
        self.camera_coverage=None
        self.camera_objective=None
        if config.get('camera_coverage_enabled',False):
            from .camera_coverage import CameraCoverage
            from .camera_gain import optical_rays
            self.camera_coverage=CameraCoverage(
                resolution=float(config.get('camera_surface_resolution_m',.10)),
                required_frames=int(config.get('camera_required_frames',3)))
            rig=json.loads((Path(__file__).resolve().parents[1]/'robot/calibration.json').read_text())
            self.camera_extrinsic=np.asarray(rig['T_base_from_camera_optical'])
            K=np.asarray(rig['K'])
            self.camera_gain_rays=optical_rays(*rig['resolution'],K[0,0],K[1,1],K[0,2],K[1,2])
            slopes=self.camera_gain_rays[:,:2]/self.camera_gain_rays[:,2:]
            self.camera_fov_min=slopes.min(axis=0)
            self.camera_fov_max=slopes.max(axis=0)
            from .camera_objective import CameraObjective
            self.camera_objective=CameraObjective(self.map,self.camera_coverage,config)
        self.start=np.array(start,float);self.pose=self.start.copy()
        self.ground=0.;self.now=0.;self.began=None;self.last_plan=-10.
        self.last_gain_time=0.;self.confirmed_count=0
        self.goal=None;self.goal_since=0.;self.failed=[];self.goal_log=[]
        self.goal_timeout=18.
        self.plan_free=None;self.grid=None;self.result=None
        self.last_reason='initializing';self.last_plan_info={};self.total_distance=0.
        self.max_displacement=0.
        self.history=[];self.last_command=np.zeros(3)
        self.selection_stats={}
        self._candidate_cursor=0
        self._patrol_cursor=0
        self.navigation_hold=None
        self.current_conflict=None
        self.motion_evidence=None
        self.recovery_plan=None
        self.recovery_events=[]
        self.reobserve_until=0.
        self.raw_observations=deque(maxlen=30)
        self._last_recovery_try=-float('inf')
        self._recovery_stop=None
        self._recovery_previous=None
        self._recovery_history=None
        self._selector=None
        self._selection_error=None
        self._coverage_last=-float('inf')
        self.initial_scan_target=float(config.get('initial_scan_radians',0.))
        self.initial_scan_progress=0.
        self._initial_scan_previous=float(start[2])
        self._initial_scan_commanded=False
        self.view_result=None
        self.view_masks=None
        self.geometry_diagnostic=None
        self.view_coverage=ViewCoverage(fine_resolution=r,
            observation_resolution=float(config.get('view_resolution_m',
                .10 if config.get('coverage_metric')=='view_3d' else 2*r)),
            required_frames=3,min_explained_fraction=config['min_fraction'],
            max_unknown_diameter=.30,max_unknown_component_volume=.03,
            stable_seconds=config['stable_seconds'],timeout_seconds=config['max_duration_s'],
            unresolved_seconds=config['no_progress_partial_s'])
        self.view_return_counts=None
        self._last_substantial_view_gain=0.
        self._last_substantial_view_volume=0.
        self._global_search_request=False
        self._selection_mode='normal'
        self._prefetched_result=None
        self.corners=None
        self.last_lateral=-math.inf
        if self.cfg.get('lateral_observation'):
            from .lateral import qualify
            qualify(self)
        if self.cfg.get('camera_route') in ('flow','glide','adaptive'):
            from .curve import Corners
            self.corners=Corners(self)
            self.follower.smooth_approach=True
            self.follower.guard_slow_drift=self.cfg.get('camera_route') in ('glide','adaptive')
            self.follower.guard_pivot_rate=self.cfg.get('camera_route') in ('glide','adaptive')
        self._prefetch_distance=float(config.get('prefetch_distance_m',.65))
        self._repair_goal=None
        self._local_check=-math.inf
        self.local_repairs=[]
        self._route_epoch=0
        self._prefetch_started=-float('inf')
        self._initial_release=None
        self._handoff_counts=dict(submitted=0,accepted=0,discarded=0,blocked=0)
        self._floor_task_cache=None
        self._rejected_exits=[]
        self._probe_streak=0
        self.last_interior=-100.
        self.last_side_look=-100.
        self.side_looks=0
        self.last_home_inspection=-100.
        self.last_active_motion=None
        self.last_residual=-100.
        self.selection_events=[]
        self._global_request_time=-float('inf')
        self.coverage_metric=config.get('coverage_metric','collision_column')
        if self.coverage_metric not in ('collision_column','view_3d'):raise ValueError('Unknown coverage objective')
        self._task_cache=None
        self.performance={'observe_s':[],'tick_s':[]}
        self.manual=False;self.fault=None
        root=Path(__file__).resolve().parents[1]
        self.lidar_mount=np.asarray(json.loads((root/'robot/calibration.json').read_text())['T_base_from_lidar'])
        with np.load(root/'robot/mid360.npz') as bank:
            angle=bank['angles'][:int(bank['starts'][1]):64].astype(float)*1e-4
        a,b=angle.T
        self.gain_rays=np.column_stack((np.cos(b)*np.cos(a),np.cos(b)*np.sin(a),np.sin(b)))
        self.base_height=.35
        method=config.get('boundary_method','none')
        if method not in ('none','upper_walls'):raise ValueError('Unsupported boundary method')
        if config['boundary_trusted'] and bounds is None and method=='none':
            raise ValueError('Trust requires an explicit task boundary, not the currently observed extent')
        self.boundary_detector=UpperWallBoundary() if method=='upper_walls' and bounds is None else None
        self.boundary_result=None
        self.boundary_events=[]
        self.boundary_trusted=bool(config['boundary_trusted']) and bounds is not None
        self.inferred_bounds=None
        self._task_union=None
        self._last_boundary_check=-float('inf')
        prior=config.get('known_start_region')
        self.start_region=None if prior is None else KnownStartRegion(self.map,self.start,
            prior['radius_m'],prior['height_m'],ground_z=0.)

    @measured('observe_s')
    def observe(self,points,sensor,pose,now,motion=None):
        p=np.asarray(points,float);sensor=np.asarray(sensor,float)
        self.raw_observations.append((float(now),p.copy(),sensor.copy(),np.asarray(pose,float).copy()))
        if self.began is None:self.began=now;self.last_gain_time=now
        self.total_distance+=np.linalg.norm(np.asarray(pose)[:2]-self.pose[:2])
        self.pose=np.array(pose,float);self.now=float(now)
        if self._initial_scan_commanded:
            self.initial_scan_progress+=max(0.,wrap(float(self.pose[2])-self._initial_scan_previous))
        self._initial_scan_previous=float(self.pose[2])
        self._initial_scan_commanded=False
        self.max_displacement=max(self.max_displacement,float(np.linalg.norm(self.pose[:2]-self.start[:2])))
        self.base_height=float(sensor[2]-self.lidar_mount[2,3])
        self.map.update(p,sensor,base_pose=pose,stamp=now,
                        dense_ground=bool(self.cfg.get('local_navigation')))
        if motion is not None:
            motion.layer.reconcile(self.map,p,sensor,now,motion.tracks)
        if self.camera_objective is not None:
            self.camera_objective.add_geometry(p)
        self.grid=self.map.query_2d()
        if self.boundary_detector is not None and now-self._last_boundary_check>=1.:
            self._last_boundary_check=now
            self.boundary_result=self.boundary_detector.update(self.map,self.pose,now)
            self.boundary_trusted=self.boundary_result.trusted
            state='confirmed' if self.boundary_trusted else 'candidate' if self.boundary_result.bounds is not None else 'insufficient'
            if not self.boundary_events or self.boundary_events[-1]['state']!=state or self.boundary_events[-1]['bounds']!=self.boundary_result.bounds:
                self.boundary_events.append(dict(time_s=float(now),state=state,**self.boundary_result.report()))
            if self.boundary_result.bounds is not None:
                self.inferred_bounds=self.boundary_result.bounds
        # Coverage means actual ground hit AND actual free evidence in every collision-height voxel.
        # We intentionally do not assert that sparse rays have observed the whole room volume.
        # A cumulative map must NEVER masquerade as a fresh re-observation.
        # Count only ground endpoints actually present in this timestamped scan.
        fresh_ground=np.zeros(self.map.shape[:2],bool)
        ground=p[np.isfinite(p).all(axis=1)&(abs(p[:,2]-self.map.ground_z)<=self.map.floor_tolerance)]
        if len(ground):
            cells=self.map.world_to_grid(ground[:,:2])
            valid=((cells>=0)&(cells<np.array(self.map.shape[:2]))).all(axis=1)
            fresh_ground[cells[valid,0],cells[valid,1]]=True
        actual=self.grid['known_free'] & fresh_ground
        occluded=self.grid['overhead']
        self.evidence.update(actual,self.pose[:2],multiview_mask=occluded,now=now)
        n=int(self.evidence.confirmed.sum())
        if n>self.confirmed_count:self.last_gain_time=now
        self.confirmed_count=n
        self.plan_free=None
        self._floor_task_cache=None
        self.history.append([now,*self.pose])

    def _planning(self):
        if self.plan_free is None:
            distance=self.cfg['planning_interpolation_m']
            if distance>0:
                cells=int(math.floor(distance/self.map.resolution+1e-9))
                self.plan_free=ndi.maximum_filter(self.map.free,size=(2*cells+1),mode='constant')
            else:self.plan_free=self.map.free
            if self.start_region is not None:
                self.plan_free=np.maximum(self.plan_free,self.start_region.free)
        return self.plan_free

    def valid(self,p,q):
        # Only the actually estimated current robot volume can bootstrap its own unknown cells.
        bounds=self.cfg.get('task_bounds')
        if bounds is None and self.boundary_trusted:bounds=self.inferred_bounds
        if bounds is not None:
            if any(not (bounds[0]<=a[0]<=bounds[1] and bounds[2]<=a[1]<=bounds[3]) for a in (p,q)):
                self.last_rejection={'reason':'outside_task','details':{'pose':tuple(q)}}
                return False
        raw=self.map.free
        self.map.free=self._planning()
        support=self.map._supported()
        if self.start_region is not None:
            self.map._support_cache=support|self.start_region.support
        try:
            result=self.map.check_segment(p,q,current_pose=getattr(self,'_physical_pose',self.pose))
            if not result:
                self.last_rejection=dict(reason=result.reason,details=result.details)
                if getattr(self,'_checking_control',False):self.last_control_rejection=self.last_rejection
            return bool(result)
        finally:
            self.map.free=raw
            self.map._support_cache=support

    def task(self):
        result=np.zeros(self.map.shape[:2],bool)
        bounds=self.cfg.get('task_bounds')
        if bounds is not None:
            xmin,xmax,ymin,ymax=bounds
            xy=self.map.grid_to_world(np.indices(result.shape).transpose(1,2,0))
            return (xy[:,:,0]>=xmin)&(xy[:,:,0]<=xmax)&(xy[:,:,1]>=ymin)&(xy[:,:,1]<=ymax)
        if self.inferred_bounds is not None:
            xmin,xmax,ymin,ymax=self.inferred_bounds
            xy=self.map.grid_to_world(np.indices(result.shape).transpose(1,2,0))
            result=(xy[:,:,0]>=xmin)&(xy[:,:,0]<=xmax)&(xy[:,:,1]>=ymin)&(xy[:,:,1]<=ymax)
        else:
            # Unknown task extent is diagnostic only, never a reason to finish.
            ids=np.argwhere(self.map.support_hits>0)
            if len(ids):
                lo=ids.min(0);hi=ids.max(0)+1;result[lo[0]:hi[0],lo[1]:hi[1]]=True
        # Inference cannot erase an earlier task region just because its boundary moves.
        self._task_union=result if self._task_union is None else self._task_union|result
        return self._task_union.copy()

    @property
    def active_result(self):
        if self.camera_objective is not None:
            return self.camera_objective.result
        return self.view_result if self.coverage_metric=='view_3d' else self.result

    def completion_report(self):
        if self.camera_objective is not None:
            return self.active_result.report() if self.active_result is not None else None
        return self.lidar_completion_report()

    def lidar_completion_report(self):
        if self.camera_objective is not None:
            return self.geometry_diagnostic
        if self.coverage_metric=='view_3d':
            if self.view_result is None:return None
            report=self.view_result.report()
            report['fraction']=self.view_result.explained_fraction
            report['metric']='sensor_view_coverage_v1'
            return report
        return None if self.result is None else asdict(self.result)

    def task_volume(self):
        band=self.cfg.get('view_height_band_m',[.06,1.30])
        lo=self.map.origin[2]+np.arange(self.map.shape[2])*self.map.resolution
        selected=(lo<band[1]-1e-9)&(lo+self.map.resolution>band[0]+1e-9)
        return self.task()[:,:,None]&selected[None,None,:]

    def _ground_masks(self):
        # One worker snapshot contains a fixed task and ground history. Reuse
        # these projections during ranking, never across live scan revisions.
        if self._floor_task_cache is None or self._selector is not None:
            factor=self.view_coverage.factor
            observed=self.map.support_hits>=3
            pad=[(0,(-n)%factor) for n in observed.shape]
            observed=np.pad(observed,pad);nx,ny=observed.shape
            masks=(self.task(),observed.reshape(nx//factor,factor,ny//factor,factor).any(axis=(1,3)))
            if hasattr(self,'_physical_pose'):self._floor_task_cache=masks
            return masks
        return self._floor_task_cache

    def _candidate_gain(self,xy,yaw=None):
        if self.camera_coverage is not None:
            from .camera_gain import predict_camera_gain
            if yaw is None:yaw=math.atan2(xy[1]-self.pose[1],xy[0]-self.pose[0])
            return predict_camera_gain(self,xy,yaw)
        # Predict *first* unknown intersections of the measured tilted scan pattern.
        # Never count unseen volume behind the first unknown or an occupied return.
        if yaw is None:yaw=math.atan2(xy[1]-self.pose[1],xy[0]-self.pose[0])
        c,s=math.cos(yaw),math.sin(yaw)
        R=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        origin=np.r_[xy,self.base_height]+R@self.lidar_mount[:3,3]
        directions=self.gain_rays@(R@self.lidar_mount[:3,:3]).T
        steps=np.arange(.1,4.01,self.map.resolution*.7)
        points=origin+directions[:,None,:]*steps[None,:,None]
        ids=self.map.world_to_grid(points)
        good=((ids>=0)&(ids<np.array(self.map.shape))).all(axis=-1)
        ids=np.clip(ids,0,np.array(self.map.shape)-1)
        hit=self.map.hits[ids[:,:,0],ids[:,:,1],ids[:,:,2]]>0
        unknown=self.map.free[ids[:,:,0],ids[:,:,1],ids[:,:,2]]==0
        # Within .6 m of the candidate, sparse near-field data do not predict useful views.
        relevant=steps[None,:]>.6
        stop=(~good)|hit|(unknown & relevant)
        first=np.argmax(stop,axis=1)
        rows=np.arange(len(directions))
        chosen=ids[rows,first]
        positions=points[rows,first]
        if self.coverage_metric=='view_3d':
            # Standard optimistic NBV information prediction: unknown may reveal
            # more unknown behind it, while KNOWN occupied always occludes.
            # This does not carve map free, authorize motion, or count actual
            # coverage. If an unknown obstacle is revealed, the next observation
            # adds an occupied return and removes its hidden reward thereafter.
            # Stopping prediction at the first *fine* unknown can otherwise give
            # zero gain merely because that coarse view bin was already seen,
            # even though a large hidden area remains farther along the ray.
            before=np.cumsum((~good)|hit,axis=1)==0
            band=self.cfg.get('view_height_band_m',[.06,1.30])
            if self.cfg.get('view_gain_model','optimistic')=='first_unknown':
                selected=stop.any(axis=1)&unknown[rows,first]&~hit[rows,first]&good[rows,first]
                selected &= (positions[:,2]>=band[0])&(positions[:,2]<band[1])
                coarse=chosen[selected]//self.view_coverage.factor
            else:
                selected=before & relevant & (points[:,:,2]>=band[0]) & (points[:,:,2]<band[1])
                coarse=ids[selected]//self.view_coverage.factor
            shape=tuple((n+self.view_coverage.factor-1)//self.view_coverage.factor for n in self.map.shape)
            flat=np.unique(np.ravel_multi_index(coarse.T,shape)) if len(coarse) else np.empty(0,dtype=int)
            useful=np.ones(len(flat),bool) if self.view_masks is None else self.view_masks['unknown'].ravel()[flat]
            volume_gain=float(useful.sum()*self.view_coverage.observation_resolution**3)
            weight=float(self.cfg.get('ground_view_gain_weight',0.))
            if weight>0:
                # The floor is a genuine observable surface, not a demand that
                # every collision-height column be free. A coarse air bin can
                # be observed while its ground endpoint still lacks repeat
                # evidence; reward a physically predicted unobstructed floor
                # view separately. This is prediction only, never a ground hit.
                dz=directions[:,2]
                t_floor=np.full(len(directions),np.inf)
                downward=dz< -1e-8
                t_floor[downward]=(self.map.ground_z-origin[2])/dz[downward]
                at=np.clip(np.searchsorted(steps,t_floor),0,len(steps)-1)
                reaches=(t_floor>.6)&(t_floor<=steps[-1])&before[rows,at]
                endpoints=origin+directions[reaches]*t_floor[reaches,None]
                if len(endpoints):
                    cells=self.map.world_to_grid(endpoints[:,:2])
                    valid=((cells>=0)&(cells<np.asarray(self.map.shape[:2]))).all(axis=1)
                    cells=cells[valid]
                    if len(cells):
                        task,observed=self._ground_masks()
                        cells=cells[task[cells[:,0],cells[:,1]]]
                    if len(cells):
                        factor=self.view_coverage.factor
                        ground_bins=np.unique(np.ravel_multi_index((cells//factor).T,observed.shape))
                        floor_units=int((~observed.ravel()[ground_bins]).sum())
                        volume_gain+=weight*floor_units*self.view_coverage.observation_resolution**2
            return volume_gain
        gain=stop.any(axis=1)&unknown[rows,first]&~hit[rows,first]&good[rows,first]
        gain &= (positions[:,2]>=.04)&(positions[:,2]<1.2)
        cells=chosen[gain,:2]
        if not len(cells):return 0.
        flat=np.unique(np.ravel_multi_index(cells.T,self.map.shape[:2]))
        return float(np.sum(~self.evidence.confirmed.ravel()[flat])*self.map.resolution**2)

    def _path_timeout(self,path):
        travel=sum(np.linalg.norm(np.asarray(b[:2])-a[:2])/max(.05,min(.25,self.cfg['speed_mps']))
                   +abs(wrap(b[2]-a[2]))/max(.1,self.cfg['yaw_speed_rps'])
                   for a,b in zip(np.asarray(path[:-1]),np.asarray(path[1:])))
        return max(18.,travel*1.6+5.)

    def warm_selector(self):
        if self._selector is None and self.cfg.get('async_selection',False):
            from .async_select import AsyncSelector
            self._selector=AsyncSelector()

    def _request_selection(self,prefetch=False):
        if not prefetch and self.goal is not None:
            self._clear_active_path()
        if not self.cfg.get('async_selection',False):return self._select()
        self._selection_mode='prefetch' if prefetch else 'repair' if self._repair_goal is not None else 'normal'
        if prefetch:self._prefetch_started=self.now
        self.warm_selector()
        if not self._selector.pending:
            self._global_search_request=bool(self.coverage_metric=='view_3d'
                and self.cfg.get('global_reachable_views',False)
                and self.now-self._last_substantial_view_gain>self.cfg.get('global_view_stall_s',15.)
                and self.now-self._global_request_time>8.)
            if self._global_search_request:self._global_request_time=self.now
            submitted=self._selector.submit(self)
            if submitted and self._selection_mode=='repair':
                self._repair_goal=None
            if (submitted and self.cfg.get('camera_route') in ('glide','adaptive')
                    and self._initial_release is None and not prefetch and not self.goal_log):
                # Reproducible simulated startup, independent of child-process
                # import time. Continue sensing and checking the current pose.
                self._initial_release=self.now+.70
        self.selection_stats.update(status='SEARCH_PENDING',searched_all=False,
                                    global_reachable_request=self._global_search_request)
        return 0.

    def _poll_selection(self):
        if self._selector is None:return
        if self._initial_release is not None and self.now+1.e-8<self._initial_release:
            return
        result=self._selector.poll()
        if result is None:
            self._selection_error=self._selector.last_error
            return
        self._selection_error=result.get('error')
        if result.get('epoch',self._route_epoch)!=self._route_epoch or self.manual:
            self._handoff_counts['discarded']+=1
            self._record_selection(result,False,'DISCARDED_EPOCH_OR_MANUAL')
            return
        if self._selection_error:
            self.selection_stats=dict(status='SEARCH_WORKER_ERROR',error=self._selection_error,searched_all=False)
            self._record_selection(result,False,'SEARCH_WORKER_ERROR')
            return
        if result.get('mode')=='prefetch':
            if self.goal is not None and result.get('path'):
                if self.cfg.get('row_sweeps'):
                    from .row_route import refresh_probe
                    if refresh_probe(self,result['info']):
                        self._handoff_counts['discarded']+=1
                        self._record_selection(result,False,'ROW_REOBSERVE')
                        return
                if result['info'].get('earlier_bend_m') and not aisle.adopt_bend(self,result):
                    self._handoff_counts['discarded']+=1
                    self._record_selection(result,False,'BEND_NOT_ADOPTED')
                    return
                self._prefetched_result=result
                if self.camera_coverage is not None:self._extend_straight(result)
            else:
                self._handoff_counts['discarded']+=1
                if self._cancel_blocked_start(result):
                    self._record_selection(result,False,'START_GOAL_OCCUPIED')
                else:
                    self._record_selection(result,False,'PREFETCH_EMPTY_OR_INACTIVE')
            return
        self._apply_selection_result(result)

    def _cancel_blocked_start(self,result):
        """Preserve turning space when a new hit blocks the first endpoint.

        The worker checked a future pose. Recheck the endpoint here before
        cancelling. Neither a stale conflict nor missing future observations
        should cancel a valid approach. Normal selection must plan again
        from the measured pose, with the same occupied voxel still present.
        """
        if (not (self.cfg.get('row_sweeps') or self.cfg.get('camera_route')=='adaptive')
                or self.goal is None or len(self.goal_log)!=1
                or self.last_plan_info.get('search_space')!='forward_corridor'
                or self.follower.reason!='tracking' or len(self.follower.path)!=2
                or self.corners.active is not None
                or result.get('selection',{}).get('status')!='CURRENT_MAP_CONFLICT'
                or result.get('prefetch_anchor') is None
                or not np.allclose(result['prefetch_anchor'],self.goal,rtol=0.,atol=1.e-7)
                or self.valid(self.goal,self.goal) or self.last_rejection['reason']!='occupied'):
            return False
        self.last_plan_info['abandoned']=dict(time=self.now,reason='occupied_start_goal',
                                             rejection=self.last_rejection)
        self.failed.append((*self.goal,self.now))
        self._handoff_counts['blocked']+=1
        self._clear_active_path()
        return True

    def _extend_straight(self,result):
        # Fuse only two genuinely collinear forward sweeps. Never shortcut a
        # bend, a portal entry or a scan stop just because endpoints are close.
        path=result['path'];f=self.follower
        if (self.last_plan_info.get('search_space')!='forward_corridor' or
                result['info'].get('search_space')!='forward_corridor' or len(path)!=2 or
                f.reason!='tracking' or f.index!=len(f.path)-1 or f.index<1):return False
        a,b=path
        if math.dist(f.path[-2][:2],a[:2])<1e-7:return False
        if not np.allclose(a,self.goal,atol=1e-6,rtol=0) or abs(wrap(b[2]-a[2]))>1e-6:return False
        u=np.array([math.cos(a[2]),math.sin(a[2])]);d=np.subtract(b[:2],a[:2])
        if d@u<=0 or abs(u[0]*d[1]-u[1]*d[0])>1e-6:return False
        if abs(wrap(self.pose[2]-a[2]))>.08:return False
        if not self.valid(f.path[-2],a) or not self.valid(a,b):return False
        # Keep the original line, never a diagonal shortcut from a drifted pose.
        result=dict(result,path=[f.path[-2],tuple(b)],pose=self.pose.tolist(),
                    info=dict(result['info'],merged_straight=True))
        if not self._apply_selection_result(result):return False
        self._handoff_counts['accepted']+=1
        return True

    def _record_selection(self,result,accepted,status):
        if self.cfg.get('camera_route') not in ('glide','adaptive'):return
        path=result.get('path')
        info=result.get('info',{}) if path else {}
        details=result.get('selection',{})
        diagnostics={k:details[k] for k in (
            'sampled_positions','headings','gain_pass','endpoint_checked','endpoint_valid',
            'astar_attempted','search_budget','rejections','queue_resumed','queue_remaining',
            'home_observation','closing_plan','linked_views','gap_departures','approach_chords','primary_wall_s','ranking_wall_s','fallback_wall_s',
            'patrol_checked','deep_search_reason','deep_patrol_reason','home_link_wall_s',
            'deep_wall_s','patrol_wall_s','attempts') if k in details}
        self.selection_events.append(dict(time=self.now,diagnostics=diagnostics,epoch=result.get('epoch'),
            mode=result.get('mode'),identity=result.get('identity'),pose=self.pose.tolist(),
            goal=path[-1] if path else None,proposed=info.get('search_space'),
            worker_status=result.get('selection',{}).get('status'),worker_wall_s=result.get('wall_s'),
            spline_attempts=result.get('info',{}).get('spline_attempts',[]),
            guide_method=info.get('guide_method'),
            snapshot_revision=result.get('map_revision'),live_revision=self.map.revision,
            adaptive_candidates=result.get('selection',{}).get('adaptive_candidates'),
            adaptive_feasible=result.get('selection',{}).get('adaptive_feasible'),
            refine_candidates=result.get('selection',{}).get('refine_candidates'),
            refine_selected=result.get('selection',{}).get('refine_selected'),
            short_bend=result.get('selection',{}).get('short_bend'),
            lane_views=result.get('selection',{}).get('lane_views'),
            lateral_screen=result.get('selection',{}).get('lateral_screen'),
            lateral_exits=result.get('selection',{}).get('lateral_exits'),
            lateral_ranked=result.get('selection',{}).get('lateral_ranked'),
            observation_exits=result.get('selection',{}).get('observation_exits'),
            pivot_candidates=result.get('selection',{}).get('pivot_candidates'),
            reserve_rejections=result.get('selection',{}).get('reserve_rejections',0),
            home_detours_filtered=result.get('selection',{}).get('home_detours_filtered',0),
            home_link_rejections=result.get('selection',{}).get('home_link_rejections',0),
            finishing_retraces=result.get('selection',{}).get('finishing_retraces',0),
            residual_trigger=(info.get('residual_view') or {}).get('trigger'),
            row_check=result.get('selection',{}).get('row_check'),
            portal_scan=result.get('selection',{}).get('portal_scan'),
            bend_check=result.get('bend_check'),
            status=status,accepted=accepted,rejection=getattr(self,'last_rejection',None)
            if status in ('LATEST_MAP_RECHECK_FAILED','FIRST_COMMAND_BLOCKED') else None))

    def _apply_selection_result(self,result):
        accepted=self._try_selection_result(result)
        self._record_selection(result,accepted,self.selection_stats.get('status'))
        return accepted

    def _try_selection_result(self,result):
        self.selection_stats=dict(result['selection'])
        if result.get('mode')=='prefetch':self.selection_stats['status']='PREFETCH_READY'
        self.selection_stats['worker_wall_s']=result['wall_s']
        self.selection_stats['snapshot_revision']=result['map_revision']
        if result.get('mode')!='prefetch':
            self._candidate_cursor=result['cursor']
            self._patrol_cursor=result.get('patrol_cursor',0)
        if self.manual or self.navigation_hold=='current_pose_map_conflict':return False
        path=result['path'];old=np.asarray(result['pose'])
        if (np.linalg.norm(old[:2]-self.pose[:2])>.25 or abs(wrap(old[2]-self.pose[2]))>.30):
            self.selection_stats['status']='STALE_START_REPLAN';return False
        if len(path)<2:return False
        lateral=result['info'].get('lateral')
        if lateral is not None:
            from .lateral import recheck
            path=recheck(self,lateral)
            if not path:
                self.selection_stats['status']='LATERAL_VIEW_LOST'
                return False
        if self.cfg.get('corridor_sweeps',False) and math.dist(path[-1][:2],self.pose[:2])<.18 and abs(wrap(path[-1][2]-self.pose[2]))<.22:
            self.selection_stats['status']='ALREADY_VISITED';return False
        if aisle.enabled(self) and not result['info'].get('portal'):
            if self.cfg.get('camera_route') in ('glide','adaptive'):
                from .glide import near_home_detour,side_still_useful,bypass_reserve,finish_exit
                from .residual_views import costly_departure
                if costly_departure(self,path,result['info']):
                    self.selection_stats['status']='DEFER_LATE_DEPARTURE'
                    return False
                if (self.cfg.get('local_navigation') and self.cfg.get('camera_route')=='adaptive'
                        and result.get('mode')=='prefetch' and result['info'].get('probe_action')
                        and aisle.budget_left(self)>35.):
                    from .adaptive_route import recent_dwell
                    if recent_dwell(self)>=6.:
                        # A predicted arrival never has measured residence.
                        # Give the exit search one chance from the real pose
                        # before accepting another short probe or yaw change.
                        self.selection_stats['status']='RECHECK_EXIT_AT_ARRIVAL'
                        return False
                if result['info'].get('residual_view'):
                    from .residual_views import fresh
                    # A predicted arrival cannot establish the absence of a
                    # forward leg. Re-select from the actual pose once, with
                    # the measurements acquired over the final approach.
                    if (self.cfg.get('local_navigation') and result.get('mode')=='prefetch'
                            and result['info']['residual_view'].get('trigger')=='no_fresh_leg'
                            and abs(wrap(path[-1][2]-self.pose[2]))>math.pi/2):
                        self.selection_stats['status']='RECHECK_FORWARD_AT_ARRIVAL'
                        return False
                    if not fresh(self,path):
                        self.selection_stats['status']='RESIDUAL_SWEEP_STALE'
                        return False
                    path=[tuple(self.pose),(*self.pose[:2],path[1][2])]
                if result['info'].get('search_space')=='homeward_camera_view' and not finish_exit(self,path):
                    self.selection_stats['status']='FINISH_EXIT_BLOCKED'
                    return False
                if (result['info'].get('search_space')=='verified_camera_bypass'
                        and not all(bypass_reserve(self,a,b) for a,b in zip(path,path[1:]))):
                    self.selection_stats['status']='BYPASS_RESERVE_LOST'
                    return False
                if near_home_detour(self,path):
                    self.selection_stats['status']='DEFER_HOME_DETOUR'
                    return False
                if result['info'].get('side_observation') and not side_still_useful(self,path,result['info'].get('junction_watch')):
                    self.selection_stats['status']='SIDE_OBSERVATION_STALE'
                    return False
            # A preview can outlive most of its budget on an earlier leg.
            left=aisle.budget_left(self)
            if left<22.:
                d,_,yaw,_=aisle.path_stats(path,aisle.trail(self))
                outward=math.dist(path[-1][:2],self.start[:2])>math.dist(self.pose[:2],self.start[:2])
                if yaw/.20+d/.30>left and (yaw>.45 or outward):
                    self.selection_stats['status']='DEFER_UNFINISHABLE_LEG'
                    return False
            if not aisle.open_leg(self,path):
                self.selection_stats['status']='UNCOMMITTED_ROOF_APPROACH'
                self.failed.append((*path[-1],self.now));self.failed=self.failed[-48:]
                return False
        preview=result['info'].get('survey_exit')
        if preview and not aisle.pair_clear(self,path,preview):
            self.selection_stats['status']='SURVEY_EXIT_BLOCKED'
            return False
        if result['info'].get('search_space')=='home_inspection':
            from .home_observation import survey_current
            if (not self.map.hits[tuple(result['info']['voxel'])]
                    or (self.cfg.get('local_navigation') and self.cfg.get('camera_route')=='adaptive'
                        and not survey_current(self,result['info'],path))):
                self.selection_stats['status']='HOME_REOBSERVATION_STALE'
                return False
        if result['info'].get('roof_turn'):
            from .roof_views import still_useful
            if not still_useful(self,path):
                self.selection_stats['status']='ROOF_TURN_STALE_OR_BLOCKED'
                return False
        if result['info'].get('component_inspection'):
            from .gap_views import visible_floor
            target=result['info']['gap']['target']
            ledger=self.camera_coverage
            i,j=np.floor(np.asarray(target)/ledger.resolution).astype(int)
            if any(ledger.floor_records.get((i,j,z),0)>=ledger.required_frames for z in (-1,0)):
                self.selection_stats['status']='FLOOR_GAP_ALREADY_OBSERVED'
                return False
            if aisle.enabled(self) and aisle.inspection_cost(self,path,aisle.trail(self)) is None:
                self.selection_stats['status']='DEFER_INSPECTION_DETOUR'
                return False
            if not visible_floor(self,path[-1][:2],path[-1][2],target):
                self.selection_stats['status']='FLOOR_VIEW_NOW_BLOCKED'
                return False
        if self.cfg.get('penalize_retrace'):
            from .mission_progress import corridor_retrace
            if corridor_retrace(self,path,result['info']):
                self.selection_stats['status']='CORRIDOR_RETRACE_REJECTED'
                self.failed.append((*path[-1],self.now));self.failed=self.failed[-48:]
                return False
        if not self.follower.allow_reverse and any(
            (b[0]-a[0])*math.cos(b[2])+(b[1]-a[1])*math.sin(b[2]) < -1e-7
            for a,b in zip(path,path[1:])):
            self.selection_stats['status']='INCOMPATIBLE_DIRECTION';return False
        if self.cfg.get('local_navigation') and result.get('mode')=='normal':
            from .local_route import survey_departure,straight_refuge
            if not straight_refuge(self,path,result['info']):
                path=survey_departure(self,path,result['info'])
        # The worker never authorizes stale motion; revalidate every returned edge
        # against the latest map before replacing the current path.
        if not all(self.valid(a,b) for a,b in zip(path,path[1:])):
            self.selection_stats['status']='LATEST_MAP_RECHECK_FAILED';return False
        if (result['info'].get('search_space') in ('local_reconnection','departure_pivot')
                or result['info'].get('local_bypass') or result['info'].get('fallback_reserve')):
            from .local_route import reserve
            from .home_field import pivot_safe
            refuge=result['info'].get('departure_refuge')
            if (not reserve(self,path) or (refuge is not None and
                    (len(path)<3 or tuple(path[2])!=tuple(refuge) or not pivot_safe(self,refuge)))):
                self.selection_stats['status']='LOCAL_RESERVE_LOST'
                return False
            link=result['info'].get('home_link')
            if link is None and result['info'].get('fallback_reserve'):
                from .local_route import home_link_budget
                if home_link_budget(self,path[-1]) is not None:
                    self.selection_stats['status']='RECHECK_HOME_LINK_AT_ARRIVAL'
                    return False
            if link is not None:
                from .local_route import home_link_valid
                from .return_route import approach_tail
                if (not home_link_valid(self,path[-1],link['path'])
                        or (link.get('braking_tail') and
                            (not aisle.open_leg(self,link['path']) or not approach_tail(self,link['path'])))):
                    self.selection_stats['status']='HOME_LINK_LOST'
                    self.failed.append((*path[-1],self.now))
                    self.failed=self.failed[-48:]
                    return False
        if result['info'].get('adaptive'):
            if result['info'].get('search_space')=='observed_lane_view':
                from .adaptive_route import recent_dwell
                if (aisle.budget_left(self)<=35. or recent_dwell(self)<6.
                        or self.now-getattr(self,'last_lane_view',-math.inf)<24.
                        or aisle.inspection_cost(self,path,aisle.trail(self)) is None):
                    self.selection_stats['status']='LANE_VIEW_STALE'
                    return False
            from .adaptive_route import reserve
            if result['info'].get('observation_exit'):
                from .adaptive_route import exit_still_useful
                if not exit_still_useful(self,path):
                    self.selection_stats['status']='OBSERVATION_EXIT_STALE'
                    return False
            preview=result['info'].get('pivot_preview')
            if preview:
                from .adaptive_route import preview_still_useful
                if not preview_still_useful(self,path,preview):
                    self.selection_stats['status']='PIVOT_APPROACH_STALE'
                    return False
            if result['info'].get('closing_view',{}).get('arrival_pivot_checked'):
                from .closing_views import pivot_margin
                if not pivot_margin(self,*path[-2:]):
                    self.selection_stats['status']='CLOSING_PIVOT_LOST'
                    return False
            if not reserve(self,path):
                self.selection_stats['status']='ADAPTIVE_RESERVE_LOST'
                return False
        if self.camera_coverage is not None and lateral is None:
            # The controller may require more stopping distance than the first
            # short search primitive. Reject before committing a phantom goal.
            from copy import copy
            probe=copy(self.follower);probe.set_path(path)
            probe.command(self.pose,self.valid,cruise_ok=lambda pose:False)
            if probe.reason!='tracking':
                self.selection_stats['status']='FIRST_COMMAND_BLOCKED'
                self.failed.append((*path[-1],self.now));self.failed=self.failed[-48:]
                self._handoff_counts['blocked']+=1
                return False
        refuge_index=2 if (result['info'].get('departure_refuge') is not None
                           and not result['info'].get('straight_refuge')) else None
        self.follower.set_path(path,refuge_index=refuge_index)
        if result['info'].get('search_space')=='observed_lane_view':
            self.last_lane_view=self.now
        if lateral is not None:
            self.last_lateral=self.now
            self.corners.slow_since=None
        self.goal=np.array(path[-1]);self.goal_since=self.now
        self._route_epoch+=1
        if result['info'].get('residual_view'):
            self.last_residual=self.now
            from .glide import start_count
            start_count(self,result['info']['residual_view'],end_index=2)
        if result['info'].get('side_observation'):
            self.last_side_look=self.last_interior=self.now
            self.side_looks+=1
            from .glide import start_count
            start_count(self,result["info"]["side_observation"])
        self._prefetched_result=None
        self.goal_timeout=self._path_timeout(path);self.last_plan_info=result['info']
        self._probe_streak=self._probe_streak+1 if self.last_plan_info.get('probe_action') else 0
        if self.last_plan_info.get('search_space')=='interior_camera_gap':self.last_interior=self.now
        if self.last_plan_info.get('search_space')=='home_inspection':self.last_home_inspection=self.now
        self.goal_log.append(dict(time=self.now,goal=self.goal.tolist(),predicted_gain=result['gain'],
            search=self.last_plan_info,worker_wall_s=result['wall_s'],snapshot_revision=result['map_revision']))
        return True

    def _consume_prefetch(self):
        result=self._prefetched_result;self._prefetched_result=None
        if result is None:return False
        if self.manual or result.get('epoch',self._route_epoch)!=self._route_epoch:return False
        old=np.asarray(result['pose']);goal=result.get('goal')
        drift=float(np.linalg.norm(old[:2]-self.pose[:2]))
        if result.get('prefetch_anchor') is not None:
            # The remaining tracking offset is below the arrival tolerance.
            # Preserve the already swept route, especially a committed portal
            # exit: never replace it with an unrelated endpoint-only route.
            if drift>.18 or abs(wrap(old[2]-self.pose[2]))>.15:
                self._record_selection(result,False,'PREFETCH_DRIFT')
                return False
        elif goal is not None and (drift>.10 or abs(wrap(old[2]-self.pose[2]))>.15):
            # Reuse the prefetch's selected endpoint, not its stale path. A short
            # current-pose connector is still fully checked on the latest map.
            clear=ndi.distance_transform_edt(~self.grid['obstacle'])*self.map.resolution
            path,info=route_with_start_connectors(self.map,self.grid,self.pose,tuple(goal),clear,
                self.valid,None if self.start_region is None else self.start_region.support,
                allow_reverse=self.follower.allow_reverse,
                max_wall_s=float(self.cfg.get('prefetch_reconnect_wall_s',.5)))
            path=reserved_approach(self,path,info)
            if path:
                result=dict(result,path=path,pose=self.pose.tolist(),info=dict(info,
                    prefetch_reconnect=True,original_snapshot_pose=old.tolist()))
            else:
                return False
        accepted=self._apply_selection_result(result)
        self._handoff_counts['accepted' if accepted else 'discarded']+=1
        return accepted

    def _maybe_prefetch(self):
        if self.last_plan_info.get('lateral'):return
        if not self.cfg.get('prefetch_next_view',False) or self.goal is None or self._selector is None:return
        if self._selector.pending or self._prefetched_result is not None or self.manual or self.fault:return
        if self.follower.reason!='tracking' or self.now-self._prefetch_started<.8:return
        if (self.last_plan_info.get('search_space')=='initial_camera_view'
                or (self.last_plan_info.get('branch_comparison') and self.last_plan_info.get('residual_view'))):
            return  # Acquire the new bearing before selecting a translation.
        # Trigger by remaining *route* distance; an intermediate bend may be
        # very close in XY even when several metres remain around an obstacle.
        rest=[self.pose]+self.follower.path[self.follower.index:]
        remaining=sum(math.hypot(b[0]-a[0],b[1]-a[1]) for a,b in zip(rest,rest[1:]))
        if (self.cfg.get('local_navigation') and self.cfg.get('camera_route')=='adaptive'
                and self.follower.index==len(self.follower.path)-1 and self.follower.index>0
                and math.dist(rest[-1][:2],self.follower.path[-2][:2])<1.e-7):
            # The last primitive is a camera pivot. XY remaining can be zero
            # throughout a 10 s turn. Use new lidar and camera observations
            # from the turn before predicting the exit. This never stops or
            # slows an active turn, or delays a straight-to-arc preview.
            seconds=abs(wrap(rest[-1][2]-self.pose[2]))/self.cfg['yaw_speed_rps']
            if seconds>2.5:
                return
        threshold=self._prefetch_distance
        if self.cfg.get('body_envelope')=='general_fast':
            # At initial crawl, a 2m preview can predate the first useful
            # approach scan. Schedule by time to arrival, not just distance.
            threshold=min(threshold,max(1.25,4.2*abs(float(self.last_command[0]))))
        if self.cfg.get('camera_route') in ('glide','adaptive'):
            if self._approaching_gap():
                threshold=max(threshold,2.65)
            elif aisle.approaching_wall(self):
                # Allow a complete new sweep and the original braking reserve
                # before the first possible fillet entry on the final leg.
                threshold=max(threshold,1.90)
            elif (self.last_plan_info.get('side_observation') and self.side_looks==1
                    and self.follower.index==len(self.follower.path)-1):
                # Do not let a single fast command immediately after a side
                # scan trigger a preview from the old viewing position.
                threshold=min(threshold,1.25)
            elif len(self.goal_log)==1 and math.dist(self.start[:2],self.pose[:2])<.30:
                # Request the first extension after a measured baseline.
                # Never hold up a short first goal or delay motion.
                threshold=min(threshold,1.05)
        if remaining<=threshold:
            self._handoff_counts['submitted']+=1
            self._request_selection(prefetch=True)

    def invalidate_route(self):
        self._clear_active_path()
        self.recovery_plan=None
        self.last_plan=-float('inf')

    def close(self):
        if self._selector is not None:self._selector.close();self._selector=None

    def _clear_active_path(self):
        self._route_epoch+=1;self._prefetched_result=None
        self._repair_goal=None
        self.goal=None
        if self.corners is not None:self.corners.reset()
        self.follower.set_path([])
        self.follower.reason='idle'

    def _select_probe(self):
        if self.coverage_metric=='view_3d' and self._probe_streak>=int(self.cfg.get('max_probe_streak',3)):
            return None
        actions=('forward','turn','reverse') if self.follower.allow_reverse else ('forward','turn')
        for action in actions:
            if action=='turn':
                targets=[]
                for delta in (math.pi/4,-math.pi/4):
                    target=self.pose.copy();target[2]=wrap(target[2]+delta);targets.append(target)
                targets.sort(key=lambda p:self._candidate_gain(p[:2],p[2]),reverse=True)
            else:
                sign=1 if action=='forward' else -1;targets=[]
                for distance in (.30,.18,.10):
                    target=self.pose.copy();target[:2]+=sign*distance*np.array([math.cos(target[2]),math.sin(target[2])])
                    targets.append(target)
            for target in targets:
                if (action=='turn' and self.cfg.get('local_navigation')
                        and self.cfg.get('camera_route')=='adaptive'
                        and abs(wrap(target[2]-self.pose[2]))/self.cfg['yaw_speed_rps']>aisle.budget_left(self)):
                    continue
                if (action=='turn' and self.cfg.get('camera_route') in ('glide','adaptive') and any(
                        self.now-t<30. and math.hypot(target[0]-x,target[1]-y)<.25
                        and abs(wrap(target[2]-yaw))<.18 for t,x,y,yaw in self.history[-320:])):
                    continue
                predicted=self._candidate_gain(target[:2],target[2])
                if self.coverage_metric=='view_3d' and predicted<self.cfg.get('candidate_min_view_gain_m3',.005):continue
                if self.cfg.get('corridor_sweeps',False) and action!='turn':
                    cell=self.map.world_to_grid(target[:2])
                    if not self.map._valid(cell) or self.grid['overhead'][tuple(cell)]:continue
                if not self.valid(self.pose,target):continue
                if self.cfg.get('global_home_field') and action!='turn':
                    from .home_field import pivot_safe
                    if not pivot_safe(self,target):continue
                info=dict(reason='clear',search_space='verified_probe',probe_action=action)
                path=[tuple(self.pose),tuple(target)]
                if action!='turn':
                    path=reserved_approach(self,path,info)
                    if not path:continue
                self.follower.set_path(path)
                self.goal=target;self.goal_since=self.now;self.goal_timeout=self._path_timeout(self.follower.path)
                self.last_plan_info=info
                self.selection_stats['status']='SELECTED_PROBE'
                self._probe_streak+=1
                self.goal_log.append(dict(time=self.now,goal=target.tolist(),predicted_gain=predicted,fallback=action))
                return predicted if self.coverage_metric=='view_3d' else .1
        return None

    def _deep_observation_path(self,goal):
        if self.cfg.get('camera_route') in ('flow','glide','adaptive') and getattr(self,'_prefetch_anchor',None) is not None:
            # A slow lattice search can outlive both the turn and the goal
            # timeout. Keep the full recovery search for the measured pose.
            return [],{'reason':'defer_deep_search_to_arrival'}
        if (not self.cfg.get('deep_observation_search',False)
                or getattr(self,'_deep_attempted_this_selection',False)
                or self.now-self._last_substantial_view_gain<float(self.cfg.get('deep_search_stall_s',10.))):
            return [],{'reason':'deep_search_not_due'}
        seconds=float(self.cfg.get('deep_search_wall_s',30.))
        if getattr(self,'_bounded_survey',False):
            seconds=min(seconds,self._fallback_deadline-time.perf_counter())
            if seconds<=0.:
                return [],{'reason':'defer_deep_search_budget'}
        self._deep_attempted_this_selection=True
        began=time.perf_counter()
        path,info=astar(self.pose,goal,self.valid,allow_reverse=self.follower.allow_reverse,
            resolution=float(self.cfg.get('deep_search_resolution_m',.10)),
            max_expansions=int(self.cfg.get('deep_search_expansions',5000)),
            max_seconds=seconds,
            tolerance=float(self.cfg.get('deep_goal_tolerance_m',.12)))
        self.selection_stats['deep_wall_s']=time.perf_counter()-began
        info=dict(info,deep_budget_recovery=True,requested_goal=list(goal),
                  original_short_search_budget_s=self.cfg.get('astar_wall_time_s',.30))
        if path:
            path=reserved_approach(self,path,info)
            if not path:info['reason']='unverified_approach_reserve'
        if path:
            info['actual_goal']=list(path[-1])
            info['goal_position_error_m']=float(np.linalg.norm(np.asarray(path[-1][:2])-goal[:2]))
        return path,info

    def _preview_returns_to_committed_leg(self,pos):
        if getattr(self,'_prefetch_anchor',None) is None:return False
        path=self.follower.path
        anchor=np.asarray(self._prefetch_anchor)[:2]
        previous=None
        for point in reversed(path[:-1]):
            if np.linalg.norm(np.asarray(point[:2])-anchor)>.05:
                previous=np.asarray(point[:2]);break
        if previous is None:return False
        direction=anchor-previous;length=np.linalg.norm(direction);direction/=length
        delta=np.asarray(pos)-anchor
        along=float(delta@direction)
        sideways=float(np.linalg.norm(delta-along*direction))
        # This is a route-choice exclusion only, not map free/hit evidence.
        return bool(-length-.15<along<-.15 and sideways<.48)

    def _select_unvisited_view_pose(self,positions,clear):
        """Visit an unvisited VERIFIED safe pose when information prediction stalls.

        A coarse volume bin being seen does not imply every floor return or
        external surface was repeat-observed. This explicit pose-audit action
        earns NO fabricated predicted information and never marks coverage.
        """
        if not len(positions):return False
        trail=np.asarray(self.history)[:,1:3] if self.history else self.pose[None,:2]
        novelty=np.array([np.linalg.norm(trail-pos,axis=1).min() for pos in positions])
        distance=np.linalg.norm(positions-self.pose[:2],axis=1)
        pose_score=np.minimum(novelty,1.5)/(1.+distance)
        if self.cfg.get('prefer_turn_clearance',False):
            ids=self.map.world_to_grid(positions)
            margin=clear[ids[:,0],ids[:,1]]-float(min(self.map.half_extents))
            turn_band=max(.01,.60-float(min(self.map.half_extents)))
            pose_score*=.25+.75*np.clip(margin/turn_band,0.,1.)
        order=np.argsort(-pose_score)
        order=order[novelty[order]>=self.cfg.get('view_pose_novelty_m',.55)]
        if not len(order):return False
        offset=self._patrol_cursor%len(order);order=np.r_[order[offset:],order[:offset]]
        deadline=time.perf_counter()+float(self.cfg.get('patrol_selection_wall_s',8.))
        if getattr(self,'_bounded_survey',False):
            deadline=min(deadline,self._fallback_deadline)
        checked=0;deep_goal=None
        for index in order[:20]:
            if time.perf_counter()>deadline:break
            checked+=1
            self._patrol_cursor=(offset+checked)%len(order)
            self.selection_stats['patrol_checked']=checked
            if novelty[index]<self.cfg.get('view_pose_novelty_m',.55):continue
            pos=positions[index]
            if self._preview_returns_to_committed_leg(pos):continue
            bearing=math.atan2(pos[1]-self.pose[1],pos[0]-self.pose[0])
            if not any(self.valid((*pos,a),(*pos,a)) for a in (self.pose[2],bearing,wrap(bearing+math.pi))):continue
            path,info=route_with_start_connectors(self.map,self.grid,self.pose,(*pos,None),clear,
                self.valid,None if self.start_region is None else self.start_region.support,
                allow_reverse=self.follower.allow_reverse,
                max_wall_s=min(float(self.cfg.get('guide_connector_wall_s',4.)),max(.01,deadline-time.perf_counter())))
            path=reserved_approach(self,path,info)
            if not path:
                if deep_goal is None:deep_goal=(*pos,None)
                continue
            info=dict(info,purpose='observe_from_unvisited_safe_pose',predicted_information_m3=0.)
            self.last_plan_info=info;self.follower.set_path(path)
            self.goal=np.asarray(path[-1]);self.goal_since=self.now;self.goal_timeout=self._path_timeout(path)
            self.selection_stats.update(status='SELECTED_VIEW_POSE_AUDIT',pose_novelty_m=float(novelty[index]),
                                        searched_all=False)
            self.goal_log.append(dict(time=self.now,goal=self.goal.tolist(),predicted_gain=0.,search=info))
            return True
        if deep_goal is not None:
            path,info=self._deep_observation_path(deep_goal)
            self.selection_stats['deep_patrol_reason']=info['reason']
            if path:
                self.last_plan_info=dict(info,purpose='observe_from_unvisited_safe_pose',predicted_information_m3=0.)
                self.follower.set_path(path);self.goal=np.asarray(path[-1]);self.goal_since=self.now
                self.goal_timeout=self._path_timeout(path)
                self.selection_stats.update(status='SELECTED_DEEP_VIEW_POSE_AUDIT',searched_all=False)
                self.goal_log.append(dict(time=self.now,goal=self.goal.tolist(),predicted_gain=0.,search=self.last_plan_info))
                return True
        return False

    def _select(self):
        self._next_view_page=None
        self._fallback_started=None
        self._selection_started=time.perf_counter()
        try:
            return self._select_inner()
        finally:
            if self._fallback_started is not None:
                self.selection_stats['fallback_wall_s']=time.perf_counter()-self._fallback_started

    def _select_inner(self):
        after_forward=self.last_plan_info.get('probe_action')=='forward'
        self._deep_attempted_this_selection=False
        self.selection_stats=dict(status='SEARCHING',sampled_positions=0,headings=0,gain_pass=0,
            endpoint_checked=0,endpoint_valid=0,astar_attempted=0,search_budget=0,
            searched_all=False,rejections={})
        stats=self.selection_stats
        if not self.valid(self.pose,self.pose):
            stats['status']='CURRENT_MAP_CONFLICT'
            stats['current_check']=getattr(self,'last_rejection',None)
            self._clear_active_path()
            return 0.
        # First seed candidates from observed/support evidence. A full SE(2) swept search still decides reachability.
        grid=self.grid
        supported=grid['supported'] if self.start_region is None else grid['supported']|self.start_region.support
        eligible=supported & ~grid['obstacle']
        clear=ndi.distance_transform_edt(~grid['obstacle'])*self.map.resolution
        if self.cfg.get('global_home_field'):
            from .home_field import HomeField
            self._home_field=HomeField(self,clear,supported)
            self._home_cost=self._home_field.estimate(self.pose[:2])
            stats['estimated_home_m']=self._home_cost
        if self.cfg.get('corridor_sweeps',False):
            proposal=None
            tried_bypass=False
            if self.cfg.get('prefer_observed_overhead_corridors',False) and grid['overhead'].any():
                proposal=choose_portal(self,clear)
            if proposal is None and self.cfg.get('row_sweeps'):
                from .row_route import propose as row_pass
                proposal=row_pass(self,clear)
            if proposal is None and self.cfg.get('camera_route')=='adaptive':
                from .adaptive_route import initial_view,propose as adaptive_pass
                from .closing_views import closing_view
                proposal=(aisle.inspect_home(self) or closing_view(self)
                          or aisle.finishing_view(self) or adaptive_pass(self,clear))
                from .branch_views import compare as compare_branch
                proposal=initial_view(self,compare_branch(self,proposal))
                if self.cfg.get('lateral_observation'):
                    from .lateral import offer as lateral_offer
                    proposal=lateral_offer(self,proposal)
                if (proposal is None and self.cfg.get('local_navigation')
                        and self.boundary_trusted and aisle.budget_left(self)>35.):
                    # Try a two-segment continuation before reversing to scan.
                    # Enforce a measured braking tail and a way back as well.
                    from .visual_route import bypass
                    tried_bypass=True
                    alternative=bypass(self,clear)
                    if alternative and alternative[1]>0 and alternative[2].get('fallback_reserve'):
                        proposal=alternative
                        proposal[2]['local_bypass']=True
                if (proposal is None and self.boundary_trusted and self.cfg.get('local_navigation')
                        and 'linked_views' not in stats):
                    from .closing_views import linked_view
                    proposal=linked_view(self)
                if proposal is None and self.boundary_trusted:
                    from .residual_views import face_home,offer
                    proposal=face_home(self) or offer(self,'no_fresh_leg')
                    if self.cfg.get('local_navigation'):
                        from .adaptive_route import observation_exit,move_pivot,revisit_exit
                        proposal=observation_exit(self,clear,proposal)
                        proposal=move_pivot(self,clear,proposal)
                        proposal=revisit_exit(self,proposal)
            if proposal is None and aisle.enabled(self) and self.cfg.get('camera_route')!='adaptive':
                proposal=aisle.paired_view(self,clear) or aisle.inspect_home(self)
                if proposal is None and self.cfg.get('camera_route')=='glide':
                    from .residual_views import face_home,waiting
                    proposal=face_home(self) or waiting(self)
                proposal=proposal or aisle.finishing_view(self)
            if proposal is None and self.cfg.get('camera_route')=='glide':
                from .glide import home_lane
                proposal=home_lane(self,clear)
            rolling=self.cfg.get('camera_route') and self.boundary_trusted
            # When the sensed room is still sparse, first expand the map
            # along fresh corridors. This scheduling heuristic cannot end
            # exploration, certify a target or grant motion.
            expanding=bool(rolling and (self.geometry_diagnostic or {}).get('fraction',0.)<.85)
            adaptive=self.cfg.get('camera_route')=='adaptive'
            if (expanding or aisle.enabled(self)) and proposal is None and not adaptive:
                proposal=choose_sweep(self,clear)
            if proposal is None and self.cfg.get('camera_route') in ('flow','glide') and self.boundary_trusted:
                proposal=choose_sweep(self,clear,refine=True) or aisle.earlier_bend(self,clear)
            if (proposal is None and self.cfg.get('camera_route')=='glide' and self.boundary_trusted
                    and aisle.budget_left(self)>32.):
                from .visual_route import bypass
                proposal=bypass(self,clear)
            if proposal and self.cfg.get('camera_route')=='glide' and not proposal[2].get('row_pass'):
                from .glide import extend_frontier,shallow_entry
                proposal=shallow_entry(self,proposal) or extend_frontier(self,proposal,clear) or proposal
            if (aisle.enabled(self) and not adaptive and proposal and not expanding and self.boundary_trusted
                    and not any(proposal[2].get(k) for k in ('survey_exit','survey_followup','earlier_bend_m','row_pass'))
                    and self.now-self.last_interior>28. and self.now-self.began>70.
                    and proposal[2].get('search_space')=='forward_corridor'):
                # At a bend, a side view in the direction of the next aisle
                # can serve as part of the turn. For a short straight extension,
                # an alternative direction needs a verified fresh exit.
                turn=wrap(proposal[2]['travel_yaw']-self.pose[2])
                if abs(turn)>.9 or (abs(turn)<.15 and proposal[2].get('length_m',0.)<2.6):
                    from .roof_views import propose
                    view=propose(self)
                    if view:
                        side=wrap(view[0][-1][2]-self.pose[2])
                        if (side*turn>0 and abs(side)<=abs(turn)+.06) or aisle.fresh_exit(self,view[0][-1]):
                            proposal=view
                        else:
                            self.selection_stats['status']='SELECTED_SWEEP'
            if (self.cfg.get('camera_route') in ('roof','lanes','flow','glide','adaptive') and self.boundary_trusted and not expanding
                    and proposal is None and self.now-self.last_interior>28.):
                from .roof_views import propose
                proposal=propose(self)
            if proposal is None and self.cfg.get('inspect_interior') and self.now-self.last_interior>28.:
                if self.cfg.get('camera_component_inspection'):
                    from .gap_views import inspection
                else:
                    from .interior import inspection
                proposal=inspection(self,clear)
            if proposal is None and not expanding and not aisle.enabled(self):proposal=choose_sweep(self,clear)
            if proposal is None and rolling and not tried_bypass:
                from .visual_route import bypass
                proposal=bypass(self,clear)
            if proposal is not None and self.cfg.get('camera_route') in ('glide','adaptive'):
                from .residual_views import costly_departure,offer
                if costly_departure(self,proposal[0],proposal[2]):
                    proposal=offer(self,'outward_leg')
            if proposal is not None:
                if self.cfg.get('camera_route')=='glide' and not proposal[2].get('row_pass'):
                    from .glide import closed_detour,gap_branch,reserve_bend,side_look,watch_junction
                    from .residual_views import before_revisit
                    proposal=(closed_detour(self,proposal,clear) or watch_junction(self,proposal)
                              or gap_branch(self,proposal,clear)
                              or side_look(self,reserve_bend(self,proposal,clear),clear))
                    proposal=before_revisit(self,proposal) or proposal
                path,gain,info=proposal
                self.follower.set_path(path);self.goal=np.array(path[-1]);self.goal_since=self.now
                self.goal_timeout=self._path_timeout(path);self.last_plan_info=info
                if info.get('search_space')=='interior_camera_gap':self.last_interior=self.now
                self.goal_log.append(dict(time=self.now,goal=self.goal.tolist(),predicted_gain=gain,search=info))
                return gain
        from . import view_queue
        self._bounded_survey=view_queue.enabled(self)
        self._fallback_started=time.perf_counter()
        stats['primary_wall_s']=self._fallback_started-self._selection_started
        # Slice the long recovery and audit work across fresh snapshots.
        # No deadline converts an incomplete search into an empty room.
        self._fallback_deadline=self._fallback_started+2.
        # A circular prefilter must not discard an otherwise valid narrow,
        # heading-constrained passage before the full 3-D checker sees it.
        eligible &= clear>float(min(self.map.half_extents))
        if self.cfg.get('home_shortcuts'):
            # A reachable camera pose can strand a forward-only quadruped.
            # Reserve space at each inspection stop for a later return turn.
            eligible &= clear>self.map.radius+.12
        if self.cfg.get('corridor_sweeps',False):
            # Never select a terminus halfway under a desk. Crossing is a single
            # complete edge with a checked exit, not a sequence of roof targets.
            eligible &= ~grid['overhead']
        yy,xx=np.indices(eligible.shape)
        spacing=max(1,int(round(.4/self.map.resolution)))
        coarse=(yy%spacing==0)&(xx%spacing==0)
        # Keep medial-ridge samples too: a coarse fixed lattice can miss the
        # centreline of an open .5m corridor entirely.
        ridge=clear>=ndi.maximum_filter(clear,size=3)-1e-9
        medial=ridge & ((yy%spacing==0)|(xx%spacing==0))
        eligible &= coarse|medial
        cells=np.argwhere(eligible)
        xy=self.map.grid_to_world(cells)
        dist=np.linalg.norm(xy-self.pose[:2],axis=1)
        keep=(dist>.45)&(dist<3.5)
        patrol_keep=dist>.45
        if len(cells):patrol_keep &= self.task()[cells[:,0],cells[:,1]]
        patrol_xy=xy[patrol_keep]
        xy=xy[keep]
        stats['sampled_positions']=int(len(xy))
        candidates=[]
        page=None
        if self._bounded_survey:
            saved=getattr(self,'_view_page',None)
            if saved and saved.current(self):
                candidates=view_queue.remaining(self,saved,xy)
            page=saved if candidates else view_queue.Page.start(self)
            stats.update(queue_resumed=len(candidates),attempts=[])
        resumed=bool(candidates)
        threshold=(self.cfg.get('candidate_min_view_gain_m3',.005) if self.coverage_metric=='view_3d'
                   else self.cfg['candidate_min_gain_m2'])
        trail=np.asarray([p[1:3] for p in self.history if self.now-30<p[0]<self.now-1.])
        memory=None
        if self.cfg.get('penalize_retrace') and len(self.history)>15:
            from scipy.spatial import cKDTree
            memory=cKDTree(np.asarray(self.history[:-10:3])[:,1:3])
        for pos in (() if resumed else xy):
            if self._preview_returns_to_committed_leg(pos):
                stats['rejections']['committed_leg_return']=stats['rejections'].get('committed_leg_return',0)+1
                continue
            bearing=math.atan2(pos[1]-self.pose[1],pos[0]-self.pose[0])
            # Couple predicted information to the heading that will actually be
            # requested at the observation pose, including a reverse-facing view.
            headings={wrap(round((bearing+a)/(math.pi/4))*(math.pi/4)) for a in (0.,math.pi)}
            headings.update((float(self.pose[2]),wrap(float(self.pose[2])+math.pi)))
            if not self.follower.allow_reverse:
                headings={bearing,wrap(round(bearing/(math.pi/4))*(math.pi/4))}
                if abs(wrap(bearing-self.pose[2]))<.4:headings.add(float(self.pose[2]))
            overlap=0. if not len(trail) else math.exp(-float(np.min(np.sum((trail-pos)**2,axis=1)))/.16)
            repeat=0.
            if memory is not None:
                samples=np.linspace(self.pose[:2],pos,12)[2:]
                repeat=float(np.mean(memory.query(samples)[0]<.42))
            for angle in sorted(headings):
                stats['headings']+=1
                if any(len(f)==4 and np.linalg.norm(pos-np.asarray(f[:2]))<.25
                       and abs(wrap(angle-f[2]))<.20 and self.now-f[3]<8. for f in self.failed):
                    stats['rejections']['goal_cooldown']=stats['rejections'].get('goal_cooldown',0)+1
                    continue
                if self._bounded_survey and not view_queue.possible(self,pos,angle):
                    continue
                gain=self._candidate_gain(pos,angle)
                if gain<threshold:continue
                # Rank by achievable information per estimated execution time.
                # A 180-degree observation turn at .2rad/s costs ~16s, not the
                # old token .47m penalty which made gratuitous turns attractive.
                travel=np.linalg.norm(pos-self.pose[:2])/max(.05,min(.25,self.cfg['speed_mps']))
                if not self.follower.allow_reverse:
                    turn=(abs(wrap(bearing-self.pose[2]))+abs(wrap(angle-bearing)))/self.cfg['yaw_speed_rps']
                else:turn=abs(wrap(angle-self.pose[2]))/max(.1,self.cfg['yaw_speed_rps'])
                if self.cfg.get('home_shortcuts'):
                    outward=max(0.,math.dist(pos,self.start[:2])-math.dist(self.pose[:2],self.start[:2]))
                    if self.cfg.get('global_home_field'):
                        outward=max(0.,self._home_field.estimate(pos)-self._home_cost)
                    travel+=outward/min(.25,self.cfg['speed_mps'])
                score=gain*(1.-.65*overlap)*(1.-.85*repeat)/(2.+travel+turn)
                if self.cfg.get('global_home_field') and len(trail) and abs(wrap(bearing-self.pose[2]))>2.45:
                    if np.min(np.linalg.norm(trail-pos,axis=1))<.45:score*=.12
                cell=self.map.world_to_grid(pos)
                if (self.cfg.get('prefer_observed_overhead_corridors',False)
                        and bool(grid['overhead'][tuple(cell)]) and bool(grid['supported'][tuple(cell)])):
                    score*=float(self.cfg.get('overhead_corridor_score',1.35))
                if self.cfg.get('prefer_turn_clearance',False):
                    margin=float(clear[tuple(cell)])-float(min(self.map.half_extents))
                    turn_band=max(.01,.60-float(min(self.map.half_extents)))
                    room=float(np.clip(margin/turn_band,0.,1.))
                    score*=.20+.80*room
                candidates.append((score,gain,pos,angle))
        candidates.sort(key=lambda a:a[0],reverse=True)
        stats['gain_pass']=0 if resumed else len(candidates)
        stats['ranking_wall_s']=time.perf_counter()-self._fallback_started
        count=len(candidates)
        offset=self._candidate_cursor%count if count and page is None else 0
        ordered=candidates[offset:]+candidates[:offset]
        checked=0;deep_targets=[]
        endpoint_budget=int(self.cfg.get('candidate_endpoint_budget',240))
        search_budget=int(self.cfg.get('candidate_search_budget',10))
        for _,gain,pos,angle in ordered:
            if checked>=endpoint_budget or stats['astar_attempted']>=search_budget:break
            checked+=1;stats['endpoint_checked']+=1
            if resumed:
                stats['headings']+=1
                gain=self._candidate_gain(pos,angle)
                if gain<threshold:
                    continue
                stats['gain_pass']+=1
            # Invalid high-rank endpoints do not consume the A* search budget.
            if not self.valid((*pos,angle),(*pos,angle)):
                reason=getattr(self,'last_rejection',{}).get('reason','invalid_endpoint')
                stats['rejections'][reason]=stats['rejections'].get(reason,0)+1
                continue
            stats['endpoint_valid']+=1;stats['astar_attempted']+=1
            path=[];info={}
            began=time.perf_counter()
            if self.cfg.get('grid_guidance',False):
                path,info=route_with_start_connectors(self.map,grid,self.pose,(*pos,angle),clear,
                    self.valid,None if self.start_region is None else self.start_region.support,
                    allow_reverse=self.follower.allow_reverse,
                    max_wall_s=float(self.cfg.get('guide_connector_wall_s',4.)))
                stats['guide_reason']=info['reason']
                stats['guide_radius_m']=info.get('guide_radius_m')
                stats['start_connector_m']=info.get('start_connector_m')
            if not path:
                path,info=astar(self.pose,(*pos,angle),self.valid,resolution=.15,allow_reverse=self.follower.allow_reverse,
                                max_expansions=int(self.cfg.get('astar_expansions',2500)),
                                max_seconds=float(self.cfg.get('astar_wall_time_s',.30)))
            if self._bounded_survey:
                stats['attempts'].append(dict(goal=[*pos,angle],wall_s=time.perf_counter()-began,
                    reason=info['reason'],expanded=info.get('expanded')))
            self.last_plan_info=info
            if path and aisle.enabled(self):
                if not aisle.open_leg(self,path):
                    continue
                d,overlap,yaw,counter=aisle.path_stats(path,aisle.trail(self))
                if overlap>1. and d/.24+yaw/.2+overlap/.2+8.>aisle.budget_left(self):
                    continue
            if path:
                path=reserved_approach(self,path,info)
                if not path:continue
                self._candidate_cursor=0;stats['status']='SELECTED'
                if self.cfg.get('camera_route') in ('glide','adaptive'):
                    from .residual_views import before_revisit
                    path,gain,info=before_revisit(self,(path,gain,info)) or (path,gain,info)
                    self.last_plan_info=info
                self.follower.set_path(path);self.goal=np.array(path[-1]);self.goal_since=self.now
                self.goal_timeout=self._path_timeout(path)
                self.goal_log.append(dict(time=self.now,goal=self.goal.tolist(),predicted_gain=gain,search=info))
                return gain
            reason=info['reason'];stats['rejections'][reason]=stats['rejections'].get(reason,0)+1
            if reason=='search_budget':stats['search_budget']+=1
            deep_targets.append((gain,(*pos,angle)))
            # A budget limit or common start problem is not evidence that a
            # particular (x,y,yaw) target is bad. Do not blacklist it here.
        if page is not None:
            self._next_view_page=page.after(ordered,checked)
            stats['queue_remaining']=len(self._next_view_page.pending) if self._next_view_page else 0
        stats['searched_all']=(not resumed and not any(k in stats['rejections'] for k in ('late_outward','time_lower_bound'))
                               and checked==count and stats['search_budget']==0
                               and not stats.get('reserve_rejections') and not stats.get('home_detours_filtered')
                               and not stats.get('home_link_rejections'))
        stats['status']='SAMPLED_EXHAUSTED' if stats['searched_all'] else 'SEARCH_INCOMPLETE'
        if count:self._candidate_cursor=(offset+checked)%count
        if self.cfg.get('prefer_quick_useful_probe',False):
            probe=self._select_probe()
            if probe is not None:return probe
        if self.cfg.get('camera_route') and self.boundary_trusted:
            # Try a measured-target turn before a potentially lengthy deep
            # search. Regular forward routes and point goals have priority.
            from .visual_route import inspect_turn
            proposal=inspect_turn(self,after_forward=after_forward)
            if proposal is not None:
                path,gain,info=proposal
                self.follower.set_path(path);self.goal=np.array(path[-1]);self.goal_since=self.now
                self.goal_timeout=self._path_timeout(path);self.last_plan_info=info
                self.goal_log.append(dict(time=self.now,goal=self.goal.tolist(),predicted_gain=gain,search=info))
                return gain
        if deep_targets:
            _,target=deep_targets[0]
            path,info=self._deep_observation_path(target)
            stats['deep_search_reason']=info['reason']
            if path:
                self.last_plan_info=info;self.follower.set_path(path);self.goal=np.asarray(path[-1]);self.goal_since=self.now
                self.goal_timeout=self._path_timeout(path)
                actual_gain=self._candidate_gain(self.goal[:2],self.goal[2])
                self._candidate_cursor=0
                stats.update(status='SELECTED_DEEP_SE2',searched_all=False)
                self.goal_log.append(dict(time=self.now,goal=self.goal.tolist(),predicted_gain=actual_gain,search=info))
                return actual_gain
        if (self.coverage_metric=='view_3d' and self.cfg.get('audit_unvisited_view_poses',False)
                and not (self.cfg.get('camera_route') in ('flow','glide','adaptive') and getattr(self,'_prefetch_anchor',None) is not None)
                and (not self._bounded_survey or time.perf_counter()<self._fallback_deadline)):
            began=time.perf_counter()
            if self._bounded_survey:
                patrol_xy=[p for p in patrol_xy if view_queue.possible(self,p)]
            found=self._select_unvisited_view_pose(patrol_xy,clear)
            stats['patrol_wall_s']=time.perf_counter()-began
            if found:
                return 0.
        if not self.cfg.get('prefer_quick_useful_probe',False):
            probe=self._select_probe()
            if probe is not None:return probe
        self._clear_active_path()
        return 0.

    def _current_health(self):
        if self.valid(self.pose,self.pose):
            self.current_conflict=None
            return True
        rejection=getattr(self,'last_rejection',{'reason':'invalid_current_pose','details':{}})
        cells=np.empty((0,3),int)
        if hasattr(self.map,'envelope_cells'):
            try:
                all_cells=self.map.envelope_cells(*self.pose,ground_z=self.map.ground_z)
                cells=all_cells[self.map.hits[tuple(all_cells.T)]>0]
            except ValueError:pass
        else:
            value=rejection.get('details',{}).get('voxel')
            if value is not None:cells=np.asarray([value],int)
        evidence=self.map.conflict_evidence(cells[:64]) if hasattr(self.map,'conflict_evidence') else []
        self.current_conflict=dict(pose=self.pose.tolist(),check=rejection,
            voxel_count=len(cells),voxels=cells[:64].tolist(),
            centers=self.map.grid_to_world(cells[:64]).tolist(),evidence=evidence)
        return False

    def _retreat_command(self,healthy):
        # Never mask a confirmed obstacle, and never send unguarded reverse
        # commands. The optional legacy halo manoeuvre has its own live gate.
        if not self.follower.allow_reverse:
            self.recovery_plan=None
            self.recovery_status={'phase':'holding','reason':'forward_only_conflict'}
            return (0.,0.,0.)
        if self.recovery_plan is None:
            if healthy or not self.cfg.get('front_margin_recovery',True):return None
            if self.now-self._last_recovery_try<1.:return (0.,0.,0.)
            self._last_recovery_try=self.now
            plan=plan_front_margin_retreat(self.map,self.pose,self.history,evidence=self.motion_evidence)
            if not plan:
                self.recovery_status={'phase':'waiting_or_refused','reason':plan.reason,'details':plan.diagnostics}
                return (0.,0.,0.)
            self.recovery_plan=plan;self._recovery_stop=self.motion_evidence
            self._recovery_history=np.asarray(self.history).copy();self._recovery_previous=None
            self._clear_active_path()
            self.recovery_events.append(dict(time=self.now,event='front_margin_retreat_planned',
                start=plan.start,goal=plan.goal,source_voxels=plan.source_voxels,
                evidence=asdict(self.motion_evidence)))
        plan=self.recovery_plan
        current_evidence=self.motion_evidence
        if current_evidence is None or not current_evidence.no_contact_confirmed:
            self.recovery_status={'phase':'holding','reason':'fresh_no_contact_observation_missing'}
            return (0.,0.,0.)
        if np.linalg.norm(self.pose[:2]-np.asarray(plan.goal)[:2])<.025 and healthy:
            self.recovery_events.append(dict(time=self.now,event='front_margin_retreat_finished',pose=self.pose.tolist()))
            self.recovery_plan=None;self._recovery_previous=None
            self.reobserve_until=self.now+1.5
            self.recovery_status={'phase':'observing','reason':'collecting_new_real_rays'}
            return (0.,0.,0.)
        previous=self._recovery_previous
        check=validate_front_margin_retreat(self.map,self.pose,plan.goal,plan.source_voxels,
            self._recovery_history,evidence=self._recovery_stop,start_pose=plan.start,
            previous_voxels=None if previous is None else previous.overlap_voxels,
            previous_penetration=None if previous is None else previous.penetration_m,
            current_velocity=current_evidence.velocity_body)
        if not check:
            self.recovery_events.append(dict(time=self.now,event='front_margin_retreat_stopped',reason=check.reason))
            self.recovery_status={'phase':'stopped','reason':check.reason,'details':check.diagnostics}
            self.recovery_plan=None
            return (0.,0.,0.)
        self._recovery_previous=check
        self.recovery_status={'phase':'retreating','reason':check.reason,'goal':plan.goal}
        self.navigation_hold='front_margin_retreat'
        return (plan.speed_mps,0.,0.)

    def _approaching_gap(self):
        if not self.cfg.get('row_sweeps'):return False
        from .row_route import approaching_gap
        return approaching_gap(self)

    def _open_straight(self,pose):
        # Cruise is a positive opt-in: a clear forward stopping buffer and
        # lateral headroom, no low roof, no missing ground. The full fine
        # sweep is checked separately even when this inexpensive screen passes.
        if self.last_plan_info.get('portal') is not None:return False
        # The measured escape to a turning refuge is proved at approach
        # speed only. Keep it at that speed throughout the departure guard.
        # The live follower and motion guard still validate every command.
        if (self.cfg.get('local_navigation') and self.start_region is not None
                and self.last_plan_info.get('departure_refuge') is not None
                and self.max_displacement<=self.start_region.radius+self.map.radius):
            return False
        if self._selector is not None and self._selector.pending and self._selection_mode=='prefetch':
            if aisle.approaching_wall(self) or (self._approaching_gap()
                    and math.dist(pose[:2],self.goal[:2])<1.85):
                return False
        x,y,yaw=pose;c,s=math.cos(yaw),math.sin(yaw)
        p=np.array([[x-.04*c,y-.04*s],[x+.36*c,y+.36*s]])
        indices=self.map.world_to_grid(p)
        extra=int(math.ceil((self.map.half_extents[1]+.16)/self.map.resolution))
        lo=indices.min(0)-extra;hi=indices.max(0)+extra+1
        if (lo<0).any() or (hi>self.map.shape[:2]).any():return False
        area=tuple(slice(i,j) for i,j in zip(lo,hi))
        occupied=self.grid['obstacle'][area]|self.grid['overhead'][area]
        if occupied.any():
            # Exact cell projections avoid rounding the speed-only guard up
            # to an entire extra grid row. Keep all physical safety margins.
            delta=self.map.grid_to_world(np.argwhere(occupied)+lo)-[x,y]
            extent=.5*self.map.resolution*(abs(c)+abs(s))
            lateral=np.abs(delta@[-s,c]);along=delta@[c,s]
            if ((lateral<=self.map.half_extents[1]+.16+extent)&
                (along>=-.04-self.map.half_extents[1]-.16-extent)&
                (along<=.36+self.map.half_extents[1]+.16+extent)).any():return False
        # The start patch, by itself, is not evidence to accelerate.
        return bool(self.grid['supported'][tuple(indices.T)].all())

    @measured('tick_s')
    def tick(self,now):
        self.now=float(now)
        if self.grid is None or self.began is None:return (0.,0.,0.)
        if self.active_result is not None and self.active_result.state in ('COVERAGE_COMPLETE','PARTIAL_UNRESOLVED','ABORTED'):
            return (0.,0.,0.)
        gain=0.;recovery_command=None
        self.navigation_hold=None
        healthy=self._current_health()
        if healthy and self.recovery_plan is None and not self.manual and not self.fault:
            self._poll_selection()
            if self.goal is not None:self._maybe_prefetch()
        if self.manual:
            self.navigation_hold='manual_control'
        elif not healthy or self.recovery_plan is not None:
            self.navigation_hold='current_pose_map_conflict' if not healthy else 'front_margin_retreat'
            if not healthy:
                self._clear_active_path()
                self.selection_stats.update(status='CURRENT_MAP_CONFLICT',searched_all=False)
            recovery_command=self._retreat_command(healthy)
            if recovery_command is None:recovery_command=(0.,0.,0.)
        elif self.now<self.reobserve_until:
            self.navigation_hold='reobserve_before_repair' if self._repair_goal else 'reobserve_after_retreat'
            recovery_command=(0.,0.,0.)
        elif self.initial_scan_progress<self.initial_scan_target-.04:
            # With a tilted MID-360, a safe stationary panorama gains genuine
            # low-height observations in different azimuths. Measure actual
            # estimated yaw, not a timer pretending the turn was executed.
            self.navigation_hold='initial_sensor_panorama'
            target=self.pose.copy();target[2]=wrap(target[2]+self.cfg['yaw_speed_rps']*.65)
            if self.valid(self.pose,target):
                recovery_command=(0.,0.,self.cfg['yaw_speed_rps'])
                self._initial_scan_commanded=True
            else:
                self.navigation_hold='initial_panorama_swept_volume_unconfirmed'
                recovery_command=(0.,0.,0.)
        else:
            if self.cfg.get('local_navigation'):
                from .local_route import advance_survey,schedule
                if self.goal is not None and self.last_plan_info.get('measurement_cells'):
                    from .home_observation import unresolved,visible
                    cells=self.last_plan_info['measurement_cells']
                    if unresolved(self)!=cells or not visible(self,self.goal,cells):
                        self.last_plan_info['abandoned']=dict(time=self.now,reason='measurement_changed')
                        self._clear_active_path()
                if self.goal is not None:
                    advance_survey(self)
                if schedule(self):
                    self.navigation_hold='reobserve_before_repair'
                    recovery_command=(0.,0.,0.)
            failed=self.follower.reason in ('unsafe_swept_horizon','path_tracking_deviation','reverse_primitive_requires_replan')
            timed_goal=self.goal is not None and self.now-self.goal_since>self.goal_timeout
            if failed or timed_goal:
                if self.goal is not None:
                    self.failed.append((*self.goal,self.now))
                    self._handoff_counts['blocked']+=1
                    self._rejected_exits.append((self.now,*self.pose,*self.goal))
                    if self.cfg.get('camera_route') in ('glide','adaptive'):
                        self.last_plan_info['abandoned']=dict(time=self.now,
                            reason='goal_timeout' if timed_goal else self.follower.reason,
                            rejection=getattr(self,'last_control_rejection',None))
                    self._rejected_exits=self._rejected_exits[-24:]
                self._clear_active_path()
            if self.follower.reason=='arrived' and self.last_plan_info.get('lateral'):
                from .lateral import handoff
                handoff(self)
            if self.follower.reason=='arrived' and self._prefetched_result is not None:
                self._consume_prefetch()
            pending=self._selector is not None and self._selector.pending
            if (self.goal is None or self.follower.reason=='arrived') and not pending and not self.navigation_hold and self.now-self.last_plan>=.25:
                self.last_plan=self.now
                gain=self._request_selection()
        pending=bool(self._selector is not None and self._selector.pending)
        inactive=(self.goal is None or self.follower.reason in ('arrived','unsafe_swept_horizon','path_tracking_deviation','reverse_primitive_requires_replan','idle'))
        if not self.navigation_hold and inactive and (pending or self.selection_stats.get('status') in (
                'SEARCH_INCOMPLETE','SEARCH_PENDING','SEARCH_WORKER_ERROR','STALE_START_REPLAN')):
            self.navigation_hold='candidate_search_budget_pending'
        if (self.coverage_metric=='view_3d' and self.goal is not None
                and self.follower.reason not in ('arrived','unsafe_swept_horizon','path_tracking_deviation','reverse_primitive_requires_replan','idle')
                and not self.navigation_hold):
            # Information can be collected BEFORE arrival, making the remaining
            # predicted gain zero. A still-verified approach/terminal turn is
            # nevertheless an active task, not proof that no safe view exists.
            self.navigation_hold='executing_verified_view_approach'
        coverage_due=(self.active_result is None or self.active_result.state=='STABILIZING'
                      or self.now-self._coverage_last>=float(self.cfg.get('coverage_period_s',0.))
                      or self.now-self.began>=self.cfg['max_duration_s'] or self.fault)
        if self.camera_objective is None and coverage_due and self.goal is not None and self.follower.reason!='arrived':
            gain=max(gain,self._candidate_gain(self.goal[:2],self.goal[2]))
        # No inferred obstacle interiors: visible surfaces do not prove an entire column solid.
        solid=np.zeros(self.map.shape[:2],bool)
        unknown=~self.grid['known_free']
        unresolved=[]
        if not self.navigation_hold and self.goal is None and self.now-self.last_gain_time>self.cfg['no_progress_partial_s']:
            unresolved=[UnresolvedRegion('no_safe_sampled_viewpoint_for_remaining_unknown')]
        timed_out=self.now-self.began>=self.cfg['max_duration_s']
        time_limit=(self.camera_objective is not None and
                    self.now-self.began>=self.cfg.get('exploration_time_limit_s',math.inf))
        # Coverage/region geometry is reporting and termination work, not the
        # live motion safety loop. At a configured slower rate evaluate the
        # LATEST evidence; never reuse cached masks to authorize completion.
        period=float(self.cfg.get('coverage_period_s',0.))
        if self.active_result is not None and self.active_result.state=='STABILIZING':period=0.
        if (self.active_result is None or self.now-self._coverage_last>=period
                or timed_out or time_limit or self.fault):
            if self.camera_objective is None:
                self.result=self.coverage.check(self.task(),self.evidence.confirmed,solid,
                    boundary_trusted=self.boundary_trusted,now=self.now,
                    candidates=[Candidate(True,gain)] if gain else (),
                    unknown_masks={'collision_volume':unknown},unresolved=unresolved,
                    task_fixed=self.cfg.get('task_bounds') is not None,timed_out=timed_out,fault=self.fault,
                    navigation_hold=self.navigation_hold)
            if self.coverage_metric=='view_3d':
                self._refresh_geometry(gain,timed_out)
            if self.camera_objective is not None:
                reason='exploration_time_budget' if time_limit else 'exploration_budget' if timed_out else None
                self.camera_objective.update(self,self.now,reason)
            self._coverage_last=self.now
        if self.manual:self.last_reason='manual';self.last_command=np.zeros(3);return (0.,0.,0.)
        if self.active_result.state in ('COVERAGE_COMPLETE','PARTIAL_UNRESOLVED','ABORTED'):
            self.last_reason=str(self.active_result.state);self.last_command=np.zeros(3);return (0.,0.,0.)
        self._checking_control=True
        self.last_control_rejection=None
        try:
            if recovery_command is not None:cmd=recovery_command
            elif self.goal is None:cmd=(0.,0.,0.)
            elif self.last_plan_info.get('lateral'):
                from .lateral import command
                cmd=command(self)
            elif self.corners is not None:cmd=self.corners.command(self)
            else:
                cmd=self.follower.command(self.pose,self.valid,cruise_ok=self._open_straight)
                # No mandatory stop at a handoff: only a genuinely arrived
                # follower may take a fresh preview and evaluate its first action.
                if self.follower.reason=='arrived' and self._prefetched_result is not None:
                    if self._consume_prefetch():cmd=self.follower.command(self.pose,self.valid,cruise_ok=self._open_straight)
        finally:self._checking_control=False
        if getattr(self,"_turn_count",None) is not None:
            from .glide import end_count
            end_count(self)
        self.last_command=np.asarray(cmd)
        if any(cmd):self.last_active_motion=self.now
        self.last_reason=self.navigation_hold or (self.follower.reason if self.goal is not None else 'no_safe_sampled_viewpoint')
        return cmd

    def _refresh_geometry(self,gain=0.,timed_out=False):
        if self.camera_objective is not None:
            from .camera_objective import measured_geometry
            self.view_masks,self.geometry_diagnostic=measured_geometry(
                self.map,self.task(),self.camera_objective.band,self.view_coverage.factor)
            return
        task3d=self.task_volume()
        self.view_return_counts=self.map.raw_hit_history.copy()
        # Flat-floor return votes live in support_hits, not obstacle hits.
        # Include those real distinct-frame ground returns in view
        # accounting without turning the floor into a body obstacle.
        ground_index=int(self.map.world_to_grid([0.,0.,self.map.ground_z])[2])
        if 0<=ground_index<self.map.shape[2]:
            self.view_return_counts[:,:,ground_index]=np.maximum(
                self.view_return_counts[:,:,ground_index],self.map.support_hits)
        self.view_result=self.view_coverage.check(task3d,self.map.free_scan_counts,self.view_return_counts,
            now=self.now,boundary_trusted=self.boundary_trusted,
            candidates=[dict(reachable=True,gain_m3=gain)] if gain else (),
            navigation_hold=self.navigation_hold,timed_out=timed_out,fault=self.fault,
            occupied=self.map.hits>0,task_fixed=self.cfg.get('task_bounds') is not None)
        v=self.view_result
        if v.observed_volume_m3-self._last_substantial_view_volume>=.03:
            self._last_substantial_view_volume=v.observed_volume_m3
            self._last_substantial_view_gain=self.now
            if not self.cfg.get('global_home_field'):self._probe_streak=0
        self.view_masks=dict(task=v.task_mask,observed=v.observed_mask,inferred=v.inferred_mask,unknown=v.unknown_mask)

    def report(self):
        result=None if self.result is None else asdict(self.result)
        envelope=None
        if hasattr(self.map,'envelope'):
            envelope=self.map.envelope.summary()
            envelope['expanded_sha256']=hashlib.sha256(self.map.envelope.primitives.astype('<f8').tobytes()).hexdigest()
        return dict(coverage=self.completion_report(),
                    collision_column_diagnostic=result,
                    coverage_objective='camera_surface' if self.camera_objective is not None else self.coverage_metric,
                    view_coverage=None if self.view_result is None else dict(
                        **self.view_result.report(),height_band_m=self.cfg.get('view_height_band_m',[.06,1.30]),
                        floor_returns_included=True,ceiling_coverage_claimed=False),
                    initial_panorama=dict(target_radians=self.initial_scan_target,actual_radians=self.initial_scan_progress),
                    performance=timing_summary(self.performance),
                    candidate_worker=None if self._selector is None else dict(pending=self._selector.pending,
                        last_wall_s=self._selector.last_wall_s,error=self._selection_error),
                    boundary_trusted=self.boundary_trusted,
                    boundary_events=self.boundary_events,
                    boundary_inference=None if self.boundary_result is None else self.boundary_result.report(),
                    coverage_scope=('fixed_task' if self.cfg.get('task_bounds') is not None else
                        'upper_wall_enclosure_under_manhattan_assumption' if self.boundary_trusted else
                        'provisional_extent_not_whole_room'),
                    reason=self.last_reason,command=self.last_command.tolist(),pose_xy_yaw=self.pose.tolist(),
                    local_repairs=list(self.local_repairs),
                    corner_events=list(self.corners.events) if self.corners else [],
                    follower=dict(index=self.follower.index,phase=self.follower.reason,
                        allow_reverse=self.follower.allow_reverse,speed_mode=self.follower.last_speed_mode,
                        forward_speed_limit_mps=self.follower.speed,stopping_horizon_s=self.follower.horizon,
                        next_primitives=self.follower.path[self.follower.index:self.follower.index+4],
                        active_goal=None if self.goal is None else self.goal.tolist(),
                        settling_index=getattr(self.follower,'_settling_index',None)),
                    navigation_hold=self.navigation_hold,current_conflict=self.current_conflict,
                    selection=self.selection_stats,goal_cooldowns=self.failed,
                    recovery=getattr(self,'recovery_status',None),recovery_events=self.recovery_events,
                    last_rejection=getattr(self,'last_rejection',None),
                    last_control_rejection=getattr(self,'last_control_rejection',None),
                    distance_estimated_m=self.total_distance,
                    max_displacement_estimated_m=self.max_displacement,
                    handoffs=self._handoff_counts,blocked_routes=self._rejected_exits,
                    goals=self.goal_log,config=self.cfg,
                    assumptions=dict(free_interpolation_m=self.cfg['planning_interpolation_m'],
                                     support_radius_m=self.cfg['support_radius_m'],
                                     known_start=None if self.start_region is None else self.start_region.report(),
                                     body_envelope=self.cfg.get('body_envelope','rectangular')),
                    body_envelope=envelope,
                    observation_confirmed_cells=self.confirmed_count,truth_used_for_planning=False)
