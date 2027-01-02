"""Online, semantics-free occupancy and support checks for a fixed local world.

Only NumPy/SciPy are required (Python >=3.8). Coordinates are metres, yaw radians.
Array convention is [ix, iy, iz]; 2-D outputs are [ix, iy], NOT image rows.

API
---
VoxelMap(origin, resolution, shape, ...)
    origin: lower XYZ corner, shape: voxel counts (nx,ny,nz). For a 20m square
    centred on initial XY and z=[-.2,2.5), use origin=(x0-10,y0-10,-.2),
    resolution=.05, shape=(400,400,54). Bounds never move or forget history.
update(points, sensor, base_pose=None, stamp=None)
    XYZ endpoints and a single world XYZ sensor origin. Batches ray carving;
    inputs are never modified. Returns counts. base_pose=(x,y,yaw[,ground_z])
    stores ONLY a current-volume exemption; it does not paint free/support cells.
check_pose(x,y,yaw,ground_z=None,current_pose=None)
    Returns CheckResult: bool(result), result.clear, result.reason in
    {'clear','occupied','unsupported','unknown'}, result.details. Optional current
    pose is an actually occupied, supported pose, not an intended future target.
check_segment(start,end,...)
    Poses are (x,y,yaw[,ground_z]); interpolation includes shortest-yaw rotation.
    Returns the first failure with fraction/pose in details. Does NOT authorize
    endpoints by passing them as current poses.
query_2d(z_min=.06,z_max=.65)
    Returns persistent support hit counts, supported mask, ground heights,
    obstacle hit counts, obstacle mask, overhead (robot top to 1.3m), and measured
    unknown_fraction/known_free columns. z values are absolute world heights.
local_evidence(points, radius=.10)
    Nonmutating centre state and cubic-neighbourhood free/occupied/unknown
    fractions for explicit upstream diagnostics or labelled interpolation.
    See method documentation. It NEVER changes check_pose or measured evidence.

Safety/model limitations
------------------------
The default envelope is x +/- .40, y +/- .25, and .06--.65 above the ground.
Occupancy hits are persistent by default. Optional outlier_cleanup=True can
retire ONLY a low (<.15m), single-positive-frame, small-component hit with >=3
prior truly free scans, raw same-column floor support, >=4 later distinct
geometric beam crossings within 1.25cm of its centroid, >=.10m sensor baseline,
and >=1s since the hit. Each crossing must continue >=.10m beyond the centroid.
Age alone, projected ground rays and support-radius assumptions cannot remove
hits. raw_hit_history and free_scan_counts retain distinct-frame evidence;
conflict_evidence(Nx3 voxel indices) exposes JSON-safe diagnostic records.
Repeated positive frames reset counterevidence and protect against this cleanup
forever. Missing stamp disables automatic cleanup. No new free evidence is
invented when retiring a hit. This is a conservative static-office outlier
heuristic, not general dynamic-object removal or a formal safety proof. Unknown robot volume and missing support
reject motion by default. max_unknown_fraction explicitly relaxes the permitted
unknown fraction in EACH vertical column, but never relabels unknown as free.
Sparse LiDAR cannot establish all voxel heights, so strict checks may correctly
reject starting motion without additional safe views or an explicit geometric
interpolation assumption. Do not use that assumption as measured coverage.
Support checks cover four nominal foot patches, not footstep planning. A radius
.12m disk around an actual support hit assumes locally continuous horizontal
floor over that disk; radius=0 disables interpolation. It does not fill the room. Floor classification assumes a configured horizontal ground plane
(default z=0); an upstream robust plane estimator should set ground_z correctly.
Raw returned points cannot establish free volume behind their endpoint. Unknown
or occupied return suppression is NEVER based on furniture labels. Full-body
unknown exemption is evaluated against the current physical prism only; no
observation/coverage evidence is created by that exemption. The current pose
also exempts its own nominal support patches, relying on actual contact rather
than claiming the sensor saw them. Do not pass a collision-free *planned* pose
as current_pose. Outputs are conservative voxel/rectangular-envelope tests,
not a guarantee for unmodelled leg swing, terrain, pose errors or dynamics.
"""
from dataclasses import dataclass, field
import math
import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter


@dataclass
class CheckResult:
    clear: bool
    reason: str
    details: dict = field(default_factory=dict)

    def __bool__(self):
        return self.clear


class VoxelMap:
    def __init__(self, origin, resolution, shape,
                 robot_half_extents=(.40, .25), robot_height=(.06, .65),
                 ground_z=0., floor_tolerance=.035, support_radius=.12,
                 foot_offsets=(.22, .14), ray_batch=256, max_range=15.,
                 max_unknown_fraction=0., outlier_cleanup=False):
        self.origin = np.asarray(origin, dtype=float).copy()
        self.resolution = float(resolution)
        self.shape = tuple(int(n) for n in shape)
        if (self.origin.shape != (3,) or not np.isfinite(self.origin).all()
                or self.resolution <= 0 or len(self.shape) != 3 or min(self.shape) < 1):
            raise ValueError('Expected finite XYZ origin, positive resolution and shape')
        self.half_extents = np.asarray(robot_half_extents, dtype=float)
        self.robot_height = np.asarray(robot_height, dtype=float)
        if (self.half_extents.shape != (2,) or min(self.half_extents) <= 0
                or self.robot_height.shape != (2,) or not 0 <= self.robot_height[0] < self.robot_height[1]):
            raise ValueError('Invalid robot envelope')
        self.ground_z = float(ground_z)
        self.floor_tolerance = float(floor_tolerance)
        self.support_radius = float(support_radius)
        self.foot_offsets = tuple(float(x) for x in foot_offsets)
        self.ray_batch = max(1, int(ray_batch))
        self.max_range = float(max_range)
        self.max_unknown_fraction = float(max_unknown_fraction)
        if not 0 <= self.max_unknown_fraction < 1:
            raise ValueError('max_unknown_fraction must lie in [0,1)')
        self.hits = np.zeros(self.shape, dtype=np.uint8)
        self.free = np.zeros(self.shape, dtype=np.uint8)
        self.raw_hit_history = np.zeros(self.shape, dtype=np.uint16)
        self.free_scan_counts = np.zeros(self.shape, dtype=np.uint16)
        self.low_ray_stats = dict(scans=0, ground_beams=0, additional_cell_scans=0,
                                  newly_observed_cells=0, retired_low_hits=0)
        self.outlier_cleanup = bool(outlier_cleanup)
        self._hit_meta = {}
        self._frame_stamps = set()
        self._neighbours = np.array([(i,j,k) for i in (-1,0,1) for j in (-1,0,1)
                                     for k in (-1,0,1) if i or j or k], dtype=int)
        self.support_hits = np.zeros(self.shape[:2], dtype=np.uint16)
        self.height_sum = np.zeros(self.shape[:2], dtype=np.float32)
        self.current_pose = None
        self.stamp = None
        self.revision = 0
        self._support_cache = None

    @property
    def upper(self):
        return self.origin + self.resolution * np.asarray(self.shape)

    def world_to_grid(self, xyz):
        p = np.asarray(xyz, dtype=float)
        return np.floor((p-self.origin[:p.shape[-1]])/self.resolution).astype(np.int64)

    def grid_to_world(self, indices):
        a = np.asarray(indices)
        return self.origin[:a.shape[-1]] + (a+.5)*self.resolution

    def _valid(self, indices):
        return ((indices >= 0) & (indices < np.asarray(self.shape[:indices.shape[-1]]))).all(axis=-1)

    @staticmethod
    def _increment(array, flat, amount=1):
        if not len(flat): return
        idx = np.unique(flat)
        a = array.ravel()
        a[idx] = np.minimum(a[idx].astype(np.uint32)+amount, np.iinfo(array.dtype).max)

    @staticmethod
    def _increment_unique(array, indices, amount=1):
        """Same saturation as _increment, for a caller-proven unique index set."""
        if len(indices):
            flat = array.ravel()
            flat[indices] = np.minimum(flat[indices].astype(np.uint32)+amount,
                                       np.iinfo(array.dtype).max)

    def _low_intervals(self, points, lengths, sensor):
        """Traverse measured floor beams in the low obstacle band before merging.

        Split each clipped segment at actual voxel faces. Never extend a beam
        past its return, or infer a ray between samples. Exclude tangencies
        and require at least 0.2 voxel of interior chord for extra evidence.
        The ordinary carving pass is independent of this supplementary pass.
        """
        top=self.ground_z+.15
        bottom=self.ground_z+self.floor_tolerance
        if sensor[2]<=top or bottom>=top or not len(points):
            return np.empty(0,int)
        res=self.resolution
        result=[]
        for start in range(0,len(points),512):
            beams=points[start:start+512]
            length=lengths[start:start+512]
            direction=(beams-sensor)/length[:,None]
            lo=(sensor[2]-top)/-direction[:,2]
            hi=np.minimum((sensor[2]-bottom)/-direction[:,2],length-.2*res)
            span=np.maximum(hi-lo,0.)
            origin=(sensor+lo[:,None]*direction-self.origin)/res
            edges=[np.zeros((len(beams),1)),span[:,None]]
            for axis in range(3):
                v=direction[:,axis]/res
                n=math.ceil(np.max(abs(v)*span))
                if n:
                    x=origin[:,axis]
                    delta=np.where(v>0,np.floor(x)+1.-x,x-np.ceil(x)+1.)
                    times=(delta[:,None]+np.arange(n))/np.where(v==0.,np.inf,abs(v))[:,None]
                    edges.append(np.minimum(times,span[:,None]))
            cuts=np.sort(np.hstack(edges),axis=1)
            rows,k=np.nonzero(np.diff(cuts,axis=1)>=.2*res)
            mid=(cuts[rows,k]+cuts[rows,k+1])*.5
            xyz=origin[rows]+mid[:,None]*(direction[rows]/res)
            inside=np.all(abs(xyz-np.rint(xyz))>1.e-9,axis=1)
            cells=np.floor(xyz[inside]).astype(int)
            result.append(np.ravel_multi_index(cells[self._valid(cells)].T,self.shape))
        return np.unique(np.concatenate(result))

    def update(self, points, sensor, base_pose=None, stamp=None, *, dense_ground=False):
        p = np.asarray(points, dtype=float)
        sensor = np.asarray(sensor, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3 or sensor.shape != (3,) or not np.isfinite(sensor).all():
            raise ValueError('Expected Nx3 points and finite XYZ sensor')
        if stamp is not None and not np.isfinite(stamp):
            raise ValueError('stamp must be finite simulation seconds or None')
        frame_key = ('stamp',float(stamp)) if stamp is not None else ('update',self.revision)
        distinct = frame_key not in self._frame_stamps
        self._frame_stamps.add(frame_key)
        p = p[np.isfinite(p).all(axis=1)]
        lengths = np.linalg.norm(p-sensor, axis=1)
        keep = lengths > self.resolution*.25
        p, lengths = p[keep], lengths[keep]
        # Hits only on physical endpoints; range-limited rays do not invent hits.
        endpoint = self.world_to_grid(p)
        valid = self._valid(endpoint) & (lengths <= self.max_range)
        ground = abs(p[:,2]-self.ground_z) <= self.floor_tolerance
        obstacle = valid & ~ground & (p[:,2] > self.ground_z+self.floor_tolerance)
        if obstacle.any():
            hit_ids, inverse = np.unique(np.ravel_multi_index(endpoint[obstacle].T, self.shape), return_inverse=True)
            self._increment_unique(self.hits, hit_ids)
            if distinct:
                self._increment_unique(self.raw_hit_history, hit_ids)
            if self.outlier_cleanup:
                counts = np.bincount(inverse)
                means = np.column_stack([np.bincount(inverse, weights=p[obstacle,j])/counts for j in range(3)])
                for key, centroid in zip(hit_ids,means):
                    key=int(key)
                    meta=self._hit_meta.get(key)
                    if meta is None:
                        meta=dict(frame_count=0, last_frame=None, centroid=np.zeros(3),
                                  prior_free_scans=int(self.free_scan_counts.ravel()[key]),
                                  first_seen=stamp, last_seen=stamp, counterframes=0,
                                  counter_origins=[], counter_start=None, cleared=False)
                        self._hit_meta[key]=meta
                    if distinct and meta['last_frame'] != frame_key:
                        meta['frame_count']+=1
                        meta['centroid']+=(centroid-meta['centroid'])/meta['frame_count']
                        meta['last_frame']=frame_key
                    meta['last_seen']=stamp
                    meta['counterframes']=0;meta['counter_origins']=[];meta['counter_start']=None
                    meta['cleared']=False
        # Preserve ALL original beams for the exact geometric counterevidence test;
        # endpoint deduplication below is only a carving performance optimization.
        beam_points, beam_lengths = p, lengths
        if distinct and (valid & ground).any():
            q = endpoint[valid & ground,:2]
            flat = np.ravel_multi_index(q.T, self.shape[:2])
            # One support vote per XY cell/scan, so dense returns do not dominate.
            unique, inv = np.unique(flat, return_inverse=True)
            heights = np.bincount(inv, weights=p[valid & ground,2])/np.bincount(inv)
            a, b = self.support_hits.ravel(), self.height_sum.ravel()
            active = a[unique] < 60000
            a[unique[active]] += 1
            b[unique[active]] += heights[active]
        # Collapse almost identical endpoints before ray carving. Keep floor and
        # obstacle endpoint sets already accumulated above (no hit is discarded).
        if len(p):
            # np.unique(axis=0) builds/sorts a structured array. Lexsort is
            # stable and yields the identical lexicographic voxel order AND
            # first original beam for each voxel. Order must remain identical:
            # persistent free counts historically increment per ray_batch.
            order = np.lexsort((endpoint[:,2], endpoint[:,1], endpoint[:,0]))
            sorted_endpoint = endpoint[order]
            first = np.r_[True, np.any(sorted_endpoint[1:] != sorted_endpoint[:-1], axis=1)]
            unique = order[first]
            p, lengths = p[unique], lengths[unique]
        ray_count = len(p)
        # <=0.45 voxel Euclidean step cannot skip a voxel crossing except tangent
        # supercover cells. Unseen tangencies remain UNKNOWN, never presumed free.
        step = self.resolution*.45
        frame_free = []
        for start in range(0, ray_count, self.ray_batch):
            q = p[start:start+self.ray_batch]
            length = lengths[start:start+self.ray_batch]
            direction = (q-sensor)/length[:,None]
            stop = np.minimum(length, self.max_range)
            counts = np.ceil(stop/step).astype(int)
            samples = np.arange(int(counts.max()))*step
            # Component-wise arithmetic preserves the exact old floating-point
            # expression, while avoiding two large (...,3) arrays and all-axis
            # bounds reductions. Do not replace division by reciprocal: voxel
            # boundary rounding is part of the original observation semantics.
            indices = []
            good = samples[None,:] < stop[:,None] - self.resolution*.2
            for axis in range(3):
                coordinate = sensor[axis] + direction[:,axis,None]*samples[None,:]
                ix = np.floor((coordinate-self.origin[axis])/self.resolution).astype(np.int64)
                good &= (ix >= 0) & (ix < self.shape[axis])
                indices.append(ix)
            flat = ((indices[0][good]*self.shape[1]+indices[1][good])*self.shape[2]
                    + indices[2][good])
            flat_free = np.unique(flat)
            self._increment_unique(self.free, flat_free)
            if distinct: frame_free.append(flat_free)
        if dense_ground and distinct:
            # Distinct measured rays ending in one floor voxel can traverse
            # different low cells. Sample the last part of each original ray,
            # never a ray between two returns or behind an endpoint. Keep
            # the same endpoint margin and one free vote per scan.
            use=valid & ground & (beam_lengths<=2.)
            if use.any():
                length=beam_lengths[use]
                directions=(beam_points[use]-sensor)/length[:,None]
                back=self.resolution*np.arange(2,81)*.125
                xyz=beam_points[use,None,:]-back[None,:,None]*directions[:,None,:]
                cells=self.world_to_grid(xyz)
                keep=(back[None,:]<length[:,None]) & self._valid(cells)
                extra=np.unique(np.ravel_multi_index(cells[keep].T,self.shape))
                self._increment_unique(self.free,extra[self.free.ravel()[extra]==0])
                frame_free.append(extra)
        if frame_free:
            measured=np.unique(np.concatenate(frame_free))
            if dense_ground and stamp is not None:
                use=valid & ground
                extra=self._low_intervals(beam_points[use],beam_lengths[use],sensor)
                new=extra[self.free.ravel()[extra]==0]
                self._increment_unique(self.free,new)
                # A distinct scan counts once even when different beams
                # share a return cell or repeat the main carving pass.
                additional=np.setdiff1d(extra,measured,assume_unique=True)
                self._increment_unique(self.free_scan_counts,additional)
                self.low_ray_stats['scans']+=1
                self.low_ray_stats['ground_beams']+=int(use.sum())
                self.low_ray_stats['additional_cell_scans']+=len(additional)
                self.low_ray_stats['newly_observed_cells']+=len(new)
            self._increment_unique(self.free_scan_counts,measured)
        if self.outlier_cleanup and stamp is not None and distinct:
            self._counterevidence(beam_points,beam_lengths,sensor,float(stamp))
        if base_pose is not None:
            self.current_pose = self._pose(base_pose)
        self.stamp = stamp
        self.revision += 1
        self._support_cache = None
        return dict(rays=ray_count, obstacle_endpoints=int(obstacle.sum()),
                    support_endpoints=int((valid & ground).sum()), revision=self.revision)

    def _structure_size(self, key):
        """26-connected active occupancy, early stop at the protected size 3."""
        seed=tuple(np.unravel_index(key,self.shape));seen={seed};todo=[seed]
        while todo and len(seen)<3:
            cell=np.asarray(todo.pop())
            neighbours=cell+self._neighbours
            neighbours=neighbours[self._valid(neighbours)]
            for p in neighbours:
                t=tuple(p)
                if t not in seen and self.hits[t]:
                    seen.add(t);todo.append(t)
                    if len(seen)>=3:break
        return len(seen)

    def _outlier_status(self,key,meta):
        cell=np.unravel_index(key,self.shape)
        origins=np.asarray(meta['counter_origins'])
        baseline=0.
        if len(origins)>1:
            baseline=float(np.sqrt(((origins[:,None,:]-origins[None,:,:])**2).sum(axis=2)).max())
        elapsed=(self.stamp-meta['last_seen'] if self.stamp is not None and meta['last_seen'] is not None else 0.)
        supported=bool(self.support_hits[cell[:2]]>0)  # actual hit, no neighbourhood dilation
        size=self._structure_size(key) if self.hits[cell] else 0
        eligible=(bool(self.hits[cell]) and not meta['cleared'] and meta['frame_count']==1 and meta['prior_free_scans']>=3
                  and self.ground_z+self.floor_tolerance<meta['centroid'][2]<self.ground_z+.15
                  and size<3 and supported and elapsed>=1. and meta['counterframes']>=4 and baseline>=.10)
        return dict(voxel=list(cell), frame_count=meta['frame_count'],
                    raw_hit_frames=int(self.raw_hit_history[cell]),prior_free_scans=meta['prior_free_scans'],
                    last_seen=meta['last_seen'], centroid=meta['centroid'].tolist(),
                    counterframes=meta['counterframes'],elapsed=float(elapsed),baseline_m=baseline,
                    structure_size=size,floor_support=supported,cleared=meta['cleared'],
                    clearance_eligible=bool(eligible))

    def _counterevidence(self,points,lengths,sensor,stamp):
        # Iterate sparse single-hit low candidates, never individual dense beams.
        if not len(points):return
        directions=(points-sensor)/lengths[:,None]
        for key,meta in self._hit_meta.items():
            if (meta['frame_count']!=1 or meta['prior_free_scans']<3 or meta['cleared']
                    or meta['last_seen'] is None or stamp<=meta['last_seen']
                    or not self.ground_z+self.floor_tolerance<meta['centroid'][2]<self.ground_z+.15):continue
            v=meta['centroid']-sensor
            along=directions@v
            perp2=np.maximum(0.,v@v-along*along)
            passes=(perp2<=(.0125**2+1e-12)) & (along>0.) & (lengths-along>=.10-1e-12) & (along+.10<=self.max_range)
            if not passes.any():continue
            meta['counterframes']+=1
            meta['counter_origins'].append(sensor.copy())
            # Only need a bounded set of origins to prove a .10m baseline. Keep
            # first+furthest extrema, not unbounded scan history for each hit.
            if len(meta['counter_origins'])>32:
                o=np.asarray(meta['counter_origins']);ids=np.unique(np.r_[0,np.argmin(o,axis=0),np.argmax(o,axis=0),len(o)-1])
                meta['counter_origins']=[a.copy() for a in o[ids]]
            self.stamp=stamp
            status=self._outlier_status(key,meta)
            if status['clearance_eligible']:
                self.hits.ravel()[key]=0
                self.low_ray_stats['retired_low_hits']+=1
                meta['cleared']=True
                # DO NOT create free: before first hit >=3 real free scans were
                # mandatory, and the original evidence remains in self.free.

    def conflict_evidence(self, voxels):
        """List of JSON-safe diagnostics for Nx3 grid indices, without mutation.

        raw_hit_history/free_scan_counts count distinct timestamps (stamp=None
        calls use separate update IDs). Cleanup is opt-in; no timed deletion.
        floor_support uses a raw floor endpoint in the SAME XY cell, not the
        support-radius assumption. Exact beam distance is to the observed hit
        centroid, not the voxel centre. Repeated positive frames reset all
        counterevidence and permanently protect a voxel from this cleanup path.
        """
        cells=np.asarray(voxels,dtype=int).reshape(-1,3);result=[]
        for cell in cells:
            if not self._valid(cell):result.append(dict(voxel=cell.tolist(),outside_map=True));continue
            key=int(np.ravel_multi_index(tuple(cell),self.shape));meta=self._hit_meta.get(key)
            if meta is None:
                result.append(dict(voxel=cell.tolist(),frame_count=int(self.raw_hit_history[tuple(cell)]),
                                   free_scan_counts=int(self.free_scan_counts[tuple(cell)]),clearance_eligible=False,
                                   metadata_available=False))
            else:
                d=self._outlier_status(key,meta);d['free_scan_counts']=int(self.free_scan_counts[tuple(cell)])
                d['metadata_available']=True;result.append(d)
        return result

    def _pose(self, pose):
        p = np.asarray(pose, dtype=float)
        if p.shape not in ((3,), (4,)) or not np.isfinite(p).all():
            raise ValueError('Pose must be (x,y,yaw[,ground_z])')
        return tuple(p) if len(p) == 4 else (*p, self.ground_z)

    def query_2d(self, z_min=None, z_max=None, overhead_max=1.3):
        lo = self.ground_z+self.robot_height[0] if z_min is None else z_min
        hi = self.ground_z+self.robot_height[1] if z_max is None else z_max
        iz = np.arange(self.shape[2])
        lower = self.origin[2] + iz*self.resolution
        mask = (lower < hi-1e-9) & (lower+self.resolution > lo+1e-9)
        hit = self.hits[:,:,mask]
        heights = np.full(self.shape[:2], np.nan, dtype=float)
        np.divide(self.height_sum, self.support_hits, out=heights, where=self.support_hits>0)
        overhead_mask = (lower < overhead_max-1e-9) & (lower+self.resolution > hi+1e-9)
        unknown = (self.free[:,:,mask] == 0) & (hit == 0)
        ratio = unknown.mean(axis=2) if mask.any() else np.ones(self.shape[:2])
        return dict(support=self.support_hits.copy(), height=heights,
                    supported=self._supported().copy(),
                    overhead=self.hits[:,:,overhead_mask].any(axis=2),
                    obstacle=hit.any(axis=2), obstacle_evidence=hit.max(axis=2) if mask.any() else np.zeros(self.shape[:2],np.uint8),
                    unknown_fraction=ratio,
                    known_free=(ratio == 0.) & ~hit.any(axis=2),
                    permissive_free=(ratio <= self.max_unknown_fraction) & ~hit.any(axis=2))

    def local_evidence(self, points, radius=.10):
        """Diagnostic measured-evidence fractions in an axis-aligned voxel cube.

        points: Nx3 world coordinates; radius is rounded UP to voxel cells. Cube
        width is 2*ceil(radius/resolution)+1. Outside-map volume counts as unknown.
        Returns center_free/center_occupied/inside (bool N), and free_fraction,
        occupied_fraction, unknown_fraction (float N). This function never calls
        an unknown centre free, never writes evidence and never changes check_pose.
        A parent planner may implement and label a separate interpolation policy;
        such assumed volume must NOT enter measured coverage statistics. Fractions
        are unweighted hit/free existence, not calibrated occupancy probabilities.
        """
        p=np.asarray(points,dtype=float)
        if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or radius<0:
            raise ValueError('Expected finite Nx3 coordinates and nonnegative radius')
        ix=self.world_to_grid(p);valid=self._valid(ix)
        out=dict(inside=valid,center_free=np.zeros(len(p),bool),center_occupied=np.zeros(len(p),bool),
                 free_fraction=np.zeros(len(p)),occupied_fraction=np.zeros(len(p)))
        if valid.any():
            cells=ix[valid];r=int(math.ceil(radius/self.resolution));width=2*r+1
            lo=np.maximum(0,cells.min(axis=0)-r);hi=np.minimum(self.shape,cells.max(axis=0)+r+1)
            slices=tuple(slice(a,b) for a,b in zip(lo,hi))
            local=cells-lo
            index=tuple(local.T)
            occupied=self.hits[slices]>0
            free=(self.free[slices]>0)&~occupied
            out['center_free'][valid]=free[index]
            out['center_occupied'][valid]=occupied[index]
            for name,a in [('free_fraction',free),('occupied_fraction',occupied)]:
                filtered=uniform_filter(a.astype(np.float32),size=width,mode='constant',cval=0.)
                out[name][valid]=np.clip(filtered[index],0.,1.)
        out['unknown_fraction']=np.maximum(0.,1.-out['free_fraction']-out['occupied_fraction'])
        return out

    def _supported(self):
        if self._support_cache is None:
            radius = max(0, int(math.floor(self.support_radius/self.resolution)))
            dx,dy = np.meshgrid(np.arange(-radius,radius+1),np.arange(-radius,radius+1),indexing='ij')
            disk = (dx*dx+dy*dy)*self.resolution**2 <= self.support_radius**2+1e-12
            self._support_cache = maximum_filter(self.support_hits>0, footprint=disk, mode='constant')
        return self._support_cache

    def _xy_cells(self, x, y, yaw):
        a,b = self.half_extents
        c,s = math.cos(yaw),math.sin(yaw)
        ext = np.array([abs(c)*a+abs(s)*b,abs(s)*a+abs(c)*b])
        lo = self.world_to_grid(np.array([x,y])-ext)
        hi = self.world_to_grid(np.array([x,y])+ext)
        xx,yy = np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1),indexing='ij')
        cells = np.column_stack((xx.ravel(),yy.ravel()))
        d = self.grid_to_world(cells)-[x,y]
        r = self.resolution/2
        # Rectangle-square SAT, retaining any positive-area intersection.
        hit = ((abs(d[:,0]*c+d[:,1]*s)<a+r*(abs(c)+abs(s))-1e-9)
               & (abs(-d[:,0]*s+d[:,1]*c)<b+r*(abs(c)+abs(s))-1e-9)
               & (abs(d[:,0])<ext[0]+r-1e-9) & (abs(d[:,1])<ext[1]+r-1e-9))
        return cells[hit]

    def _inside_current(self, xy, pose, current):
        # Only used for unknown intersections. Equality is exact geometric
        # self-volume, including boundary cells, without a voxel-sized expansion.
        x,y,yaw,z = pose
        cx,cy,cyaw,cz = current
        if abs(z-cz)>1e-8: return np.zeros(len(xy),bool)
        if np.allclose([x,y,yaw],[cx,cy,cyaw],atol=1e-10,rtol=0):return np.ones(len(xy),bool)
        a,b = self.half_extents
        c,s = math.cos(yaw),math.sin(yaw)
        corners = np.array([[-a,-b],[a,-b],[a,b],[-a,b]])@np.array([[c,s],[-s,c]])+[x,y]
        cc,ss=math.cos(cyaw),math.sin(cyaw)
        result=[]
        # Clipping is only on unknown XY boundary cells (~tens per query).
        for cell in xy:
            lo=self.origin[:2]+cell*self.resolution;hi=lo+self.resolution
            poly=[p.copy() for p in corners]
            for axis,sign,limit in [(0,-1,-lo[0]),(0,1,hi[0]),(1,-1,-lo[1]),(1,1,hi[1])]:
                out=[]
                if not poly:break
                prev=poly[-1];pd=sign*prev[axis]-limit
                for q in poly:
                    qd=sign*q[axis]-limit
                    if (pd<=0)!=(qd<=0):out.append(prev+(q-prev)*pd/(pd-qd))
                    if qd<=0:out.append(q)
                    prev,pd=q,qd
                poly=out
            pts=np.array(poly)-[cx,cy] if poly else np.empty((0,2))
            result.append(bool(len(pts)) and np.all(abs(pts[:,0]*cc+pts[:,1]*ss)<=a+1e-10)
                          and np.all(abs(-pts[:,0]*ss+pts[:,1]*cc)<=b+1e-10))
        return np.asarray(result)

    def check_pose(self, x, y, yaw, ground_z=None, current_pose=None, check_support=True):
        z = self.ground_z if ground_z is None else float(ground_z)
        pose=self._pose((x,y,yaw,z))
        current=self.current_pose if current_pose is None else self._pose(current_pose)
        xy=self._xy_cells(x,y,yaw)
        iz=np.arange(self.shape[2]);lower=self.origin[2]+iz*self.resolution
        zs=iz[(lower<z+self.robot_height[1]-1e-9)&(lower+self.resolution>z+self.robot_height[0]+1e-9)]
        if (not self._valid(xy).all() or z+self.robot_height[0]<self.origin[2]
                or z+self.robot_height[1]>self.upper[2] or not len(zs)):
            return CheckResult(False,'unknown',{'outside_map':True})
        occupied=self.hits[xy[:,0,None],xy[:,1,None],zs]>0
        if occupied.any():
            i,j=np.argwhere(occupied)[0]
            return CheckResult(False,'occupied',{'voxel':tuple((*xy[i],zs[j]))})
        if check_support:
            fx,fy=self.foot_offsets;c,s=math.cos(yaw),math.sin(yaw)
            feet=np.array([[-fx,-fy],[-fx,fy],[fx,-fy],[fx,fy]])@np.array([[c,s],[-s,c]])+[x,y]
            cells=self.world_to_grid(feet)
            supported=np.zeros(4,bool);valid=self._valid(cells)
            supported[valid]=self._supported()[cells[valid,0],cells[valid,1]]
            if abs(z-self.ground_z) > self.floor_tolerance: supported[:] = False
            if current is not None:
                dx=feet-[current[0],current[1]];cc,ss=math.cos(current[2]),math.sin(current[2]);a,b=self.half_extents
                supported |= ((abs(dx[:,0]*cc+dx[:,1]*ss)<=a+1e-10)
                              & (abs(-dx[:,0]*ss+dx[:,1]*cc)<=b+1e-10) & (abs(z-current[3])<1e-8))
            if not supported.all():return CheckResult(False,'unsupported',{'feet':np.flatnonzero(~supported).tolist()})
        unknown=~(self.free[xy[:,0,None],xy[:,1,None],zs]>0)
        fractions=unknown.mean(axis=1)
        unknown_xy=fractions > self.max_unknown_fraction
        details=dict(cells=int(len(xy)*len(zs)), unknown_fraction=float(unknown.mean()),
                     max_column_unknown_fraction=float(fractions.max()),
                     permitted_column_unknown_fraction=self.max_unknown_fraction)
        if unknown_xy.any():
            cells=xy[unknown_xy]
            exempt=self._inside_current(cells,pose,current) if current is not None else np.zeros(len(cells),bool)
            if not exempt.all():
                details['xy']=tuple(cells[np.flatnonzero(~exempt)[0]])
                return CheckResult(False,'unknown',details)
        return CheckResult(True,'clear',details)

    def check_segment(self, start, end, current_pose=None, linear_step=None, angular_step=None, check_support=True):
        start=np.asarray(self._pose(start));end=np.asarray(self._pose(end));delta=end-start
        delta[2]=(delta[2]+np.pi)%(2*np.pi)-np.pi
        step=self.resolution*.4 if linear_step is None else min(float(linear_step),self.resolution*.4)
        astep=math.radians(3) if angular_step is None else min(float(angular_step),math.radians(3))
        if step<=0 or astep<=0:raise ValueError('Sampling steps must be positive')
        # Also bound rotation-induced corner displacement to <=.4 voxel.
        astep=min(astep,step/np.linalg.norm(self.half_extents))
        count=max(1,int(math.ceil(np.linalg.norm(delta[[0,1,3]])/step)),int(math.ceil(abs(delta[2])/astep)))
        for fraction in np.linspace(0.,1.,count+1):
            p=start+fraction*delta
            result=self.check_pose(p[0],p[1],p[2],ground_z=p[3],current_pose=current_pose,check_support=check_support)
            if not result:
                result.details.update(fraction=float(fraction),pose=tuple(p))
                return result
        return CheckResult(True,'clear',{'samples':count+1})
