"""Read-only production coverage feasibility diagnostic (offline oracle evaluation).

This script writes ONLY tests/coverage_feasibility_results/. No navigation policy,
coverage threshold, runtime sensor, map or production scene file is changed.

1. A geometry-only lower bound proves that an accurate map cannot make every XY
   cell both ground-observed AND collision-height entirely free: full-cell box
   intersections stay in the current solid=0 denominator.
2. Independent, statically initialized, collision-free oracle poses collect REAL
   mj_ray returns. Their order is NOT an executed path and does NOT prove those
   viewpoints are reachable online. No geometry is injected into the observed map.
3. Surface/3-D visibility statistics are diagnostic approximations, not a new
   production success criterion or proof that all observable space was exhausted.

Run: MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 python tests/coverage_feasibility.py
Use --quick for a small smoke test; default samples multiple headings and frames.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mujoco as mj
import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw, ImageFont

from run_office import load, lidar, mid360_pattern, WORLD
from exploration.voxel import VoxelMap
from exploration.coverage import ObservationEvidence

OUT = ROOT / 'tests/coverage_feasibility_results'
R = .05
ORIGIN = np.array([-5.3, -4.6, -.2])
SHAPE = (212, 184, 54)
BOUNDS = (-5.1, 5.1, -4.4, 4.4)
PRODUCTION = ['exploration/coverage.py', 'exploration/planner.py',
              'exploration/voxel.py', 'run_office.py', 'scene.xml', 'office.xml',
              'robot/go2.xml', 'robot/sensors.xml', 'locomotion.py']


def plain(v):
    if isinstance(v, dict): return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)): return [plain(x) for x in v]
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, np.generic): return v.item()
    return v


def hashes():
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in PRODUCTION}


def grid_indices(xyz):
    return np.floor((np.asarray(xyz)-ORIGIN[:np.asarray(xyz).shape[-1]])/R).astype(int)


def task_mask():
    i, j = np.indices(SHAPE[:2])
    x = ORIGIN[0]+(i+.5)*R
    y = ORIGIN[1]+(j+.5)*R
    return (x >= BOUNDS[0]) & (x < BOUNDS[1]) & (y >= BOUNDS[2]) & (y < BOUNDS[3])


def environment_ids(m):
    # Physics collision geometry, not robot or non-contact duplicated decoration.
    return np.flatnonzero((m.geom_contype != 0) & ~np.isin(m.geom_group, (2, 3)))


def inside_primitive(m, d, geom, points, eps=1e-10):
    rotation = d.geom_xmat[geom].reshape(3, 3)
    p = (np.asarray(points)-d.geom_xpos[geom]) @ rotation
    size = m.geom_size[geom]
    kind = m.geom_type[geom]
    if kind == mj.mjtGeom.mjGEOM_BOX:
        return (abs(p) <= size+eps).all(axis=-1)
    if kind == mj.mjtGeom.mjGEOM_CYLINDER:
        return ((p[..., :2]**2).sum(axis=-1) <= (size[0]+eps)**2) & (abs(p[..., 2]) <= size[1]+eps)
    if kind == mj.mjtGeom.mjGEOM_CAPSULE:
        p = p.copy()
        p[..., 2] -= np.clip(p[..., 2], -size[1], size[1])
        return (p*p).sum(axis=-1) <= (size[0]+eps)**2
    if kind == mj.mjtGeom.mjGEOM_SPHERE:
        return (p*p).sum(axis=-1) <= (size[0]+eps)**2
    raise ValueError('Unhandled collision geometry: %s'%kind)


def material_geometry(m, d):
    """Oracle voxel-centre material truth, used only for offline metrics/labels."""
    occupied = np.zeros(SHAPE, bool)
    guaranteed_column = np.zeros(SHAPE[:2], bool)
    per_body = {}
    task = task_mask()
    floor = m.geom('floor').id
    planes = (.10, .30, .50, .60)
    for geom in environment_ids(m):
        G = d.geom_xmat[geom].reshape(3,3)
        center = d.geom_xpos[geom]+G@m.geom_aabb[geom,:3]
        half = abs(G)@m.geom_aabb[geom,3:]
        lo = np.maximum(0, grid_indices(center-half)-1)
        hi = np.minimum(SHAPE, grid_indices(center+half)+2)
        if (hi <= lo).any(): continue
        idx = np.stack(np.meshgrid(*(np.arange(a,b) for a,b in zip(lo,hi)), indexing='ij'), -1).reshape(-1,3)
        points = ORIGIN+(idx+.5)*R
        actual = inside_primitive(m,d,int(geom),points)
        q = idx[actual]
        if len(q): occupied[tuple(q.T)] = True
        if geom == floor or m.geom_type[geom] != mj.mjtGeom.mjGEOM_BOX: continue
        # For a convex box, all four corners of a full XY cell at a common
        # collision-height plane imply the WHOLE cell cross-section is material.
        # Thus these columns cannot be entirely free even under ideal sensing.
        ij = np.stack(np.meshgrid(np.arange(lo[0],hi[0]),np.arange(lo[1],hi[1]), indexing='ij'),-1).reshape(-1,2)
        xy = ORIGIN[:2]+(ij+.5)*R
        corners = xy[:,None,:]+R/2*np.array([[-1,-1],[-1,1],[1,-1],[1,1]])[None,:,:]
        full = np.zeros(len(ij),bool)
        for z in planes:
            p = np.concatenate((corners,np.full((*corners.shape[:2],1),z)),axis=-1)
            full |= inside_primitive(m,d,int(geom),p).all(axis=1)
        ij = ij[full]
        if len(ij):
            local = np.zeros(SHAPE[:2],bool);local[tuple(ij.T)] = True;local &= task
            guaranteed_column |= local
            body = m.body(int(m.geom_bodyid[geom])).name
            per_body[body] = per_body.get(body, np.zeros(SHAPE[:2],bool)) | local
    counts = {name: float(mask.sum()*R*R) for name,mask in per_body.items() if mask.any()}
    return occupied, guaranteed_column, dict(sorted(counts.items(),key=lambda a:a[1],reverse=True))


def raw_view_material_bound(m,d,visual_task):
    """Raw view cannot see an entire observation cube strictly inside matter."""
    from exploration.view_coverage import _aggregate_sum
    size=.10;shape=tuple((n+1)//2 for n in SHAPE)
    i,j,k=np.indices(shape)
    centers=ORIGIN+(np.stack((i,j,k),-1)+.5)*size
    material=np.zeros(shape,bool)
    offset=np.array([[a,b,c] for a in (-.05,.05) for b in (-.05,.05) for c in (-.05,.05)])
    for geom in environment_ids(m):
        if m.geom_type[geom]!=mj.mjtGeom.mjGEOM_BOX:continue
        G=d.geom_xmat[geom].reshape(3,3)
        center=d.geom_xpos[geom]+G@m.geom_aabb[geom,:3]
        half=abs(G)@m.geom_aabb[geom,3:]
        possible=((centers>center-half+.04)&(centers<center+half-.04)).all(axis=-1)
        idx=np.argwhere(possible)
        if not len(idx):continue
        p=centers[tuple(idx.T)][:,None,:]+offset
        good=inside_primitive(m,d,int(geom),p,eps=-1e-6).all(axis=1)
        material[tuple(idx[good].T)]=True
    weights=_aggregate_sum(visual_task.astype(np.uint16),2)*R**3
    volume=float(weights[material].sum());total=float(weights.sum())
    return dict(observation_unit_m=size,guaranteed_strict_interior_material_volume_m3=volume,
        task_volume_m3=total,raw_view_fraction_upper_bound=1-volume/total,threshold=.97,
        proof='Every corner of the entire 10cm observation cube lies >1micrometre inside one convex contact BOX. External first-return rays cannot observe its interior. Partial task weights retained; only BOX interiors counted.')


def classify_unknown(material,task,unknown):
    """Offline truth partition, NOT an input or exclusion mask for production."""
    full=np.repeat(np.repeat(np.repeat(unknown,2,axis=0),2,axis=1),2,axis=2)
    full=full[tuple(slice(0,n) for n in task.shape)]&task
    volume=R**3
    labels,count=ndi.label(unknown,structure=np.ones((3,3,3),bool))
    sizes=np.bincount(labels.ravel())[1:]
    components=[]
    for label in np.argsort(sizes)[::-1][:10]+1:
        cells=np.argwhere(labels==label);lo=cells.min(axis=0);hi=cells.max(axis=0)+1
        mask=np.repeat(np.repeat(np.repeat(labels==label,2,axis=0),2,axis=1),2,axis=2)
        mask=mask[tuple(slice(0,n) for n in task.shape)]&task
        components.append(dict(label=int(label),units=len(cells),
            bounds=(ORIGIN+np.stack((lo,hi))*.10).tolist(),unknown_m3=float(mask.sum()*volume),
            truth_material_m3=float((mask&material).sum()*volume),truth_free_m3=float((mask&~material).sum()*volume)))
    return dict(purpose='offline geometry diagnosis ONLY, never supplied to planner or used to erase unknown',
        unknown_m3=float(full.sum()*volume),material_m3=float((full&material).sum()*volume),
        true_free_m3=float((full&~material).sum()*volume),largest_components=components)


def initialize(m,d,p):
    mj.mj_resetDataKeyframe(m,d,m.key('home').id)
    d.qpos[:3] = [p[0],p[1],.2883725]
    d.qpos[3:7] = [math.cos(p[2]/2),0,0,math.sin(p[2]/2)]
    mj.mj_forward(m,d)


def static_safe(m,d):
    feet = {'FL','FR','RL','RR'}
    for c in d.contact:
        names = {m.geom(int(c.geom1)).name,m.geom(int(c.geom2)).name}
        if not ('floor' in names and names.intersection(feet)):
            return False
    return True


def placements(m,d,quick=False):
    # Generic lattice, no hand-authored five-lane navigation route. Acceptance is
    # oracle static contact validation ONLY and is never supplied to the planner.
    xy = [(x,y) for x in np.arange(-4.5,4.51,1.5) for y in np.arange(-3.6,3.61,1.2)]
    xy += [(-2.52,-1.72),(-1.08,-1.72),(.36,-1.72),(1.8,-1.72)]
    yaws = (0.,math.pi/2,math.pi,3*math.pi/2)
    result=[];rejected=0
    for x,y in xy:
        for yaw in yaws:
            initialize(m,d,(x,y,yaw))
            if static_safe(m,d):result.append((float(x),float(y),float(yaw)))
            else:rejected += 1
    if quick:result=result[::max(1,len(result)//12)][:12]
    return result,rejected


def face_masks(material,task):
    """Six exposure masks on material-side voxels, adjacent to task free space.

    Wall/floor faces are represented using the outside-task padding. This is a
    voxel-centre discretization and not exact CAD area or an online denominator.
    """
    i,j,k=np.indices(SHAPE)
    z=ORIGIN[2]+(k+.5)*R
    # Diagnostics inspect robot/objects/floor up to 1.3m, not hidden ceiling.
    task3=task[:,:,None] & (z>=-.001) & (z<=1.30)
    free_task=~material & task3
    masks=[]
    for axis in range(3):
        for direction in (-1,1):
            adjacent = np.roll(free_task,-direction,axis=axis)
            edge=[slice(None)]*3;edge[axis]=0 if direction==1 else -1
            # The padding is all inside the allocated volume; no periodic wrap.
            adjacent[tuple(edge)]=False
            masks.append(material & adjacent)
    return masks


def summarize(grid,evidence,task,material,endpoint_frames,steps,face_list):
    query=grid.query_2d()
    strict=query['known_free'] & evidence.confirmed & task
    floor_seen=(grid.support_hits>0)&task
    # Raw endpoint support distinguishes surfaces from ray-free evidence. One
    # voxel tolerance is for measurement/grid-boundary pairing, not FREE filling.
    reliable_hit=ndi.maximum_filter(endpoint_frames>=3,size=3,mode='constant')
    surface_total=sum(int(f.sum()) for f in face_list)
    surface_seen=sum(int((f&reliable_hit).sum()) for f in face_list)
    z=ORIGIN[2]+(np.arange(SHAPE[2])+.5)*R
    domain=task[:,:,None] & (z[None,None,:]>=.06) & (z[None,None,:]<=1.30)
    truefree=domain & ~material
    measured_free=truefree & (grid.free>0)
    material_in_domain=domain&material
    confident_columns=query['known_free']&task
    return dict(scans=steps,
        current_metric=dict(confirmed_cells=int(strict.sum()),task_cells=int(task.sum()),
                            fraction=float(strict.sum()/task.sum())),
        actual_ground_endpoints=dict(cells=int(floor_seen.sum()),fraction_of_task=float(floor_seen.sum()/task.sum())),
        historical_whole_collision_band_free=dict(cells=int(confident_columns.sum()),fraction_of_task=float(confident_columns.sum()/task.sum())),
        oracle_free_voxel_visibility=dict(free_voxels=int(truefree.sum()),measured_ray_free_voxels=int(measured_free.sum()),
            measured_fraction=float(measured_free.sum()/truefree.sum()),height_band_m=[.06,1.30]),
        oracle_surface_visibility=dict(exposed_face_count=surface_total,observed_face_count=surface_seen,
            approximate_area_m2=surface_total*R*R,observed_area_m2=surface_seen*R*R,
            observed_fraction=float(surface_seen/surface_total) if surface_total else 0.,
            caveat='voxelized exposure, >=3 endpoint frames paired within one voxel; not exact surface/CAD or online completion'),
        actual_material_voxels_inside_visual_domain=int(material_in_domain.sum()))


def visual(task,blocked,grid,evidence):
    q=grid.query_2d();a=np.full((*SHAPE[:2],3),[239,241,242],np.uint8)
    a[task]=[102,112,126]
    a[task&(grid.support_hits>0)]=[158,213,205]
    a[task&q['known_free']]=[66,153,143]
    a[task&evidence.confirmed&q['known_free']]=[243,221,99]
    a[blocked]=[197,77,69]
    image=Image.fromarray(a.transpose(1,0,2)[::-1]).resize((1060,920),Image.NEAREST)
    page=Image.new('RGB',(1120,1040),'#eff2f2');page.paste(image,(30,60))
    d=ImageDraw.Draw(page);d.text((30,20),'OFFLINE ORACLE DIAGNOSTIC; independent sensor placements, NOT an executed route',fill='#173337')
    for y,text in [(990,'Red: guaranteed material column (cannot meet current free-column metric)'),
                   (1010,'Yellow: current strict metric; teal: true ray/ground observations; gray: unknown')]:
        d.text((30,y),text,fill='#173337')
    page.save(OUT/'coverage_semantics.png')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--stride',type=int,default=3,help='actual measured pattern subsampling; 1=full')
    parser.add_argument('--evaluate-saved',action='store_true',help='reevaluate declared view semantics using existing real-ray counters, no resampling')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.evaluate_saved:
        from exploration.view_coverage import ViewCoverage
        data=np.load(OUT/'masks.npz')
        report=json.loads((OUT/'report.json').read_text())
        view=ViewCoverage(fine_resolution=float(data['resolution']),observation_resolution=.10)
        result=view.check(data['view_task'],data['free_scan_counts'],data['hit_scan_counts'],
            now=float(report['stages'][-1]['scans'])*.1,boundary_trusted=True,task_fixed=True,
            occupied=data['hit_evidence'].astype(bool))
        comparison=report.setdefault('barrier_semantics_comparison',{})
        if 'prior_view_result' not in comparison:
            comparison['prior_view_result']=report['view_metric_after_oracle_scans']
        comparison['active_confirmed_boundary_view_result']=result.report()
        comparison['interpretation']='Boundary cell free/hit mixing is endpoint quantization, not cavity-free proof; any actual free INSIDE the cavity still rejects; no morphology or unknown navigation fill.'
        comparison['same_measured_counter_arrays']=True
        comparison['module_sha256']=hashlib.sha256((ROOT/'exploration/view_coverage.py').read_bytes()).hexdigest()
        report['view_metric_after_oracle_scans']=result.report()
        report['view_metric_after_oracle_scans']['boundary_note']='truth boundary supplied ONLY to offline diagnostic; not runtime room discovery'
        report['remaining_view_unknown_oracle_classification']=classify_unknown(data['truth_material'],data['view_task'],result.unknown_mask)
        model,state=load()
        report['raw_view_geometric_impossibility']=raw_view_material_bound(model,state,data['view_task'])
        (OUT/'report.json').write_text(json.dumps(plain(report),indent=2)+'\n')
        np.savez_compressed(OUT/'view_masks_revised_boundary.npz',view_task=data['view_task'],
            observed=result.observed_mask,inferred=result.inferred_mask,unknown=result.unknown_mask,
            origin=data['origin'],fine_resolution=data['resolution'],observation_resolution=.10)
        print(json.dumps(plain(comparison),indent=2),flush=True)
        return
    before=hashes();m,d=load();task=task_mask()
    material,blocked,per_body=material_geometry(m,d)
    irreducible=float(blocked.sum()*R*R)
    upper=1.-blocked.sum()/task.sum()
    assert upper<.97, 'Scene changed: do not assert impossibility without a valid lower bound'
    views,rejected=placements(m,d,args.quick)
    grid=VoxelMap(ORIGIN,R,SHAPE,robot_height=(.06,.63),support_radius=.12,outlier_cleanup=False)
    evidence=ObservationEvidence(SHAPE[:2],required_frames=3,baseline=.4)
    endpoint_frames=np.zeros(SHAPE,np.uint16)
    faces=face_masks(material,task)
    report=dict(scope='Offline evaluation only; no production changes or truth-guided navigation',
        version='2026-12-25',source_hashes=before,task_bounds_truth_m=BOUNDS,resolution_m=R,
        task_area_m2=float(task.sum()*R*R),
        geometry_impossibility=dict(guaranteed_nonfree_column_area_m2=irreducible,
            guaranteed_nonfree_column_count=int(blocked.sum()),
            correct_current_metric_maximum_upper_bound=float(upper),threshold=.97,
            impossible_under_accurate_map=bool(upper<.97),
            proof='Only full XY cell cross-sections contained in one convex contact BOX at z=.10/.30/.50/.60 count; other solids omitted, hence conservative obstacle-area lower bound',
            per_body_lower_bound_areas_m2=per_body),
        oracle_sampling=dict(accepted_static_poses=len(views),rejected_static_contacts=rejected,
            poses=views,frames_per_pose=3,stride=args.stride,
            NOT_executed_path=True,NOT_online_reachability_proof=True,
            NOT_observation_upper_bound_proof=True,
            caveat='Finite independent oracle placements diagnose metric mismatch; only the separate geometry bound is an impossibility proof'),
        stages=[])
    started=time.perf_counter();count=0
    for vi,pose in enumerate(views):
        initialize(m,d,pose)
        sensor=d.site('lidar').xpos.copy()
        for frame in range(3):
            dirs=mid360_pattern((vi*3+frame)*.1)[0][::args.stride]
            ranges,local=lidar(m,d,dirs)
            good=np.isfinite(ranges)
            world=local[good]@d.site('lidar').xmat.reshape(3,3).T+sensor
            count+=1;now=count*.1
            grid.update(world,sensor,base_pose=pose,stamp=now)
            idx=grid.world_to_grid(world);valid=grid._valid(idx)
            unique=np.unique(np.ravel_multi_index(idx[valid].T,SHAPE))
            flat=endpoint_frames.ravel();flat[unique]=np.minimum(flat[unique].astype(np.uint32)+1,65535)
            fresh=np.zeros(SHAPE[:2],bool)
            floor=world[abs(world[:,2])<=grid.floor_tolerance]
            ij=grid.world_to_grid(floor[:,:2]);ok=grid._valid(ij)
            fresh[tuple(ij[ok].T)]=True
            q=grid.query_2d()
            evidence.update(q['known_free']&fresh,pose[:2],multiview_mask=q['overhead'],now=now)
        if (vi+1)%max(1,len(views)//6)==0 or vi==len(views)-1:
            stage=summarize(grid,evidence,task,material,endpoint_frames,count,faces)
            stage['placements']=vi+1;report['stages'].append(stage)
            print('placements',vi+1,'/',len(views),'metric %.2f%%'%(100*stage['current_metric']['fraction']),
                  'rayfree %.2f%%'%(100*stage['oracle_free_voxel_visibility']['measured_fraction']),flush=True)
    # Evaluate the new view abstraction independently. This is a diagnostic
    # comparison only: the observed map is still built exclusively from rays.
    from exploration.view_coverage import ViewCoverage
    z=ORIGIN[2]+(np.arange(SHAPE[2])+.5)*R
    visual_task=task[:,:,None] & ((z>=.06)&(z<=1.30))[None,None,:]
    view=ViewCoverage(fine_resolution=R,observation_resolution=.10)
    result=view.check(visual_task,grid.free_scan_counts,grid.raw_hit_history,
        now=count*.1,boundary_trusted=True,task_fixed=True,occupied=grid.hits>0)
    report['view_metric_after_oracle_scans']=result.report()
    report['view_metric_after_oracle_scans']['boundary_note']='truth boundary supplied ONLY to offline diagnostic; not runtime room discovery'
    report['remaining_view_unknown_oracle_classification']=classify_unknown(material,visual_task,result.unknown_mask)
    report['raw_view_geometric_impossibility']=raw_view_material_bound(m,d,visual_task)
    report['seconds']=time.perf_counter()-started
    report['production_hashes_after']=hashes()
    report['production_files_changed_during_run']=[name for name in before if before[name]!=report['production_hashes_after'][name]]
    report['scene_unchanged']=all(before[n]==report['production_hashes_after'][n] for n in ['scene.xml','office.xml','robot/go2.xml','robot/sensors.xml'])
    assert report['scene_unchanged']
    (OUT/('quick_report.json' if args.quick else 'report.json')).write_text(json.dumps(plain(report),indent=2)+'\n')
    np.savez_compressed(OUT/('quick_masks.npz' if args.quick else 'masks.npz'),task=task,
        guaranteed_material_column=blocked,truth_material=material,
        strict_confirmed=evidence.confirmed&grid.query_2d()['known_free'],
        actual_ground_seen=grid.support_hits>0,ray_free=grid.free>0,
        hit_evidence=grid.hits>0,free_scan_counts=grid.free_scan_counts,
        hit_scan_counts=grid.raw_hit_history,view_task=visual_task,
        view_observed=result.observed_mask,view_inferred=result.inferred_mask,
        view_unknown=result.unknown_mask,origin=ORIGIN,resolution=R)
    visual(task,blocked,grid,evidence)
    print('Geometry maximum bound',upper,'report',OUT,flush=True)


if __name__=='__main__':main()
