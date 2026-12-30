"""Independent OFFLINE view evaluation against real-ray oracle reference scans.

Never imported by planning. The reference was generated with independently
initialized collision-free poses, not a claimed executable route. It is a finite
reference of externally observable bins, not omniscient continuous visibility.
Scene truth is used only here to identify actual free vs material and to align
the declared initial pose, never supplied to the autonomous controller.
"""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def largest_blind(mask,resolution):
    labels,n=ndi.label(mask,structure=np.ones((3,3,3),bool))
    if not n:return {'volume_m3':0.,'ball_upper_diameter_m':0.}
    area=float(np.bincount(labels.ravel())[1:].max()*resolution**3)
    diameter=0.
    for i,sl in enumerate(ndi.find_objects(labels),1):
        region=np.pad(labels[sl]==i,1)
        radius=float(ndi.distance_transform_edt(region).max()*resolution)
        diameter=max(diameter,2*(radius-resolution/2+np.sqrt(3)*resolution/2))
    return {'volume_m3':area,'ball_upper_diameter_m':diameter}


def evaluate(folder,tolerance=.075):
    folder=Path(folder);run=json.loads((folder/'exploration.json').read_text())
    data=np.load(folder/'view_evidence.npz')
    ref=np.load(ROOT/'tests/coverage_feasibility_results/masks.npz')
    r=float(ref['resolution']);origin=ref['origin'];rr=float(data['fine_resolution'])
    start=np.asarray(run['config'].get('evaluation_initial_base',[-3.72,-3.32]),float)
    # This independently known initial alignment is an EVALUATION input only.
    # Runtime uses LIO, not this transform; no iterative truth-fitting of a bad map.
    trajectory=np.load(folder/'exploration_map.npz')['trajectory']
    pose0=trajectory[0,1:4];angle=-pose0[2];c,s=np.cos(angle),np.sin(angle)
    R=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    translation=np.r_[start,0.] - R@np.r_[pose0[:2],0.]
    counts=data['view_return_counts']
    returns=np.argwhere(counts>=3)
    observed=(data['origin']+(returns+.5)*rr)@R.T+translation
    tree=cKDTree(observed) if len(observed) else None
    height_band=run['config'].get('view_height_band_m',[.06,1.3])
    zlo=origin[2]+np.arange(ref['truth_material'].shape[2])*r
    band=(zlo<height_band[1]-1e-9)&(zlo+r>height_band[0]+1e-9)
    reference_task=ref['task'][:,:,None]&band[None,None,:]
    reference=(ref['hit_scan_counts']>=3)&reference_task
    cells=np.argwhere(reference)
    positions=origin+(cells+.5)*r
    distances=np.full(len(cells),np.inf) if tree is None else tree.query(positions)[0]
    seen=distances<=tolerance
    missed=np.zeros(reference.shape,bool);missed[tuple(cells[~seen].T)]=True
    # True-free reference bins: a coarse physical bin is accounted only if a
    # real qualified source free voxel lies nearby. Do not use inferred material.
    free_ref=(ref['free_scan_counts']>=3)&~ref['truth_material']&reference_task
    step=2
    q=np.argwhere(data['free_scan_counts']>=3)
    world=(data['origin']+(q+.5)*rr)@R.T+translation
    ids=np.floor((world-origin)/r).astype(int)
    valid=((ids>=0)&(ids<np.asarray(free_ref.shape))).all(axis=1)
    actual_free=np.zeros(free_ref.shape,bool);actual_free[tuple(ids[valid].T)]=True
    # Exactly one fine voxel tolerance for LIO/grid quantization; report it.
    actual_free=ndi.maximum_filter(actual_free,size=3,mode='constant')
    free_seen=free_ref&actual_free
    ground_ref=ref['actual_ground_seen']&ref['task']
    g=np.argwhere(data['ground_hits']>=3)
    gp=data['origin'][:2]+(g+.5)*rr
    gp=np.column_stack((gp,np.zeros(len(gp))))@R.T+translation
    gi=np.floor((gp[:,:2]-origin[:2])/r).astype(int)
    good=((gi>=0)&(gi<np.asarray(ground_ref.shape))).all(axis=1)
    ground=np.zeros(ground_ref.shape,bool);ground[tuple(gi[good].T)]=True
    ground=ndi.maximum_filter(ground,size=3,mode='constant')
    factor=max(1,int(round(float(data['observation_resolution'])/r)))
    def pool2(mask):
        padded=np.pad(mask,[(0,(-n)%factor) for n in mask.shape])
        nx,ny=padded.shape
        return padded.reshape(nx//factor,factor,ny//factor,factor).any(axis=(1,3))
    ground_reference_bins=pool2(ground_ref);ground_seen_bins=pool2(ground)
    result=dict(run=str(folder),evaluation_only=True,planner_had_reference=False,
        evaluation_version='v2_matching_declared_height_band',reference_height_band_m=height_band,
        reference_scope='137 independently initialized collision-free static sensor poses; NOT an executed route or continuous visibility upper bound',
        production_view=run.get('view_coverage'),
        surface=dict(reference_voxels=len(cells),matched_voxels=int(seen.sum()),
            matched_fraction=float(seen.mean()) if len(seen) else 0.,distance_tolerance_m=tolerance,
            important_missed=largest_blind(missed,r)),
        actual_free=dict(reference_voxels=int(free_ref.sum()),matched_voxels=int(free_seen.sum()),
            matched_fraction=float(free_seen.sum()/max(1,free_ref.sum())),one_voxel_alignment_tolerance_m=r,
            missed=largest_blind(free_ref&~actual_free,r)),
        actual_ground=dict(reference_cells=int(ground_ref.sum()),matched_cells=int((ground_ref&ground).sum()),
            matched_fraction=float((ground_ref&ground).sum()/max(1,ground_ref.sum())),
            declared_view_bin_resolution_m=float(data['observation_resolution']),
            declared_view_reference_bins=int(ground_reference_bins.sum()),
            declared_view_matched_bins=int((ground_reference_bins&ground_seen_bins).sum()),
            declared_view_matched_fraction=float((ground_reference_bins&ground_seen_bins).sum()/max(1,ground_reference_bins.sum())),
            source_fine_cell_requires_at_least_three_distinct_ground_frames=True),
        initial_alignment=dict(base_xy=start.tolist(),rotation_yaw_rad=angle,translation=translation.tolist()),
        physical_evaluation=run.get('physics_evaluation'))
    np.savez_compressed(folder/'view_evaluation_masks.npz',origin=origin,resolution=r,
        surface_reference=reference,surface_matched=reference&~missed,
        free_reference=free_ref,free_matched=free_seen,
        ground_reference=ground_ref,ground_matched=ground_ref&ground,
        material_at_30cm=ref['truth_material'][:,:,int(round((.30-origin[2])/r))],
        reference_task=ref['task'])
    result['evaluation_masks_file']='view_evaluation_masks.npz'
    (folder/'view_evaluation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='production_view'},indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run');p.add_argument('--surface-tolerance',type=float,default=.075)
    a=p.parse_args();evaluate(a.run,a.surface_tolerance)
