"""Offline only. Build a finite D435i first-hit reference independent of the route.

The only run input used to construct the lattice is the initial FAST-LIO SE(2)
pose. No ICP, tolerance dilation, LiDAR returns or navigation permissions.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mapping.camera_sensor import CameraSensor
from run_office import load
from tests.coverage_feasibility import initialize, static_safe

OUT = ROOT/'tests/camera_audit_results'
RES = .10
FRAMES = 3


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(start, *, loader=load, out=OUT, fixture=None):
    model, data = loader()
    sensor = CameraSensor(model, data)
    home = model.key('home').qpos[:2].copy()
    c, s = math.cos(start[2]), math.sin(start[2])
    rot = np.array([[c, -s], [s, c]])
    floor, surfaces, accepted = set(), set(), []
    rejected = 0
    # Full 360 degrees in 30-degree increments. Each ray is admitted once
    # at its true first hit, even when only a single pose can see a cell.
    for x in np.arange(-4.5, 4.51, 1.5):
        for y in np.arange(-3.6, 3.61, 1.2):
            for yaw in np.arange(12)*math.pi/6:
                pose = (x, y, yaw)
                initialize(model, data, pose)
                if not static_safe(model, data):
                    rejected += 1
                    continue
                accepted.append(pose)
                T, optical = sensor.sample()
                base = optical @ T[:3, :3].T + T[:3, 3]
                world = base @ data.body('base_link').xmat.reshape(3, 3).T + data.body('base_link').xpos
                world[:, :2] = (world[:, :2]-home) @ rot.T + start[:2]
                ground = np.abs(world[:, 2]) <= 1e-5
                ids = np.floor(world / RES).astype(int)
                floor.update(map(tuple, ids[ground, :2]))
                surfaces.update(map(tuple, ids[~ground]))
    xy = np.array(sorted(floor), dtype=int)
    xyz = np.array(sorted(surfaces), dtype=int)
    # Offline strata only. No tabletop identity or mask leaves this script.
    p = ((xy+.5)*RES - start[:2]) @ rot + home
    desk = np.zeros(len(p), bool)
    for i in range(model.ngeom):
        if not model.geom(i).name.startswith('desktop_'):
            continue
        local = (p-data.geom_xpos[i, :2]) @ data.geom_xmat[i].reshape(3, 3)[:2, :2]
        desk |= (np.abs(local) <= model.geom_size[i, :2]).all(axis=1)
    spec = dict(mujoco=mj.__version__, accepted=len(accepted), rejected=rejected,
                sampled_rays=sensor.rays_cast, valid_endpoints=sensor.valid_endpoints,
                resolution_m=RES, poses=np.asarray(accepted).tolist(),
                K=sensor.K.tolist(), samples=[sensor.columns, sensor.rows],
                range_m=[sensor.min_range, sensor.max_range],
                initial_estimate=start.tolist(), initial_truth_xy=home.tolist(),
                sources={name:sha(ROOT/name) for name in (
                    'scene.xml','office.xml','robot/go2.xml','robot/sensors.xml',
                    'mapping/camera_sensor.py','tests/coverage_feasibility.py','tests/camera_reference.py')})
    fingerprint = hashlib.sha256(xy.astype('<i8').tobytes()+xyz.astype('<i8').tobytes()
                                 +desk.tobytes()).hexdigest()
    if fixture is not None:
        spec['fixture'] = fixture
        spec['sources']['mapping/sim_layout.py'] = sha(ROOT/'mapping/sim_layout.py')
    spec['target_sha256'] = fingerprint
    np.savez_compressed(out/(fingerprint+'.npz'), floor=xy, surface=xyz, desk=desk)
    (out/(fingerprint+'.json')).write_text(json.dumps(spec, indent=2)+'\n')
    return xy, xyz, desk, fingerprint


def score(targets, seen):
    n = len(targets)
    result = dict(targets=n, matched=int(seen.sum()), missing=n-int(seen.sum()),
                  fraction=float(seen.mean()) if n else None)
    if n and not seen.all():
        missing = targets[~seen]
        ids = missing-missing.min(axis=0)
        mask = np.zeros(tuple(ids.max(axis=0)+1), bool)
        mask[tuple(ids.T)] = True
        labels, count = ndi.label(mask)
        result.update(components=count, largest_cells=int(np.bincount(labels.ravel())[1:].max()))
    else:
        result.update(components=0, largest_cells=0)
    return result


def evaluate(folder, ref, file='camera_coverage.npz', *, out=OUT):
    floor, surface, desk, fingerprint = ref
    run = json.loads((folder/'exploration.json').read_text())
    with np.load(folder/file, allow_pickle=False) as camera:
        meta = json.loads(str(camera['metadata_json']))
        if (meta['required_frames'] != FRAMES or float(camera['resolution']) != RES
                or np.any(camera['origin']) or meta['lidar_counts_as_camera']):
            raise ValueError('Incompatible camera contract')
        votes = dict(zip(map(tuple, camera['cells']), camera['counts']))
        # Preserve old runs' coarse Z band as a separate comparable proxy.
        # Never add votes across bins or borrow a vote from an adjacent XY cell.
        floor_ok = np.array([max(votes.get((i,j,-1),0), votes.get((i,j,0),0)) >= FRAMES
                             for i,j in floor])
        surface_ok = np.array([votes.get(tuple(cell),0) >= FRAMES for cell in surface])
        split = None
        if 'floor_counts' in camera:
            fc = dict(zip(map(tuple, camera['cells']), camera['floor_counts']))
            sf = dict(zip(map(tuple, camera['cells']), camera['nonfloor_counts']))
            f = np.array([max(fc.get((i,j,-1),0), fc.get((i,j,0),0)) >= FRAMES for i,j in floor])
            q = np.array([sf.get(tuple(cell),0) >= FRAMES for cell in surface])
            split = dict(floor=score(floor,f), under_desks=score(floor[desk],f[desk]),
                         nonfloor=score(surface,q), all_matched=bool(f.all() and q.all()))
    result = dict(run=folder.name, evidence=file, evidence_sha256=sha(folder/file),
                  reference_sha256=fingerprint, evaluation_only=True, frames=meta['frames'],
                  finite_static_reference=True, reachable_path_proven=False,
                  diagnostic_band_proxy=dict(floor=score(floor,floor_ok),
                      under_desks=score(floor[desk],floor_ok[desk]),nonfloor=score(surface,surface_ok)),
                  height_separated=split, run_state=run['run_state'], home_reached=run.get('home_reached'),
                  physics=run.get('physics_evaluation'), estimated_m=run['distance_estimated_m'])
    name = folder.name + ('_departure' if file != 'camera_coverage.npz' else '')
    (out/(name+'.json')).write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    if out == OUT:
        print(name, fingerprint[:12], result['diagnostic_band_proxy'], split, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    refs = {}
    for folder in args.runs:
        with np.load(folder/'exploration_map.npz', allow_pickle=False) as data:
            start = data['trajectory'][0,1:4]
        if tuple(start) not in refs:
            refs[tuple(start)] = reference(start)
        evaluate(folder, refs[tuple(start)])
        if (folder/'camera_at_return.npz').exists():
            evaluate(folder, refs[tuple(start)], 'camera_at_return.npz')


if __name__ == '__main__':
    main()
