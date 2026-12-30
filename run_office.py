"""View the office or acquire simulated RGB-D and LiDAR at the same MuJoCo state."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
RIG = json.loads((ROOT / 'robot/calibration.json').read_text(encoding='utf-8'))
WIDTH, HEIGHT = RIG['resolution']
VIEWS = ('desks', 'entrance_aisle', 'wide', 'overhead', 'go2_start', 'realsense')
# 0: environment, 1: details, 2/3: robot and payload, 4: ceiling.
WORLD = np.array([1, 1, 0, 0, 1, 0], dtype=np.uint8)


def load():
    model = mj.MjModel.from_xml_path(str(ROOT / 'scene.xml'))
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key('home').id)
    mj.mj_forward(model, data)
    return model, data


def stand(model, data):
    """Simple torque PD example for the original 12 motors, not a walking policy."""
    qref = model.key('home').qpos[7:]
    torque = 65 * (qref - data.qpos[7:]) - 2.4 * data.qvel[6:]
    data.ctrl[:] = np.clip(torque, *model.actuator_ctrlrange.T)
    mj.mj_step(model, data)


@lru_cache(maxsize=1)
def _scan_bank():
    with np.load(ROOT / 'robot/mid360.npz', allow_pickle=False) as bank:
        a, b = bank['angles'].astype(float).T * 1e-4
        xyz = np.column_stack((np.cos(b)*np.cos(a), np.cos(b)*np.sin(a), np.sin(b)))
        frames = bank['starts'], xyz, bank['line'], bank['offset_ns']
        for array in frames:
            array.setflags(write=False)
        return frames


def mid360_pattern(sim_time):
    """Recorded bearings, laser IDs and relative packet times; no recorded ranges."""
    starts, xyz, line, offset_ns = _scan_bank()
    index = int(np.floor(sim_time * RIG['lidar_hz'] + 1e-9)) % (len(starts)-1)
    sweep = slice(starts[index], starts[index+1])
    return xyz[sweep], line[sweep], offset_ns[sweep]


def rays(channels=1, columns=360, elevation=(-15., 15.)):
    """Optional regular diagnostic grid, in the *tilted* local lidar frame."""
    az = np.arange(columns) * (2 * np.pi / columns)
    el = np.deg2rad(np.linspace(*elevation, channels)) if channels > 1 else np.array([0.])
    a, b = np.meshgrid(az, el)
    return np.stack((np.cos(b)*np.cos(a), np.cos(b)*np.sin(a), np.sin(b)), axis=-1)


def lidar(model, data, directions=None, max_range=50.):
    """Trace a snapshot in the moving livox_frame. By default use a recorded MID-360 sweep."""
    if directions is None:
        directions = mid360_pattern(data.time)[0]
    site = data.site('lidar')
    R = site.xmat.reshape(3, 3)
    vectors = np.ascontiguousarray(directions.reshape(-1, 3) @ R.T, dtype=np.float64)
    # MuJoCo 3.2.3's mj_multiRay can cull nearby large boxes (including walls)
    # at oblique angles. Use the exact single-ray query for this indoor scene.
    hit = np.empty(1, dtype=np.int32)
    origin = site.xpos
    ranges = np.fromiter((mj.mj_ray(model, data, origin, v, WORLD, 1, -1, hit)
                          for v in vectors), dtype=np.float64, count=len(vectors))
    ranges[(ranges < .10) | (ranges > max_range)] = np.nan
    ranges = ranges.reshape(directions.shape[:-1])
    return ranges, directions * ranges[..., None]


def rgbd(model, data, renderer):
    """Aligned RGB, metric optical-axis depth, intrinsics (u right, v down, Z forward)."""
    if (renderer.width, renderer.height) != (WIDTH, HEIGHT):
        raise ValueError(f'D435i aligned RGB-D needs a {WIDTH}x{HEIGHT} renderer')
    opt = mj.MjvOption()
    opt.geomgroup[:] = WORLD
    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera='realsense', scene_option=opt)
    color = renderer.render().copy()
    renderer.enable_depth_rendering()
    try:
        depth = renderer.render().copy()
    finally:
        renderer.disable_depth_rendering()
    depth[(depth < .10) | (depth > 10)] = np.nan
    # The measured off-centre pinhole projection is encoded in sensors.xml.
    return color, depth, np.array(RIG['K'])


def transform(frame, optical=False):
    T = np.eye(4)
    T[:3, 3] = frame.xpos
    T[:3, :3] = frame.xmat.reshape(3, 3)
    if optical:  # MuJoCo camera -> optical frame
        T[:3, 1:3] *= -1
    return T


def sample(model, data, folder):
    folder.mkdir(exist_ok=True, parents=True)
    with mj.Renderer(model, height=HEIGHT, width=WIDTH, max_geom=5000) as renderer:
        color, depth, K = rgbd(model, data, renderer)
    directions, lines, offsets = mid360_pattern(data.time)
    ranges, xyz = lidar(model, data, directions)
    np.savez_compressed(folder / 'sensors.npz', time=data.time, rgb=color, depth_m=depth, K=K,
                        D=RIG['D'], lidar_xyz=xyz, ranges_m=ranges, line=lines, offset_ns=offsets,
                        fastlio_range_mask=np.isfinite(ranges) & (ranges > RIG['fastlio_blind_m']),
                        T_world_lidar=transform(data.site('lidar')),
                        T_world_optical=transform(data.cam('realsense'), True),
                        T_world_body=transform(data.site('mid360_imu')),
                        T_world_base=transform(data.body('base_link')))
    Image.fromarray(color).save(folder / 'rgb.png')
    mm = np.rint(np.nan_to_num(depth) * 1000).astype(np.uint16)
    Image.fromarray(mm).save(folder / 'depth_mm.png')
    print(f'{folder}: depth {depth.shape}, median {np.nanmedian(depth):.2f} m; '
          f'LiDAR {np.isfinite(ranges).sum()}/{ranges.size} returns')
    return color, depth, ranges, xyz


def previews(model, data):
    folder = ROOT / 'previews'
    folder.mkdir(exist_ok=True)
    old_samples = model.vis.quality.offsamples
    model.vis.quality.offsamples = 4
    try:
        renderer = mj.Renderer(model, height=1080, width=1920, max_geom=5000)
    finally:
        model.vis.quality.offsamples = old_samples
    with renderer as r:
        for name in VIEWS:
            if name == 'realsense': continue
            r.update_scene(data, camera=name)
            image = Image.fromarray(r.render())
            image.save(folder / (name+'.jpg'), quality=94, subsampling=0)
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.lookat[:] = data.body('base_link').xpos + [.055, 0, -.046]
    camera.distance, camera.azimuth, camera.elevation = 1.01, 125, -17
    with mj.Renderer(model, height=900, width=1200, max_geom=5000) as r:
        r.update_scene(data, camera=camera)
        Image.fromarray(r.render()).save(folder/'rig.jpg', quality=95)
    with mj.Renderer(model, height=HEIGHT, width=WIDTH, max_geom=5000) as r:
        color, _, _ = rgbd(model, data, r)
        Image.fromarray(color).save(folder / 'realsense.jpg', quality=95, subsampling=0)
    print('Views:', folder)


def view(model, data, camera):
    from mujoco import viewer
    key = [camera]
    def choose(k):
        if ord('0') <= k <= ord('6'):
            key[0] = (('free',) + VIEWS)[k-ord('0')]
    print('0 free | 1 desks | 2 entrance | 3 wide | 4 overhead | 5 Go2 | 6 RealSense')
    with viewer.launch_passive(model, data, key_callback=choose) as win:
        while win.is_running():
            t0 = time.perf_counter()
            with win.lock():
                if key[0] is not None:
                    name = key[0]
                    key[0] = None
                    win.opt.geomgroup[:] = WORLD if name == 'realsense' else [1,1,1,0,0,0]
                    if name == 'free':
                        win.cam.type = mj.mjtCamera.mjCAMERA_FREE
                        win.cam.lookat[:] = (0, 0, .5)
                        win.cam.distance, win.cam.azimuth, win.cam.elevation = 12, 90, -77
                    else:
                        win.cam.type = mj.mjtCamera.mjCAMERA_FIXED
                        win.cam.fixedcamid = model.camera(name).id
                # Recover the standing keyframe after a viewer reset.
                if data.time == 0 and np.allclose(data.qpos, model.qpos0):
                    mj.mj_resetDataKeyframe(model, data, model.key('home').id)
                for _ in range(8): stand(model, data)
            win.sync()
            time.sleep(max(0., 8 * model.opt.timestep - (time.perf_counter()-t0)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', action='store_true', help='write synchronous RGB-D and LiDAR')
    parser.add_argument('--preview', action='store_true', help='render the six fixed views')
    parser.add_argument('--camera', choices=VIEWS+('free',), default='desks')
    args = parser.parse_args()
    m, d = load()
    if args.sample: sample(m, d, ROOT / 'samples')
    if args.preview: previews(m, d)
    if not args.sample and not args.preview: view(m, d, args.camera)
