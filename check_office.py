"""Geometry regression checks and ROS-compatible, uninflated 2-D occupancy map export."""
import argparse
import math
import numpy as np
from PIL import Image
import mujoco as mj

from run_office import (ROOT, WORLD, RIG, WIDTH, HEIGHT, load, stand, lidar,
                        mid360_pattern, rgbd, transform)

SOUTH, MID, NORTH = -3.32, 0., 3.33
WEST, EAST = -4.04, 3.44
ROUTES = {
    'loop': [(-3.72, SOUTH), (EAST, SOUTH), (EAST, NORTH), (WEST, NORTH),
             (WEST, SOUTH), (-3.72, SOUTH)],
    'cross': [(EAST, SOUTH), (EAST, MID), (WEST, MID), (WEST, NORTH)],
}


def bounds(m, d):
    """Conservative world-aligned bounds of each primitive, including rotated chairs."""
    R = d.geom_xmat.reshape(-1, 3, 3)
    center = d.geom_xpos + np.einsum('ijk,ik->ij', R, m.geom_aabb[:, :3])
    half = np.einsum('ijk,ik->ij', abs(R), m.geom_aabb[:, 3:])
    return center, half


def navigation_bounds(m, d):
    c, h = bounds(m, d)
    robot = np.isin(m.geom_group, (2, 3)) & (m.geom_contype != 0)
    span = np.linalg.norm(abs(c[robot, :2] - d.qpos[:2]) + h[robot, :2], axis=1).max()
    top = (c[robot, 2]+h[robot, 2]).max()
    assert top < .54 and span <= .41, (top, span)
    solid = (m.geom_group == 0) & (m.geom_contype != 0)
    obstacles = solid & (c[:, 2] - h[:, 2] < .54) & (c[:, 2] + h[:, 2] > .001)
    print(f'Standing envelope: radius <= {span:.4f} m, top {top:.4f} m')
    return c[obstacles, :2], h[obstacles, :2]


def export_map(c, h):
    # Cells touching the AABB projection of a static collision shape are occupied.
    # Rows of the saved PGM run from north to south. No robot footprint inflation.
    folder = ROOT / 'navigation'
    folder.mkdir(exist_ok=True)
    res = .025
    origin = np.array([-5.25, -4.55])
    nx, ny = np.rint(-2 * origin / res).astype(int)
    grid = np.full((ny, nx), 254, np.uint8)
    for lower, upper in zip(c-h, c+h):
        i, j = np.maximum(0, np.floor((lower-origin)/res).astype(int))
        u, v = np.minimum([nx, ny], np.ceil((upper-origin)/res).astype(int))
        grid[j:v, i:u] = 0
    grid[[0,-1],:] = 0
    grid[:,[0,-1]] = 0
    Image.fromarray(grid[::-1]).save(folder / 'office.pgm')
    (folder / 'office.yaml').write_text(
        f'image: office.pgm\nresolution: {res}\norigin: [{origin[0]}, {origin[1]}, 0.0]\n'
        'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n', encoding='utf-8')
    for name, path in ROUTES.items():
        np.savetxt(folder / (name+'.csv'), path, delimiter=',', fmt='%.3f',
                   header='x_m,y_m', comments='')


def check_pose(m, d, xy, yaw):
    d.qpos[:2] = xy
    d.qpos[3:7] = (math.cos(yaw/2), 0, 0, math.sin(yaw/2))
    mj.mj_forward(m, d)
    contacts = {tuple(sorted([m.geom(ct.geom1).name, m.geom(ct.geom2).name])) for ct in d.contact}
    assert d.ncon == 4 and contacts == {(f,'floor') for f in ('FL','FR','RL','RR')}, (xy, contacts)


def check_route(m, d, c, h, path):
    count, closest, yaw = 0, np.inf, 0.
    for p, q in zip(np.array(path[:-1]), np.array(path[1:])):
        delta = q-p
        assert np.count_nonzero(delta) == 1, 'Only axis-aligned reference segments are supported'
        gaps = np.maximum(0., abs(c-(p+q)/2) - h - abs(delta)/2)
        closest = min(closest, np.linalg.norm(gaps, axis=1).min())
        next_yaw = math.atan2(delta[1], delta[0])
        angle = (next_yaw-yaw+np.pi) % (2*np.pi)-np.pi
        for a in np.linspace(yaw, yaw+angle, math.ceil(abs(angle)/math.radians(5))+1):
            check_pose(m,d,p,a)
            count += 1
        yaw = next_yaw
        for pt in np.linspace(p, q, math.ceil(np.linalg.norm(delta)/.05)+1):
            check_pose(m,d,pt,yaw)
            count += 1
    assert closest > .41, closest
    print(f'{count} poses with only foot contacts, min centreline to obstacle AABB: {closest:.3f} m')


def check_rig(d):
    base = transform(d.body('base_link'))
    scan = transform(d.site('lidar'))
    body = transform(d.site('mid360_imu'))
    color = transform(d.cam('realsense'), True)
    for target, source, key in [(base, scan, 'T_base_from_lidar'),
                                (base, body, 'T_base_from_body'),
                                (body, scan, 'T_body_from_lidar'),
                                (base, color, 'T_base_from_camera_optical'),
                                (color, scan, 'T_camera_optical_from_lidar')]:
        np.testing.assert_allclose(np.linalg.solve(target, source), RIG[key], atol=1e-9, rtol=0)


def check_sensors(m, d, render):
    check_rig(d)
    dirs, lines, ts = mid360_pattern(0)
    assert set(lines) == {0,1,2,3} and len(ts) == len(dirs) > 15000
    assert np.all(ts[1:] >= ts[:-1]) and 90e6 < ts[-1] < 110e6
    assert not np.array_equal(dirs, mid360_pattern(.1)[0])
    ranges, points = lidar(m, d)
    assert ranges.shape == (len(dirs),) and np.isfinite(points).all()
    assert np.allclose(points, dirs*ranges[:, None])
    assert np.allclose(np.linalg.norm(points, axis=-1), ranges)
    world_axes = np.array([[-1.,0,0],[0,-1.,0],[0,0,-1.],[0,0,1.]])
    distances, _ = lidar(m, d, world_axes @ d.site('lidar').xmat.reshape(3,3))
    x,y,z = d.site('lidar').xpos
    assert np.allclose(distances,[5.1+x,4.4+y,z,3.1-z]), distances
    # Local forward must point down 30 degrees, striking the floor at twice the height.
    forward, _ = lidar(m,d,np.array([[1.,0,0]]))
    assert np.isclose(forward[0], 2*z)
    print(f'MID-360: {ranges.size} returns, four world axes and tilted forward ray verified')
    if not render: return
    with mj.Renderer(m, height=HEIGHT, width=WIDTH, max_geom=5000) as renderer:
        rgb, depth, K = rgbd(m, d, renderer)
    assert rgb.shape == (480,640,3) and depth.shape == (480,640)
    T = transform(d.cam('realsense'), True)
    errors = []
    for u,v in [(320,245),(319,337),(28,445),(600,457),(377,320),(320,50),
                (100,220),(533,234),(100,90),(601,120),(375,95)]:
        # A normalized geometric ray returns radial range, not camera Z.
        v_cam = np.linalg.solve(K, [u,v,1])
        scale = np.linalg.norm(v_cam)
        ray = np.ascontiguousarray(T[:3,:3] @ v_cam / scale)
        length = mj.mj_ray(m,d,d.cam('realsense').xpos,ray,WORLD,1,-1,np.empty(1,np.int32))
        errors.append(abs(depth[v,u]-length/scale))
        assert errors[-1] < .002, (u,v,depth[v,u],length/scale)
    print(f'D435i RGB-aligned depth: {len(errors)} rays, max renderer error {max(errors)*1e3:.3f} mm')
    # Project simulated LiDAR points using the original board calibration, *not* MuJoCo poses.
    C = np.asarray(RIG['T_camera_optical_from_lidar'])
    optical = points @ C[:3,:3].T + C[:3,3]
    pixels = optical[optical[:,2] > .1] @ K.T
    uv = np.rint(pixels[:,:2]/pixels[:,2:3]).astype(int)
    visible = np.all((uv >= 0) & (uv < [WIDTH, HEIGHT]), axis=1)
    u,v = uv[visible].T
    delta = abs(depth[v,u] - pixels[visible,2])
    # Different viewpoints can cause occlusions; do not require equality on edges.
    assert len(delta) > 500 and np.mean(delta < .03) > .90
    print(f'LiDAR to RGB: {(delta < .03).sum()}/{len(delta)} projected points within 3 cm')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render', action='store_true', help='also test OpenGL depth')
    parser.add_argument('--export-map', action='store_true')
    args = parser.parse_args()
    assert mj.MjModel.from_xml_path(str(ROOT / 'office.xml')).nq == 0
    m,d = load()
    assert m.nq == 19 and m.nu == 12
    check_sensors(m, d, args.render)
    c,h = navigation_bounds(m,d)
    for name, path in ROUTES.items():
        print(name, end=': ')
        check_route(m,d,c,h,path)
    mj.mj_resetDataKeyframe(m,d,m.key('home').id)
    for _ in range(round(5 / m.opt.timestep)):
        stand(m,d)
        assert .24 < d.qpos[2] < .31 and abs(d.qpos[3]) > .99
    mj.mj_forward(m, d)
    assert d.ncon == 4 and np.isfinite(d.qpos).all()
    check_rig(d)
    g_local = d.site('mid360_imu').xmat.reshape(3,3).T @ (-m.opt.gravity)
    np.testing.assert_allclose(d.sensor('mid360_accel').data, g_local, atol=.1)
    assert np.linalg.norm(d.sensor('mid360_gyro').data) < .01
    print(f'PD standing: {d.time:.1f} s, z = {d.qpos[2]:.4f} m, IMU orientation verified')
    if args.export_map: export_map(c,h)


if __name__ == '__main__': main()
