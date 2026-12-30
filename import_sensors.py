"""Optional offline import: read calibrated poses and MID-360 ray directions from go2_explore.

No ROS runtime or device access. The exported scan bank contains no raw image, scene
range, reflectivity or absolute timestamp. The source project is never modified.
"""
import argparse
import json
from pathlib import Path
import sqlite3
import struct

import numpy as np
import yaml

OUT = Path(__file__).resolve().parent / 'robot'
BAG = 'calibration/fast_calib/raw/scene04/scene04_0.db3'
# livox_ros_driver2/msg/CustomPoint: offset_time, x,y,z, reflectivity, tag, line, CDR pad.
POINT = np.dtype([('t', '<u4'), ('xyz', '<f4', 3), ('intensity', 'u1'),
                  ('tag', 'u1'), ('line', 'u1'), ('pad', 'u1')])


def decode_livox(blob):
    if blob[:4] != b'\x00\x01\x00\x00':
        raise ValueError('Expected little-endian XCDR1 CustomMsg')
    buf = memoryview(blob)[4:]
    n = struct.unpack_from('<I', buf, 8)[0]
    if bytes(buf[12:12+n]) != b'livox_frame\0':
        raise ValueError('Unexpected frame_id (expected livox_frame)')
    start = (12+n+7) // 8 * 8  # align uint64 timebase after Header
    _, count, _, size = struct.unpack_from('<QIB3xI', buf, start)
    raw = buf[start+20:]
    if count != size or len(raw) not in (size*20-1, size*20):
        raise ValueError('Unexpected CustomMsg point layout')
    p = np.frombuffer(bytes(raw)+b'\0', dtype=POINT, count=count)
    xyz = p['xyz'].astype(float)
    r = np.linalg.norm(xyz, axis=1)
    valid = np.flatnonzero(np.isfinite(r) & (r > .10))
    # The driver can interleave packets: sort paired directions, lines and relative times together.
    idx = valid[np.argsort(p['t'][valid], kind='stable')]
    unit = xyz[idx] / r[idx, None]
    angles = np.column_stack((np.arctan2(unit[:,1], unit[:,0]), np.arcsin(unit[:,2])))
    if len(idx) < 10000 or set(p['line'][idx]) != {0,1,2,3}:
        raise ValueError('Incomplete MID-360 scan')
    return np.rint(angles * 1e4).astype(np.int16), p['line'][idx], p['t'][idx]


def scan_bank(bag, count=20):
    uri = bag.resolve().as_uri() + '?mode=ro&immutable=1'
    db = sqlite3.connect(uri, uri=True)
    try:
        rows = db.execute('''SELECT m.data FROM messages m JOIN topics t ON m.topic_id=t.id
            WHERE t.name='/livox/lidar' AND t.type='livox_ros_driver2/msg/CustomMsg'
            AND t.serialization_format='cdr' ORDER BY m.id LIMIT ? OFFSET 1''', (count,))
        scans = [decode_livox(blob) for (blob,) in rows]
    finally:
        db.close()
    if len(scans) != count:
        raise ValueError('Not enough lidar packets in the reference recording')
    starts = np.cumsum([0] + [len(s[0]) for s in scans])
    return dict(starts=starts, angles=np.concatenate([s[0] for s in scans]),
                line=np.concatenate([s[1] for s in scans]), offset_ns=np.concatenate([s[2] for s in scans]))


def fmt(v):
    return ' '.join(f'{x:.16g}' for x in v)


def rig_xml(rig):
    mount = np.array(rig['T_base_from_mount'])
    rgb = np.array(rig['T_base_from_camera_optical'])
    w, h = rig['resolution']
    K = np.array(rig['K'])
    # MuJoCo's frustum centre is an offset, not absolute OpenCV pixel coordinates.
    shift = [(w-1)/2 - K[0,2], K[1,2] - (h-1)/2]
    # The shell is +X forward, +Y left, +Z up. Camera looks down local -Z with +Y up.
    # A common arbitrary metric scale for focal and sensor size cancels in projection.
    return f'''<mujocoinclude>
  <!-- From robot_mount and camera_lidar. Geometry and inertias approximate the housings. -->
  <geom name="sensor_bracket" type="box" pos=".139 0 .093" size=".038 .036 .033" mass="0" group="2" rgba=".12 .14 .16 1"/>
  <body name="lidar_mount" pos="{fmt(mount[:3,3])}" xyaxes="{fmt(mount[:3,0])} {fmt(mount[:3,1])}">
    <inertial pos="0 0 .024" mass=".30" diaginertia=".00049 .00049 .00034"/>
    <site name="lidar" pos="{fmt(rig['lidar_in_mount'])}" size=".002" rgba="0 0 0 0"/>
    <site name="mid360_imu" pos="{fmt(rig['imu_in_mount'])}" size=".002" rgba="0 0 0 0"/>
    <geom type="box" pos="0 0 -.004" size=".035 .035 .004" mass="0" group="2" rgba=".14 .16 .18 1"/>
    <geom type="box" pos="0 0 .015" size=".0325 .0325 .015" mass="0" group="2" rgba=".79 .80 .81 1"/>
    <geom type="cylinder" pos="0 0 .0445" size=".0315 .0145" mass="0" group="2" rgba=".055 .083 .107 1"/>
    <geom type="cylinder" pos="0 0 .059" size=".030 .001" mass="0" group="2" rgba=".17 .19 .22 1"/>
  </body>
  <body name="depth_mount" pos="{fmt(rgb[:3,3])}" xyaxes="{fmt(rgb[:3,2])} {fmt(-rgb[:3,0])}">
    <inertial pos="-.014 -.035 -.006" mass=".08" diaginertia=".000065 .000015 .000061"/>
    <camera name="realsense" xyaxes="0 -1 0 0 0 1" resolution="{w} {h}" sensorsize="{w/100} {h/100}"
            focalpixel="{K[0,0]} {K[1,1]}" principalpixel="{fmt(shift)}"/>
    <geom type="box" pos="-.028 -.035 -.008" size=".013 .028 .010" mass="0" group="2" rgba=".15 .17 .18 1"/>
    <geom type="box" pos="-.014 -.035 0" size=".012 .045 .0125" mass="0" group="2" rgba=".80 .81 .81 1"/>
    <geom type="box" pos="-.002 -.035 0" size=".001 .044 .0105" mass="0" group="2" rgba=".07 .08 .10 1"/>
    <geom type="cylinder" fromto="-.002 0 0 0 0 0" size=".005" mass="0" group="2" rgba=".14 .29 .36 1"/>
    <geom type="cylinder" fromto="-.002 -.018 0 0 -.018 0" size=".005" mass="0" group="2" rgba=".14 .29 .36 1"/>
    <geom type="cylinder" fromto="-.002 -.068 0 0 -.068 0" size=".005" mass="0" group="2" rgba=".14 .29 .36 1"/>
  </body>
</mujocoinclude>
'''


def calibration(root):
    def read(name):
        return yaml.safe_load((root/name).read_text(encoding='utf-8'))
    mount = read('calibration/robot_mount.yaml')
    camera = read('calibration/camera_lidar.yaml')
    nav = read('navigation/robot.yaml')
    lio = read('catkin_ws/src/FAST_LIO/config/mid360.yaml')
    if not nav['mount_confirmed'] or nav['mount_mode'] != 'measured' or camera['status'] != 'held_out_centers_passed':
        raise ValueError('Expected confirmed mount and validated RGB calibration')
    if any(camera['raw_D']):
        raise ValueError('Nonzero lens distortion requires explicit image warping')
    T = {k:np.asarray(mount[k], float) for k in ('T_base_from_mount', 'T_base_from_lidar',
         'T_base_from_body', 'T_base_from_camera_optical', 'T_body_from_lidar')}
    C = np.array(camera['T_camera_optical_from_lidar'])
    def same(a,b):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-8)
    same(T['T_base_from_body'][:3,3], nav['base_from_body_xyz'])
    same(T['T_base_from_mount'][:3,3], nav['mount_reference']['base_from_mount_center_xyz'])
    same(T['T_body_from_lidar'][:3,3], nav['body_from_lidar_xyz'])
    same(T['T_body_from_lidar'][:3,3], lio['mapping']['extrinsic_T'])
    same(T['T_body_from_lidar'][:3,:3].ravel(), lio['mapping']['extrinsic_R'])
    same(T['T_base_from_body'] @ T['T_body_from_lidar'], T['T_base_from_lidar'])
    same(T['T_base_from_camera_optical'] @ C, T['T_base_from_lidar'])
    same(T['T_base_from_camera_optical'] @ camera['T_camera_optical_from_body'], T['T_base_from_body'])
    rig = {k:v.tolist() for k,v in T.items()}
    for key, name in [('lidar','lidar'), ('body','imu')]:
        local = np.linalg.inv(T['T_base_from_mount']) @ T['T_base_from_'+key]
        same(local[:3,:3], np.eye(3))
        rig[name+'_in_mount'] = local[:3,3].round(10).tolist()
    rig.update(T_camera_optical_from_lidar=C.tolist(),
               resolution=[camera['camera_width'],camera['camera_height']],
               K=np.asarray(camera['camera_K']).reshape(3,3).tolist(), D=camera['raw_D'],
               camera_frame=camera['camera_optical_frame'], lidar_frame=camera['lidar_frame'],
               imu_frame=camera['body_frame'], fastlio_blind_m=lio['preprocess']['blind'],
               navigation_max_range_m=nav['max_range'], lidar_hz=10, color_hz=30)
    return rig


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path, help='root of the real go2_explore project')
    root=parser.parse_args().project
    rig=calibration(root)
    bank=scan_bank(root / BAG)
    xml=rig_xml(rig)
    (OUT/'calibration.json').write_text(json.dumps(rig,indent=2)+'\n', encoding='utf-8')
    (OUT/'sensors.xml').write_text(xml, encoding='utf-8')
    np.savez_compressed(OUT/'mid360.npz', **bank)
    print('MID-360 valid directions per sweep:', np.diff(bank['starts']))
    print('Camera K:', rig['K'])
