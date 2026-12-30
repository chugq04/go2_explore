"""Run the isolated ROS 2 office simulation. Only LiDAR, IMU and clock enter FAST-LIO2."""
import argparse
from array import array
from datetime import datetime
import json
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import time

import numpy as np
import yaml
from scipy.spatial.transform import Rotation
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from rclpy.signals import SignalHandlerOptions
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped, PoseStamped, Quaternion
from livox_ros_driver2.msg import CustomMsg
from nav_msgs.msg import Odometry, Path as RosPath
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, PointCloud2, PointField
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker

from .packets import IMU, unpack, send

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'mapping'
RIG = json.loads((ROOT/'robot/calibration.json').read_text())
LIO = ROOT/'lio_ws/install/fast_lio/lib/fast_lio/fastlio_mapping'


def stamp(ns):
    s, n = divmod(ns, 1_000_000_000)
    return Time(sec=s, nanosec=n)


def vector(v, xyz):
    v.x, v.y, v.z = map(float, xyz)


def quaternion(R):
    x,y,z,w = Rotation.from_matrix(R).as_quat().tolist()
    return Quaternion(x=x, y=y, z=z, w=w)


def tf(parent, child, matrix, t):
    msg = TransformStamped()
    msg.header.frame_id, msg.child_frame_id, msg.header.stamp = parent, child, t
    vector(msg.transform.translation, matrix[:3,3])
    msg.transform.rotation = quaternion(matrix[:3,:3])
    return msg


def gravity_alignment(up):
    """Use only the stationary accelerometer, not a simulator world pose."""
    x,y,z = up/np.linalg.norm(up)
    if z < 0: raise ValueError('Unexpected inverted IMU at initialization')
    # Rodrigues rotation taking the measured up vector to (0,0,1).
    cross = np.array([[0.,0.,-x], [0.,0.,-y], [x,y,0.]])
    return np.eye(3) + cross + cross@cross/(1+z)


def xyz_message(points, t):
    cloud = PointCloud2()
    cloud.header.frame_id, cloud.header.stamp = 'world', t
    cloud.height, cloud.width = 1, len(points)
    cloud.fields = [PointField(name=name,offset=4*i,datatype=PointField.FLOAT32,count=1)
                    for i,name in enumerate('xyz')]
    cloud.point_step, cloud.row_step, cloud.is_dense = 12, 12*len(points), True
    cloud.data = array('B', np.ascontiguousarray(points,dtype='<f4').tobytes())
    return cloud


def write_xyz_pcd(path, points):
    """Write the exact gravity-aligned XYZ cloud last sent to RViz, in metres."""
    header = ('# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n'
              f'COUNT 1 1 1\nWIDTH {len(points)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n'
              f'POINTS {len(points)}\nDATA binary\n')
    with path.open('wb') as stream:
        stream.write(header.encode('ascii'))
        stream.write(np.ascontiguousarray(points, dtype='<f4').tobytes())


class Mapping(Node):
    def __init__(self, sock, folder):
        super().__init__('office_sim_bridge')
        self.sock = sock
        self.display_file = folder/'world.pcd'
        self.display_points = None
        self.clock = self.create_publisher(Clock, '/clock', 10)
        self.imu = self.create_publisher(Imu, '/livox/imu', 200)
        self.laser = self.create_publisher(CustomMsg, '/livox/lidar', 10)
        self.static_tf = StaticTransformBroadcaster(self)
        self.create_subscription(Odometry, '/Odometry', self.odom, 25)
        self.create_subscription(PointCloud2, '/Laser_map', self.map, 2)
        self.create_subscription(PointCloud2, '/cloud_registered', self.scan, 2)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_pub = self.create_publisher(PointCloud2, '/office/map', latched)
        self.scan_pub = self.create_publisher(PointCloud2, '/office/scan', 1)
        self.path_pub = self.create_publisher(RosPath, '/office/path', 2)
        self.arrow_pub = self.create_publisher(Marker, '/office/go2', 5)
        self.saver = self.create_client(Trigger, '/map_save')
        self.saving = None
        self.saved = False
        self.up = []
        self.level = None
        self.body_base = np.linalg.inv(RIG['T_base_from_body'])
        self.trace = RosPath()
        self.trace.header.frame_id = 'world'
        self.first = None
        self.max_displacement = 0.
        self.odom_count = self.maps = self.scan_count = self.imu_count = 0
        self.map_sizes = []
        self.ready = False

    def notify(self, code):
        try: send(self.sock, code, 0)
        except (BrokenPipeError, ConnectionResetError, OSError): pass

    def level_frames(self, t):
        mean = np.mean(self.up, axis=0)
        if not 8.5 < np.linalg.norm(mean) < 11.:
            raise ValueError(f'Bad gravity estimate during initialization: {mean}')
        self.level = np.eye(4)
        self.level[:3,:3] = gravity_alignment(mean)
        # XY origin is the first IMU position. Estimate ground height from nominal standing geometry.
        self.level[2,3] = .28837 + RIG['T_base_from_body'][2][3]
        self.static_tf.sendTransform([
            tf('world', 'camera_init', self.level, t),
            tf('body', 'base_link', self.body_base, t),
            tf('body', 'livox_frame', np.array(RIG['T_body_from_lidar']), t),
            tf('base_link', 'camera_color_optical_frame', np.array(RIG['T_base_from_camera_optical']), t),
        ])
        print('IMU gravity (m/s²):', mean.round(4), '| leveled world frame ready')

    def packet(self, kind, ns, payload):
        if kind == b'I':
            msg = Imu()
            msg.header.stamp, msg.header.frame_id = stamp(ns), 'body'
            msg.orientation_covariance[0] = -1.
            values = IMU.unpack(payload)
            vector(msg.angular_velocity, values[:3])
            vector(msg.linear_acceleration, values[3:])
            if self.imu_count % 5 == 0: self.clock.publish(Clock(clock=msg.header.stamp))
            self.imu.publish(msg)
            self.imu_count += 1
            if self.level is None:
                self.up.append(values[3:])
                if len(self.up) >= 300: self.level_frames(msg.header.stamp)
        elif kind == b'L':
            self.laser.publish(payload)  # serialized CustomMsg, not a PointCloud2 or world scan
            self.scan_count += 1
        elif kind == b'P':
            self.save()
        else:
            raise ValueError(f'Unknown simulation packet {kind!r}')

    def display_cloud(self, msg, publisher):
        if self.level is None or not msg.width: return
        if msg.header.frame_id != 'camera_init' or msg.height != 1 or msg.is_bigendian:
            raise ValueError('Unexpected FAST-LIO point cloud format')
        offsets = {f.name:f.offset for f in msg.fields if f.datatype == PointField.FLOAT32}
        if [offsets[k] for k in 'xyz'] != [0,4,8]:
            raise ValueError('Expected PCL float32 XYZ at offsets 0, 4, 8')
        xyz = np.ndarray((msg.width,3), '<f4', buffer=msg.data, strides=(msg.point_step,4))
        world = xyz @ self.level[:3,:3].T + self.level[:3,3]
        # A top-down view of the ceiling would obscure the desks. Only clip this display copy.
        keep = (world[:,2] > -.15) & (world[:,2] < 2.35) & np.isfinite(world).all(axis=1)
        visible = world[keep]
        if publisher is self.map_pub:
            self.display_points = visible
        publisher.publish(xyz_message(visible, msg.header.stamp))

    def scan(self, msg):
        if self.scan_pub.get_subscription_count(): self.display_cloud(msg, self.scan_pub)

    def map(self, msg):
        if self.level is None or not msg.width: return
        self.display_cloud(msg, self.map_pub)
        self.maps += 1
        self.map_sizes.append(msg.width)
        if not self.ready and self.odom_count:
            self.ready = True
            self.notify(b'R')
            print(f'FAST-LIO2 READY: {msg.width:,} map points. Click MuJoCo to drive; P saves a PCD.')
        elif self.maps % 5 == 0:
            print(f'FAST-LIO2: {msg.width:,} map points | {self.max_displacement:.2f} m max displacement')

    def odom(self, msg):
        if self.level is None: return
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        T = np.eye(4)
        T[:3,3] = [p.x,p.y,p.z]
        T[:3,:3] = Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix()
        # Transform the *estimated* IMU pose to the Go2 base. No ground truth is supplied.
        base = self.level @ T @ self.body_base
        self.odom_count += 1
        if self.first is None: self.first = base[:3,3].copy()
        self.max_displacement = max(self.max_displacement, np.linalg.norm(base[:2,3]-self.first[:2]))
        pose = PoseStamped()
        pose.header.frame_id, pose.header.stamp = 'world', msg.header.stamp
        vector(pose.pose.position, base[:3,3])
        pose.pose.orientation = quaternion(base[:3,:3])
        arrow = Marker()
        arrow.header, arrow.ns, arrow.type, arrow.pose = pose.header, 'go2', Marker.ARROW, pose.pose
        vector(arrow.scale, [.67,.145,.145])
        arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = 1.,.27,.1,1.
        self.arrow_pub.publish(arrow)
        if self.trace.poses:
            old = self.trace.poses[-1].pose.position
            if (old.x-base[0,3])**2 + (old.y-base[1,3])**2 < .025**2:
                if self.odom_count % 10: return
            else: self.trace.poses.append(pose)
        else: self.trace.poses.append(pose)
        self.trace.header.stamp = msg.header.stamp
        if len(self.trace.poses) > 4000: del self.trace.poses[:100]
        self.path_pub.publish(self.trace)

    def save(self):
        if self.saving is not None and not self.saving.done(): return
        if not self.ready or not self.saver.service_is_ready():
            print('Map not ready; wait for READY and press P again.')
            self.notify(b'F')
            return
        self.saving = self.saver.call_async(Trigger.Request())
        self.saving.add_done_callback(self.saved_response)

    def saved_response(self, future):
        response = future.result()
        self.saved = response.success
        print('PCD saved:' if response.success else 'PCD save failed:', response.message)
        if self.saved:
            try:
                write_xyz_pcd(self.display_file, self.display_points)
                print('RViz map saved:', self.display_file)
            except OSError as exc:
                self.saved = False
                print('Cannot save display map:', exc)
        self.notify(b'S' if self.saved else b'F')


def rviz_config(folder, explore=False):
    # Let the two windows open side by side on the primary display.
    config = yaml.safe_load((HERE/'office.rviz').read_text())
    if explore:
        displays=config['Visualization Manager']['Displays']
        displays.extend([
            {'Class':'rviz_default_plugins/Path','Name':'Exploration planned path','Enabled':True,
             'Color':'56; 255; 100','Line Style':'Billboards','Line Width':.035,
             'Topic':{'Value':'/exploration/path','Depth':1,'Reliability Policy':'Reliable'},'Value':True},
            {'Class':'rviz_default_plugins/Marker','Name':'Next observation pose','Enabled':True,
             'Topic':{'Value':'/exploration/goal','Depth':1,'Reliability Policy':'Reliable'},'Value':True},
            {'Class':'rviz_default_plugins/Map','Name':'Observed volume (optional)','Enabled':False,
             'Alpha':.45,'Topic':{'Value':'/exploration/observations','Depth':1,
             'Reliability Policy':'Reliable','Durability Policy':'Volatile'},'Value':False}])
    try:
        import tkinter as tk
        desktop = tk.Tk()
        desktop.withdraw()
        w,h = desktop.winfo_screenwidth(),desktop.winfo_screenheight()
        desktop.destroy()
        config['Window Geometry'].update(X=w//2+5, Y=55, Width=max(640,w//2-24), Height=min(h-130,max(520,w*3//8)))
    except Exception as exc:
        print('Using default RViz window geometry:', exc)
    path = folder/'session.rviz'
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def stop(proc):
    if proc.poll() is not None: return
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        proc.send_signal(sig)
        try:
            proc.wait(timeout=3)
            return
        except subprocess.TimeoutExpired: pass


def run(args):
    folder = ROOT/'mapping_output'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    print(f'Isolated ROS domain {os.environ["ROS_DOMAIN_ID"]} | logs: {folder}')
    pcd = folder/'fastlio.pcd'
    sock, child = socket.socketpair()
    jobs = {}

    def launch(name, command, **kwargs):
        if 'OFFICE_LOCK_FD' in os.environ:
            kwargs['pass_fds']=(*kwargs.get('pass_fds',()),int(os.environ['OFFICE_LOCK_FD']))
        if name == 'sim':
            proc = subprocess.Popen(command, start_new_session=True, **kwargs)
        else:
            with (folder/(name+'.log')).open('w') as log:
                proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, **kwargs)
        jobs[name] = proc
        return proc

    def check_jobs():
        for name, proc in jobs.items():
            if name not in ('sim','camera_panel') and proc.poll() is not None:
                if name == 'rviz' and proc.returncode == 0: return False
                raise RuntimeError(f'{name} exited with {proc.returncode}; see {folder}/{name}.log')
        return True

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    if args.explore:
        from exploration.ros import ExplorationMapping
        config=json.loads(Path(args.exploration_config).read_text())
        if getattr(args,'camera_route',None):
            if not (config.get('camera_coverage_enabled') and config.get('corridor_sweeps')
                    and config.get('global_home_field') and not config.get('allow_reverse')):
                raise ValueError('--camera-route requires the forward-only fast camera profile')
            config['camera_route']='glide' if args.camera_route=='rows' else args.camera_route
            if args.camera_route=='rows':config['row_sweeps']=True
            elif args.camera_route=='adaptive':config['row_sweeps']=False
        if getattr(args,'local_navigation',False):
            if config.get('camera_route')!='adaptive' or config.get('body_envelope')!='general_fast':
                raise ValueError('--local-navigation requires --fast --camera-route adaptive')
            config['local_navigation']=True
        if args.lateral_observation:
            if not config.get('local_navigation'):
                raise ValueError('--lateral-observation requires --local-navigation')
            config['lateral_observation']=True
        if args.duration is not None: config['max_duration_s']=args.duration
        node=ExplorationMapping(sock,folder,config,
                                run_options=dict(stride=args.stride,headless=args.headless,
                                    unpaced=args.unpaced,rviz=not (args.no_rviz or args.headless),
                                    camera_panel=bool(config.get('camera_panel') and not args.headless)),
                                exit_on_finish=args.exit_on_finish or args.headless or args.demo)
        print('Exploration assumptions:',config,flush=True)
    else:
        node = Mapping(sock, folder)
    try:
        # Catch external publishers (including other users not visible in /proc)
        # before any simulated motion. Never accept another run's odometry.
        discovery=time.monotonic()+.8
        while time.monotonic()<discovery:
            if node.count_publishers('/Odometry') or node.count_publishers('/cloud_registered'):
                raise RuntimeError('DDS domain already has a pose/cloud publisher; use another OFFICE_DOMAIN_ID')
            rclpy.spin_once(node,timeout_sec=.05)
        launch('fastlio', [str(LIO),'--ros-args','--params-file',str(HERE/'fastlio.yaml'),
                           '-p',f'map_file_path:={pcd}'])
        if not args.no_rviz and not args.headless:
            launch('rviz', ['rviz2','-d',str(rviz_config(folder,args.explore)),'--ros-args','-p','use_sim_time:=true'])
        if args.explore and not args.headless and config.get('camera_panel',False):
            launch('camera_panel',['/usr/bin/python3','-m','exploration.camera_panel'])
        deadline = time.monotonic()+15
        while not (node.laser.get_subscription_count() and node.imu.get_subscription_count()):
            if not check_jobs(): return
            if time.monotonic() > deadline:
                raise RuntimeError(f'No FAST-LIO2 subscriptions; see {folder}/fastlio.log')
            rclpy.spin_once(node, timeout_sec=.05)
        # The simulator is a separate, non-ROS process to avoid mixing cp38 MuJoCo and cp310 ROS.
        env = os.environ.copy()
        for var in ('LD_LIBRARY_PATH','PYTHONPATH','AMENT_PREFIX_PATH','COLCON_PREFIX_PATH'):
            env.pop(var,None)
        command = [env['SIM_PY'],'-m','mapping.drive','--fd',str(child.fileno()),'--stride',str(args.stride)]
        if getattr(args,'sim_traffic',None):command+=['--sim-traffic',args.sim_traffic]
        if getattr(args,'sim_layout',None) or getattr(args,'sim_traffic',None):
            command+=['--sim-layout',args.sim_layout or 'office','--layout-receipt',str(folder/'sim_layout.json')]
        if args.headless: command.append('--headless')
        if args.demo: command.append('--demo')
        if args.unpaced: command.append('--unpaced')
        if args.explore: command+=['--explore','--body-profile',config.get('body_envelope','rectangular')]
        if args.explore and config.get('camera_route') in ('flow','glide','adaptive'):command.append('--guarded-corners')
        if args.explore and config.get('local_navigation'):command.append('--tight-lockstep')
        if args.explore and config.get('lateral_observation'):command.append('--lateral-observation')
        sim = launch('sim', command, env=env, pass_fds=(child.fileno(),))
        child.close()
        buf = bytearray()
        next_graph_check=0.
        while check_jobs():
            if time.monotonic()>=next_graph_check:
                next_graph_check=time.monotonic()+.5
                if node.count_publishers('/Odometry')>1 or node.count_publishers('/cloud_registered')>1:
                    raise RuntimeError('Conflicting pose/cloud publishers detected; stopping simulation')
            if select.select([sock], [], [], .003)[0]:
                data = sock.recv(512*1024)
                if not data: break
                buf.extend(data)
                entries=list(unpack(buf))
                # A final E report may share one recv with queued sensor packets.
                # Handle evaluation first: the simulator can already be closed,
                # so a stale V reply must not lose the shutdown evidence.
                if args.explore:
                    entries.sort(key=lambda item:0 if item[0]==b'E' else 1)
                for entry in entries: node.packet(*entry)
            rclpy.spin_once(node,timeout_sec=0.)
        else: return
        if sim.wait(timeout=6): raise RuntimeError('MuJoCo simulator failed')
        if args.explore:
            node.write_report()
            node.save()
            deadline=time.monotonic()+5
            while not node.saved and time.monotonic()<deadline:
                rclpy.spin_once(node,timeout_sec=.05)
            if node.evaluation is None or node.evaluation['fell'] or node.evaluation['contacts']:
                raise RuntimeError('Exploration physics validation failed or missing')
        elif args.demo:
            node.save()
            deadline = time.monotonic()+5
            while not node.saved and time.monotonic() < deadline:
                rclpy.spin_once(node,timeout_sec=.05)
            result = dict(imu=node.imu_count, scans=node.scan_count, odometry=node.odom_count,
                          map_points=node.map_sizes, max_displacement_m=float(node.max_displacement),
                          saved=node.saved and pcd.is_file())
            print('Mapping test:', result)
            (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n')
            if (not result['saved'] or node.maps < 5 or node.max_displacement < .65
                    or node.max_displacement > 4 or max(node.map_sizes) <= node.map_sizes[0]):
                raise RuntimeError('No usable growing FAST-LIO2 map or motion estimate')
    except (KeyboardInterrupt, BrokenPipeError, ConnectionResetError):
        if args.explore and not node.terminal:
            # Preserve an interrupted experiment without upgrading its status.
            # Stop our own simulator before doing any potentially slow disk I/O.
            if 'sim' in jobs: stop(jobs['sim'])
            node.bridge_fault='simulation_interrupted'
            if node.explorer is not None:node.explorer.fault=node.bridge_fault
            node.write_report()
        raise
    finally:
        for proc in reversed(list(jobs.values())): stop(proc)
        sock.close()
        child.close()
        if hasattr(node,'close'):node.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-rviz',action='store_true',help='MuJoCo keyboard window and LIO only')
    parser.add_argument('--demo',action='store_true',help='drive a short simulated route, save a PCD, and exit')
    parser.add_argument('--headless',action='store_true',help='no windows; implies --demo')
    parser.add_argument('--unpaced',action='store_true',help='run the demo without real-time pacing')
    parser.add_argument('--stride',type=int,choices=[1,3,5],default=3,help='keep every Nth ray; 1 = full template')
    parser.add_argument('--explore',action='store_true',help='sensor-only autonomous exploration; T toggles manual mode')
    parser.add_argument('--exploration-config',default=str(ROOT/'exploration/config.json'))
    parser.add_argument('--local-navigation',action='store_true',help='sensor-only local avoidance on the fast adaptive route')
    parser.add_argument('--lateral-observation',action='store_true',help='allow guarded lateral camera steps with local navigation')
    parser.add_argument('--sim-traffic',choices=('cross','block'),help='simulator-only moving obstacle')
    parser.add_argument('--sim-layout',choices=('office','islands','oblique'),help='MuJoCo test fixture, passed only to the simulator')
    parser.add_argument('--camera-route',choices=('local','closed','roof','lanes','flow','glide','adaptive','rows'),
                        help='camera route policy. adaptive samples body-relative measured free space and scores predicted camera gains without scene-specific geometry')
    parser.add_argument('--duration',type=float,help='maximum duration of each exploration attempt in simulation seconds')
    parser.add_argument('--exit-on-finish',action='store_true',
                        help='close on completed/partial exploration; default GUI holds for manual inspection, headless/demo always exit')
    opts = parser.parse_args()
    if opts.headless: opts.demo = True
    if opts.unpaced and not (opts.demo or opts.explore): parser.error('--unpaced requires --demo, --explore or --headless')
    def interrupt(*_): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    try: run(opts)
    except (KeyboardInterrupt,BrokenPipeError,ConnectionResetError): pass
