"""Go2 keyboard driving in MuJoCo. No hardware SDK, robot connection or ROS command inputs."""
import argparse
import json
import math
import select
import socket
import time

import mujoco as mj
import numpy as np

from run_office import WORLD, load, lidar, mid360_pattern
from locomotion import Locomotion
from .packets import IMU, POINT, VELOCITY, CONTACT, custom_msg, send, unpack
from .camera_sensor import CameraSensor

DT_NS = 2_000_000
PERIOD = 50   # 500 Hz physics, 10 Hz sweeps
START = 750   # discard first 1.5 s while settling onto the floor
ZERO = (0., 0., 0.)


def constrain_command(command,profile):
    """Do not execute commands outside an empirical shape profile's tested modes."""
    x,y,w=command
    if profile=='rectangular':return tuple(command)
    if profile=='low_speed_straight':return (float(np.clip(x,-.15,.15)),0.,0.)
    if abs(w)>1e-8:return (0.,0.,float(np.clip(w,-.20,.20)))
    if profile=='general_fast' and (x<0 or abs(y)>1e-8):return ZERO
    if abs(y)>1e-8:return (0.,float(np.clip(y,-.15,.15)),0.)
    limit=.5 if profile=='general_fast' else .25 if profile=='general_cruise' else .15
    return (float(np.clip(x,-.15,limit)),0.,0.)


class GuardedDrive:
    """Independent command interlock for calibrated autonomous primitives."""
    def __init__(self,lateral=False):
        self.lateral=lateral
        self.idle=None
        self.side=None
        self.last_side=-math.inf
        self.slow_since=None
        self.last_arc=-math.inf
        self.w=0.

    def command(self,cmd,now):
        v,y,w=cmd
        if self.lateral:
            if y:
                self.slow_since=None
                self.w=0.
                if v or w or abs(y)!=.15:
                    self.side=self.idle=None
                    return ZERO
                if self.side is None:
                    if self.idle is None or now-self.idle<.8:
                        return ZERO
                    self.side=(now,y)
                start,sign=self.side
                self.idle=None
                if y!=sign or now-start>=4.5:
                    self.side=None
                    return ZERO
                self.last_side=now
                return cmd
            self.side=None
            if not (v or w):
                if self.idle is None:self.idle=now
            else:
                self.idle=None
                if now-self.last_side<.8:return ZERO
        if w and (v or y):
            ready=self.slow_since is not None and now-self.slow_since>=.40
            same=self.w==w and now-self.last_arc<=.03
            if (v,y,abs(w))!=(.12,0.,.18) or not (ready or same):
                self.slow_since=None
                self.w=0.
                return ZERO
            self.last_arc=now
            self.w=w
            self.slow_since=None
            return cmd
        self.w=0.
        v,y,w=constrain_command(cmd,'general_fast')
        if v>.15 and now-self.last_arc<.65:
            # Never substitute a different speed without its matching sweep.
            self.slow_since=None
            return ZERO
        if (v,y,w)==(.15,0.,0.):
            if self.slow_since is None:self.slow_since=now
        else:self.slow_since=None
        return v,y,w


def data_time_due(now,due):
    return float(now)+1.e-9>=due


class Sensors:
    """Interleave ray tracing and integration instead of scanning the whole scene at one pose."""
    def __init__(self, model, data, sock, stride, camera_options=None):
        self.model, self.data, self.sock = model, data, sock
        self.stride = stride
        self.gyro = data.sensor('mid360_gyro').data
        self.acc = data.sensor('mid360_accel').data
        self.sweeps = 0
        self.camera=CameraSensor.from_environment(model,data,sock,**(camera_options or {}))

    def tick(self, step):
        if step < START: return
        stamp = step * DT_NS
        send(self.sock, b'I', stamp, IMU.pack(*self.gyro, *self.acc))
        i = (step-START) % PERIOD
        if i == 0:
            directions, lines, offsets = mid360_pattern(self.sweeps * .1)
            # Packet captures have slightly irregular end times. Associate each echo with
            # the nearest physics state in this 100 ms interval, including its timestamp.
            self.directions = directions[::self.stride]
            bins = np.minimum((offsets[::self.stride]+DT_NS//2)//DT_NS, PERIOD-1)
            self.cuts = np.searchsorted(bins, np.arange(PERIOD+1))
            self.points = np.zeros(len(bins), dtype=POINT)
            self.points['line'] = lines[::self.stride]
            self.points['offset_ns'] = bins * DT_NS
            self.points['reflectivity'] = 90  # constant synthetic intensity, no material model
            self.begin = stamp
        sl = slice(self.cuts[i], self.cuts[i+1])
        if sl.start != sl.stop:
            self.points['xyz'][sl] = lidar(self.model, self.data, self.directions[sl])[1]
        if i == PERIOD-1:
            valid = np.isfinite(self.points['xyz']).all(axis=1)
            points = self.points if valid.all() else self.points[valid]
            if len(points) > 1:
                send(self.sock, b'L', self.begin, custom_msg(self.begin, points))
            self.sweeps += 1
        # Euler mj_step leaves kinematic camera frames at the pre-step state.
        # Refresh only on camera captures and stamp their actual current time;
        # never label a pre-integration pose with the later simulation timestamp.
        if self.camera.next_time is None or data_time_due(self.data.time,self.camera.next_time):
            mj.mj_forward(self.model,self.data)
            self.camera.tick()


class DriveWindow:
    def __init__(self, model):
        import glfw as g
        self.g = g
        if not g.init(): raise RuntimeError('GLFW initialization failed; check DISPLAY')
        mode = g.get_video_mode(g.get_primary_monitor())
        w, h = mode.size
        win = g.create_window(max(640, w//2-24), min(h-130, max(520, w*3//8)),
                              'Go2 | MuJoCo keyboard drive', None, None)
        if not win: raise RuntimeError('Cannot open MuJoCo window')
        self.win = win
        g.set_window_pos(win, 8, 55)
        g.make_context_current(win)
        g.swap_interval(0)
        from OpenGL.GL import glGetString, GL_RENDERER
        self.software = b'llvmpipe' in (glGetString(GL_RENDERER) or b'').lower()
        self.draw_steps = 50 if self.software else 20
        self.scene = mj.MjvScene(model, maxgeom=3000)
        # Use a lighter shadow pass for live control than for still-image export.
        model.vis.quality.shadowsize = 1024
        self.ctx = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
        self.opt, self.cam = mj.MjvOption(), mj.MjvCamera()
        self.mode = 1
        self.save = False
        self.autonomy_toggle = False
        self.home_request = False
        self.manual_stop = False
        self.zoom = 1.0
        g.set_key_callback(win, self.on_key)
        g.set_scroll_callback(win, self.on_scroll)

    def on_key(self, window, key, scancode, action, mods):
        g = self.g
        if action != g.PRESS: return
        if key == g.KEY_ESCAPE: g.set_window_should_close(window, True)
        if key == g.KEY_P: self.save = True
        if key == g.KEY_H: self.home_request = True
        if key == g.KEY_T: self.autonomy_toggle = True
        if key == g.KEY_SPACE: self.manual_stop = True
        if g.KEY_1 <= key <= g.KEY_3:
            self.mode, self.zoom = key-g.KEY_0, 1.

    def on_scroll(self, window, x, y):
        self.zoom = float(np.clip(self.zoom * .91**y, .55, 1.55))

    def command(self):
        g = self.g
        g.poll_events()
        def held(*keys): return any(g.get_key(self.win, k) == g.PRESS for k in keys)
        if not g.get_window_attrib(self.win, g.FOCUSED) or held(g.KEY_SPACE): return ZERO
        x = held(g.KEY_W, g.KEY_UP) - held(g.KEY_S, g.KEY_DOWN)
        y = held(g.KEY_A) - held(g.KEY_D)
        yaw = held(g.KEY_Q, g.KEY_LEFT) - held(g.KEY_E, g.KEY_RIGHT)
        return ((.3 if x > 0 else .25)*x, .18*y, .45*yaw)

    def draw(self, m, d, cmd, status):
        g = self.g
        w, h = g.get_framebuffer_size(self.win)
        if not w or not h: return
        if self.mode == 1:
            # Chase the heading, not the instantaneous roll of the moving robot.
            yaw = math.atan2(d.body('base_link').xmat[3], d.body('base_link').xmat[0])
            self.cam.type = mj.mjtCamera.mjCAMERA_FREE
            self.cam.azimuth = math.degrees(yaw)
            forward = np.array([math.cos(yaw), math.sin(yaw), 0.])
            self.cam.lookat[:] = d.qpos[:3] + .18*forward
            self.cam.lookat[2] = .235
            self.cam.distance = 1.80*self.zoom
            # Check sight lines to both ends of the torso, not just the camera target.
            def clear(eye, target):
                ray = eye - target
                length = np.linalg.norm(ray)
                hit = mj.mj_ray(m,d,target,ray/length,WORLD,1,-1,np.empty(1,np.int32))
                return hit < 0 or hit > length + .04
            for angle in (24, 32, 42, 52, 62, 72, 83):
                a = math.radians(angle)
                eye = self.cam.lookat - math.cos(a)*self.cam.distance*forward
                eye[2] += math.sin(a)*self.cam.distance
                if clear(eye, self.cam.lookat) and clear(eye, d.qpos[:3]-.21*forward): break
            self.cam.elevation = -angle
        elif self.mode == 2:
            self.cam.type = mj.mjtCamera.mjCAMERA_FREE
            self.cam.azimuth, self.cam.elevation = 90, -89.9
            self.cam.lookat[:] = (0,0,.4)
            self.cam.distance = 13.2*self.zoom
        else:
            self.cam.type = mj.mjtCamera.mjCAMERA_FIXED
            self.cam.fixedcamid = m.camera('realsense').id
        self.opt.geomgroup[:] = [1,1,0,0,1,0] if self.mode == 3 else [1,1,1,0,0,0]
        mj.mjv_updateScene(m,d,self.opt,None,self.cam,mj.mjtCatBit.mjCAT_ALL,self.scene)
        if self.software: self.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        rect = mj.MjrRect(0,0,w,h)
        if self.mode == 3:
            # Preserve the calibrated 4:3 image even on widescreen monitors.
            mj.mjr_rectangle(rect,0,0,0,1)
            a = min(w//4, h//3)
            rect = mj.MjrRect((w-a*4)//2,(h-a*3)//2,a*4,a*3)
        mj.mjr_render(rect,self.scene,self.ctx)
        mj.mjr_overlay(0,mj.mjtGridPos.mjGRID_TOPLEFT,rect,
                       f'Go2   |   {status}   |   {d.time:.1f} s\n'
                       f'X {cmd[0]:+.2f}   Y {cmd[1]:+.2f} m/s   Turn {cmd[2]:+.2f} rad/s','',self.ctx)
        mj.mjr_overlay(0,mj.mjtGridPos.mjGRID_BOTTOMLEFT,rect,
                       'W/S  forward/back    A/D  side    Q/E  turn    Space  stop\n'
                       '1  chase    2  top    3  D435i    H  home (camera auto)    P  save map    Esc  quit','',self.ctx)
        g.swap_buffers(self.win)

    def close(self):
        self.ctx.free()
        self.g.destroy_window(self.win)
        self.g.terminate()


def drive(args):
    traffic=None
    if getattr(args,'sim_traffic',None):
        from .traffic import Traffic
        traffic=Traffic(args.sim_layout or 'office',args.sim_traffic,args.layout_receipt)
        m,d=traffic.model,traffic.data
    elif getattr(args,'sim_layout',None):
        from .sim_layout import load_layout
        m,d = load_layout(args.sim_layout,args.layout_receipt)
    else:
        m,d = load()
    if not np.isclose(m.opt.timestep, DT_NS/1e9):
        raise ValueError('Expected 500 Hz MuJoCo stepping')
    ctrl = Locomotion(m,d)
    win = None if args.headless else DriveWindow(m)
    sock = socket.socket(fileno=args.fd) if args.fd is not None else None
    camera_options={name:getattr(args,'camera_'+name,None) for name in ('columns','rows','hz')}
    sensors = Sensors(m,d,sock,args.stride,camera_options) if sock else None
    mapping_ready = sock is None
    status_until, status_text = 0., ''
    started, step = None, 0
    deadline = time.monotonic()
    incoming = bytearray()
    automatic = args.explore
    lateral=getattr(args,'lateral_observation',False)
    corners=GuardedDrive(lateral) if getattr(args,'guarded_corners',False) else None
    if lateral and (not corners or not args.tight_lockstep):
        raise ValueError('Lateral observations require guarded local navigation')
    if corners and (not automatic or not sock or args.body_profile!='general_fast'):
        raise ValueError('Guarded corners require the fast autonomous simulation bridge')
    max_age=.24 if getattr(args,'tight_lockstep',False) else .40
    auto_velocity, auto_stamp = ZERO, -np.inf
    acknowledged_stamp = 0.
    done = False
    finish_notice = None
    contact_pairs = set()
    evaluated_steps = 0
    run_wall_start=time.perf_counter()
    render_times=[];sensor_times=[];physics_times=[];wait_wall_s=0.
    def performance_report():
        wall=time.perf_counter()-run_wall_start
        return dict(traffic_closest=traffic.closest if traffic else None,wall_s=wall,sim_s=float(d.time),real_time_factor=float(d.time/max(wall,1e-9)),
                    planning_wait_wall_s=wait_wall_s,
                    render_p95_ms=float(np.percentile(render_times,95)*1000) if render_times else None,
                    sensor_p95_ms=float(np.percentile(sensor_times,95)*1000) if sensor_times else None,
                    physics_p95_ms=float(np.percentile(physics_times,95)*1000) if physics_times else None)
    print('Go2: wait for READY; focus the MuJoCo window and hold W/S, A/D, Q/E.', flush=True)
    try:
        while True:
            cmd = win.command() if win else ZERO
            manual_request=cmd!=ZERO
            cmd=constrain_command(cmd,'general_cruise' if args.body_profile=='general_fast' else args.body_profile)
            if win and win.g.window_should_close(win.win): break
            if sock and select.select([sock], [], [], 0)[0]:
                events = sock.recv(65536)
                if not events: break
                incoming.extend(events)
                for kind, ns, payload in unpack(incoming):
                    if kind == b'R': mapping_ready = True
                    elif kind in (b'S',b'F'):
                        status_text = 'MAP SAVED' if kind==b'S' else 'SAVE FAILED'
                        status_until = d.time+2.
                    elif kind == b'V':
                        auto_velocity = VELOCITY.unpack(payload)
                        auto_stamp = ns*1e-9
                    elif kind == b'B': acknowledged_stamp = ns*1e-9
                    elif kind == b'H':
                        finish_notice=json.loads(payload.decode('utf-8'))
                        automatic=False
                        auto_velocity=ZERO
                        cmd=ZERO
                    elif kind == b'X':
                        done = True
                        auto_velocity = ZERO
            if args.explore:
                if win and win.autonomy_toggle:
                    automatic = not automatic
                    if automatic:finish_notice=None
                    win.autonomy_toggle = False
                    if sock: send(sock,b'A',step*DT_NS,bytes([automatic]))
                cancel=bool(win and (win.manual_stop or manual_request))
                if cancel:
                    if automatic:print('Go2 manual takeover accepted',flush=True)
                    if automatic and sock: send(sock,b'A',step*DT_NS,b'\x00')
                    automatic = False
                    win.manual_stop = False
                if win and win.home_request:
                    win.home_request=False
                    if not cancel and sock and finish_notice and finish_notice.get('state')=='RETURN FAILED':
                        automatic=True;finish_notice=None;auto_velocity=ZERO
                        send(sock,b'A',step*DT_NS,b'\x01')
                    if automatic and sock:send(sock,b'J',step*DT_NS)
                if automatic:
                    age = d.time-auto_stamp
                    fresh=auto_velocity if 0<=age<=.45 else ZERO
                    cmd = corners.command(fresh,d.time) if corners else constrain_command(fresh,args.body_profile)
                elif corners:
                    corners=GuardedDrive(lateral)
                if done: break
            if win and win.save:
                win.save = False
                if sock: send(sock,b'P',step*DT_NS)
            if started is None and ctrl.ready and mapping_ready:
                started = d.time
                print('Go2: READY', flush=True)
            if started is None:
                cmd = ZERO
                if d.time > 14: raise RuntimeError('No FAST-LIO map or controller readiness after 14 simulated seconds')
            elif args.demo and not args.explore:
                t = d.time - started
                if t < 6.: cmd = (.30, 0., 0.)
                elif t < 8.: cmd = (0., 0., .45)
                else: cmd = ZERO
                if t >= 10.: break
            if args.explore and automatic and started is not None and d.time-auto_stamp>max_age:
                # Lockstep back-pressure: planning may take longer than a simulated scan.
                # Do not advance physics indefinitely on stale commands or flood the ROS queue.
                if win:
                    win.draw(m,d,ZERO,'AUTO: waiting for a fresh guarded command (T manual)')
                t_wait=time.perf_counter()
                time.sleep(.003)
                wait_wall_s+=time.perf_counter()-t_wait
                continue
            # Batches keep UI/key-release latency low even when running below real time.
            for _ in range(5):
                t_physics=time.perf_counter()
                if traffic:traffic.move()
                ctrl.step(*cmd)
                if traffic and step%5==0:traffic.measure()
                physics_times.append(time.perf_counter()-t_physics)
                if len(physics_times)>2000:del physics_times[:-1000]
                # mj_step with Euler leaves site poses and sensor data at the pre-integration state.
                if sensors:
                    t_sensor=time.perf_counter();sensors.tick(step)
                    sensor_times.append(time.perf_counter()-t_sensor)
                    if len(sensor_times)>2000:del sensor_times[:-1000]
                step += 1
                if args.explore:
                    evaluated_steps += 1
                    for contact in d.contact:
                        a,b = contact.geom1,contact.geom2
                        robot_a = m.geom_group[a] in (2,3)
                        robot_b = m.geom_group[b] in (2,3)
                        if robot_a == robot_b: continue
                        pair = tuple(sorted((m.geom(a).name or str(a),m.geom(b).name or str(b))))
                        if 'floor' not in pair:
                            contact_pairs.add(pair)
            if args.explore and contact_pairs:
                print('Exploration evaluation: physical contact',sorted(contact_pairs),flush=True)
                if sock: send(sock,b'E',step*DT_NS,json.dumps({'contacts':sorted(contact_pairs),'steps':evaluated_steps,'fell':False,'performance':performance_report()}).encode())
                break
            if args.explore and sock and step%50==0:
                send(sock,b'D',step*DT_NS,VELOCITY.pack(*cmd))
                send(sock,b'C',step*DT_NS,CONTACT.pack(not contact_pairs))
            if not np.isfinite(d.qpos).all() or d.qpos[2] < .13 or d.body('base_link').xmat[8] < .45:
                if args.explore and sock:
                    send(sock,b'E',step*DT_NS,json.dumps({'contacts':sorted(contact_pairs),'steps':evaluated_steps,'fell':True,'performance':performance_report()}).encode())
                raise RuntimeError('Go2 fell; relaunch to start a fresh map')
            now = time.monotonic()
            if win and step % win.draw_steps == 0:
                status = ('READY' if mapping_ready else 'FAST-LIO initializing') if ctrl.ready else 'Stand still - initializing'
                if args.explore: status += ' | AUTO' if automatic else ' | MANUAL (T resumes)'
                if finish_notice:
                    status=finish_notice['state']+' | HOLD: manual keys / T retry / Esc quit'
                t_render=time.perf_counter()
                win.draw(m,d,cmd,status_text if d.time < status_until else status)
                render_times.append(time.perf_counter()-t_render)
                if len(render_times)>1000:del render_times[:-500]
            if not args.unpaced:
                deadline = max(deadline+.010, now-.025)
                delay = deadline-time.monotonic()
                if delay > 0: time.sleep(delay)
        if args.explore and sock:
            send(sock,b'E',step*DT_NS,json.dumps({'contacts':sorted(contact_pairs),'steps':evaluated_steps,'fell':False,'performance':performance_report()}).encode())
        print('Go2 stopped at sim t=%.2f, base xyz=%s' % (d.time,np.round(d.qpos[:3],3)), flush=True)
    finally:
        if win: win.close()
        if sock: sock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tight-lockstep',action='store_true')
    parser.add_argument('--sim-traffic',choices=('cross','block'),help='simulator-only moving obstacle')
    parser.add_argument('--sim-layout',choices=('office','islands','oblique'))
    parser.add_argument('--layout-receipt')
    parser.add_argument('--fd',type=int)
    parser.add_argument('--stride',type=int,default=3)
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--demo',action='store_true')
    parser.add_argument('--unpaced',action='store_true')
    parser.add_argument('--explore',action='store_true',help='accept guarded simulation-only velocity from the local bridge')
    parser.add_argument('--body-profile',choices=['rectangular','general_slow','low_speed_straight','general_cruise','general_fast'],default='rectangular')
    parser.add_argument('--guarded-corners',action='store_true')
    parser.add_argument('--lateral-observation',action='store_true')
    parser.add_argument('--camera-columns',type=int,default=None,help='camera ray columns (default env GO2_CAMERA_COLUMNS or 80)')
    parser.add_argument('--camera-rows',type=int,default=None,help='camera ray rows (default env GO2_CAMERA_ROWS or 60)')
    parser.add_argument('--camera-hz',type=float,default=None,help='camera capture rate (default env GO2_CAMERA_HZ or 5)')
    opts = parser.parse_args()
    if opts.headless and not (opts.demo or opts.explore): parser.error('--headless requires --demo or --explore')
    if opts.stride < 1: parser.error('stride must be positive')
    try:
        drive(opts)
    except (KeyboardInterrupt, BrokenPipeError, ConnectionResetError):
        pass
