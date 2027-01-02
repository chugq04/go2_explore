"""ROS2 extension of keyboard mapping. Consumes only FAST-LIO estimates and point clouds."""
import json
import math
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from geometry_msgs.msg import PoseStamped, Point
from nav_msgs.msg import Path as RosPath, OccupancyGrid
from std_msgs.msg import String
from visualization_msgs.msg import Marker

from mapping.bridge import Mapping, RIG, ROOT, stamp, quaternion, vector
from mapping.packets import send, VELOCITY, CONTACT
from .recovery import StopEvidence
from .planner import Explorer
from .mission_progress import MissionProgress


def json_value(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return value.tolist()
    raise TypeError(type(value).__name__)


class ExplorationMapping(Mapping):
    def __init__(self,sock,folder,config,exit_on_finish=True,*,run_options=None):
        super().__init__(sock,folder)
        self.config=config
        self.gap=None;self.gap_time=-10.
        self.progress=MissionProgress(config);self.last_checkpoint=-1.
        self.last_camera_checkpoint=0.
        self.folder=folder
        root=ROOT
        files=['exploration/planner.py','exploration/search.py','exploration/view_coverage.py',
               'exploration/guidance.py','exploration/ros.py','mapping/drive.py','locomotion.py',
               'exploration/async_select.py','exploration/sweep.py','exploration/portals.py',
               'exploration/envelope_map.py','exploration/cruise.py','exploration/cruise_tiles.json']
        if config.get('camera_coverage_enabled'):
            files.extend(['exploration/camera_gain.py','exploration/camera_coverage.py','mapping/camera_sensor.py',
                          'exploration/home_control.py','exploration/home_observation.py',
                          'exploration/return_route.py','exploration/camera_panel.py',
                          'exploration/camera_objective.py','exploration/interior.py','exploration/mission_progress.py',
                          'exploration/boundary.py','exploration/voxel.py','exploration/gap_views.py',
                          'exploration/visual_route.py','exploration/roof_views.py','exploration/aisle.py',
                          'mapping/bridge.py','mapping/traffic.py','robot/calibration.json'])
        if config.get('body_envelope')=='general_fast':files.extend(['exploration/fast_tiles.json','exploration/home_field.py'])
        if config.get('camera_route') in ('flow','glide','adaptive'):files.extend(['exploration/curve.py','exploration/corner_tiles.json'])
        if config.get('camera_route')=='adaptive':
            files.extend(['exploration/adaptive_route.py','exploration/closing_views.py',
                          'exploration/branch_views.py','exploration/view_queue.py','mapping/sim_layout.py'])
        if config.get('camera_route') in ('glide','adaptive'):files.extend(['exploration/glide.py','exploration/residual_views.py'])
        if config.get('row_sweeps'):files.append('exploration/row_route.py')
        self.motion_guard=None
        self.imu_time=0.
        if config.get('local_navigation'):
            from .local_motion import MotionGuard
            self.motion_guard=MotionGuard()
            files.extend(['exploration/local_motion.py','exploration/transient.py','exploration/local_route.py',
                          'exploration/spline.py'])
            if config.get('lateral_observation'):
                files.extend(['exploration/lateral.py','exploration/lateral_profile.json'])
        self.source_hashes={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files}
        (folder/'launch.json').write_text(json.dumps(dict(config=config,source_hashes=self.source_hashes,
            exit_on_finish=bool(exit_on_finish),hardware_connection=False,
            run_options=run_options),indent=2)+'\n')
        self.explorer=None
        self.home_control=None;self.home_requested=False;self.progress_at=None
        self.departure=None;self.progress_cells=0;self.last_panel=-1.;self.last_camera_count=0
        self.camera_pub=self.create_publisher(String,'/exploration/camera_view',1)
        self.poses={};self.pending=[]
        self.camera_pending={};self.camera_frames_processed=0;self.camera_frames_dropped=0
        self.terminal=False;self.evaluation=None;self.manual=False;self.last_log=-10.
        self.status_pub=self.create_publisher(String,'/exploration/status',2)
        self.plan_pub=self.create_publisher(RosPath,'/exploration/path',2)
        self.grid_pub=self.create_publisher(OccupancyGrid,'/exploration/observations',2)
        self.goal_pub=self.create_publisher(Marker,'/exploration/goal',2)
        self.last_good_scan=None
        self.previous_estimate=None
        self.mode_events=[]
        self.bridge_fault=None
        self.first_sensor_time=None
        self.applied_commands=[]
        self.exit_on_finish=bool(exit_on_finish)
        self.attempt_number=1
        self.finished_attempts=[]
        self.contact_observation=None
        self.contact_history=[]
        self.conflict_snapshot_written=False
        self._conflict_fingerprints=set()
        self.conflict_pub=self.create_publisher(Marker,'/exploration/conflicts',2)

    def send_control(self,kind,ns,payload=b''):
        try:send(self.sock,kind,ns,payload)
        except (BrokenPipeError,ConnectionResetError):
            # The GUI can close with pending ROS callbacks. Continue draining
            # the socket so the final physics evaluation packet is not lost.
            pass

    def packet(self,kind,ns,payload):
        if kind==b'I':self.imu_time=ns*1e-9
        if kind==b'J':
            if not self.manual and not self.terminal and self.config.get('return_home',False):
                self.home_requested=True
            return
        if kind==b'K':
            # Only camera-local first returns and relative sensor rig, no world
            # truth pose or furniture identity crosses this interface.
            if len(payload)<64 or (len(payload)-64)%12:
                self.camera_frames_dropped+=1;return
            if not self.config.get("camera_coverage_enabled"):return
            self.camera_pending[ns]=payload
            if len(self.camera_pending)>30:
                del self.camera_pending[min(self.camera_pending)];self.camera_frames_dropped+=1
            self._process_camera_frames()
            return
        if kind==b'A':
            requested_auto=bool(payload[0])
            if requested_auto and self.terminal and not self.bridge_fault:
                self.restart_attempt(ns*1e-9)
            self.manual=not requested_auto
            self.mode_events.append(dict(time=ns*1e-9,mode='manual' if self.manual else 'automatic'))
            if self.explorer:
                if self.home_control is not None:
                    self.home_control.close();self.home_control=None
                self.home_requested=False;self.progress_at=None
                if self.explorer.camera_objective is not None and not self.terminal:
                    self.explorer.camera_objective.reset()
                    self.departure=None
                self.explorer.invalidate_route()
                self.explorer.manual=self.manual
        elif kind==b'D':
            self.applied_commands.append([ns*1e-9,*VELOCITY.unpack(payload)])
        elif kind==b'C':
            self.contact_observation=(ns*1e-9,CONTACT.unpack(payload)[0])
            self.contact_history.append(self.contact_observation)
            self.contact_history=self.contact_history[-30:]
        elif kind==b'E':
            self.evaluation=json.loads(payload)
            if self.explorer is not None and (self.evaluation['fell'] or self.evaluation['contacts']):
                self.explorer.fault='physics_evaluation_failed'
            self.write_report()
        else:
            super().packet(kind,ns,payload)
            if kind==b'I' and ns % 100000000 == 0 and not self.terminal:
                now=ns*1e-9
                try:
                    self.send_control(b'B',ns)
                    if self.first_sensor_time is None:self.first_sensor_time=now
                    if self.last_good_scan is None:
                        if now-self.first_sensor_time>6.0:self.abort('no_synchronized_geometry',now)
                    elif now-self.last_good_scan>1.0:
                        self.abort('estimated_geometry_timeout',now)
                except (BrokenPipeError,ConnectionResetError): pass

    def stop_evidence(self,now):
        e=self.explorer
        velocity=(float('inf'),)*3
        if e is not None and len(e.history)>=3:
            samples=np.asarray([p for p in e.history if now-.65<=p[0]<=now])
            if len(samples)>=3 and samples[-1,0]-samples[0,0]>=.35:
                dt=samples[-1,0]-samples[0,0]
                xy=(samples[-1,1:3]-samples[0,1:3])/dt
                yaw=samples[-1,3];c,s=np.cos(yaw),np.sin(yaw)
                w=(samples[-1,3]-samples[0,3]+np.pi)%(2*np.pi)-np.pi
                velocity=(float(c*xy[0]+s*xy[1]),float(-s*xy[0]+c*xy[1]),float(w/dt))
        commands=[p for p in self.applied_commands if now-2.<=p[0]<=now+.2]
        last_zero=None;last_t=None
        for sample in reversed(commands):
            if max(abs(x) for x in sample[1:])>1e-8:break
            last_zero=sample[0]
            if last_t is None:last_t=sample[0]
        fresh=last_t is not None and abs(now-last_t)<.35
        hold=0. if not fresh or last_zero is None else max(0.,now-last_zero)
        contact=self.contact_observation
        recent_contact=[p for p in self.contact_history if now-.7<=p[0]<=now+.2]
        no_contact=bool(contact and abs(now-contact[0])<.35 and contact[1]
                        and len(recent_contact)>=4 and all(p[1] for p in recent_contact))
        return StopEvidence(hold,velocity,no_contact,fresh and hold>=.5)

    def restart_attempt(self,now):
        """Explicit T retry: preserve observations, retain the previous result as history."""
        if self.explorer is None or self.bridge_fault:return
        e=self.explorer
        self.terminal=False
        self.manual=False
        e.manual=False
        if self.home_control is not None:self.home_control.close()
        self.home_control=None;self.home_requested=False;self.progress_at=None
        self.progress=MissionProgress(self.config)
        e.coverage.reset();e.view_coverage.reset()
        if e.camera_objective is not None:e.camera_objective.reset()
        self.departure=None;self.gap=None;self.gap_time=-10.
        e.result=None;e.view_result=None
        e._coverage_last=-float('inf')
        e.began=now
        e.invalidate_route()
        e.last_plan=-float('inf')
        e.last_gain_time=now
        self.attempt_number+=1
        print('Exploration retry %d: observations retained, attempt timer restarted.'%self.attempt_number,flush=True)

    def finish_attempt(self,key):
        e=self.explorer
        if e is None or self.terminal:return
        self.terminal=True
        self.finished_attempts.append(dict(attempt=self.attempt_number,finished_at=key*1e-9,
            coverage=e.completion_report()))
        if not self.exit_on_finish:
            self.manual=True
            e.manual=True
        self.write_report()
        self.save()
        if self.exit_on_finish:
            self.send_control(b'X',key)
        else:
            notice=dict(state=e.active_result.state,reasons=e.active_result.reasons,attempt=self.attempt_number)
            if self.home_control:
                notice['state']='HOME REACHED' if self.home_control.success else 'RETURN FAILED'
                if self.home_control.success and e.active_result.state=='PARTIAL_UNRESOLVED':
                    notice['state']='PARTIAL / HOME REACHED'
            self.send_control(b'H',key,json.dumps(notice,default=json_value).encode('utf-8'))
            print('Exploration finished: %s; HOLD, windows and mapping remain open. '
                  'WASD/QE: manual, T: retry, Esc: quit. Reasons: %s'%
                  (e.active_result.state,', '.join(e.active_result.reasons)),flush=True)

    def abort(self,reason,now):
        if self.terminal:return
        self.bridge_fault=reason
        if self.explorer is not None:
            self.explorer.fault=reason
            self.explorer.tick(now)
        self.terminal=True
        self.write_report()
        print('Exploration ABORTED:',reason,flush=True)
        self.send_control(b'V',round(now*1e9),VELOCITY.pack(0.,0.,0.))
        self.send_control(b'X',round(now*1e9))

    def _process_camera_frames(self):
        e=self.explorer
        if e is None or e.camera_coverage is None:return
        for stamp in sorted(list(self.camera_pending)):
            estimated=self.poses.get(stamp)
            if estimated is None:
                times=sorted(self.poses)
                position=int(np.searchsorted(times,stamp))
                if position==0 or position==len(times):continue
                lo,hi=times[position-1],times[position]
                if hi-lo>120000000:
                    self.camera_pending.pop(stamp);self.camera_frames_dropped+=1;continue
                from scipy.spatial.transform import Slerp
                alpha=(stamp-lo)/float(hi-lo)
                estimated=np.eye(4)
                estimated[:3,3]=(1-alpha)*self.poses[lo][:3,3]+alpha*self.poses[hi][:3,3]
                estimated[:3,:3]=Slerp([0.,1.],Rotation.from_matrix(
                    np.stack([self.poses[lo][:3,:3],self.poses[hi][:3,:3]])))([alpha]).as_matrix()[0]
            payload=self.camera_pending.pop(stamp)
            rig=np.frombuffer(payload[:64],dtype='<f4').astype(float).reshape(4,4)
            points=np.frombuffer(payload[64:],dtype='<f4').reshape(-1,3)
            if not np.isfinite(rig).all() or not np.allclose(rig[3],[0,0,0,1],atol=1e-5):
                self.camera_frames_dropped+=1;continue
            # Camera-time pose is exact or interpolated between bracketing
            # FAST-LIO states <=120ms apart, never nearest/extrapolated truth.
            T=estimated@self.body_base@rig
            world=points@T[:3,:3].T+T[:3,3]
            if not self.terminal:
                admitted=world
                if self.motion_guard is not None:
                    keep=self.motion_guard.camera_mask(world,stamp*1e-9)
                    e.camera_objective.add_geometry(world[~keep])
                    admitted=world[keep]
                update=e.camera_coverage.observe(admitted,T[:3,3],stamp*1e-9)
                self.last_camera_count=update['confirmed_surface_voxels']
            if self.camera_pub.get_subscription_count() and stamp*1e-9-self.last_panel>=.48:
                self.last_panel=stamp*1e-9
                self._publish_camera(e,points,world,self.last_panel)
            e.camera_extrinsic=rig
            self.camera_frames_processed+=1

    def _publish_camera(self,e,points,world,t):
        ledger=e.camera_coverage
        keys=[k[:2] for k,v in ledger.records.items() if v>=ledger.required_frames]
        cells=np.asarray(list(dict.fromkeys(keys)),float).reshape(-1,2)
        xy=(cells[::max(1,len(cells)//3500)]+.5)*ledger.resolution
        trajectory=np.asarray(e.history[::max(1,len(e.history)//800)]).reshape(-1,4)[:,1:3]
        phase=('RETURN HOME / '+self.home_control.phase) if self.home_control else ('HOLD' if self.terminal else 'MANUAL' if self.manual else 'EXPLORE')
        missing=[]
        objective=e.camera_objective
        if objective.gaps is not None and e.boundary_trusted and self.home_control is None:
            missing=((np.argwhere(objective.gaps)+objective.origin+.5)*ledger.resolution).round(3)
        msg=dict(floor_gap=self.gap,missing_floor=missing,boundary=e.boundary_result.report() if e.boundary_result else None,points=points.astype(float).round(5),world_points=world.round(4),K=RIG['K'],resolution=RIG['resolution'],
                 confirmed=ledger.seen(world),stamp=t,speed=math.hypot(*self.applied_commands[-1][1:3]) if self.applied_commands else 0.,
                 distance_home=float(np.linalg.norm(e.pose[:2]-e.start[:2])),phase=phase,confirmed_cells=self.last_camera_count,
                 trajectory=trajectory.round(3),pose=e.pose,home=e.start[:2],surfaces=xy.round(3),reason=e.last_reason)
        self.camera_pub.publish(String(data=json.dumps(msg,default=json_value,separators=(',',':'))))

    def _mission_command(self,t):
        e=self.explorer
        if not self.config.get('return_home') or e.manual or e.fault:return e.tick(t)
        if self.home_control is None:
            cmd=e.tick(t)
            if e.fault or e.active_result is None:return cmd
            if self.progress_at is None or self.last_camera_count>=self.progress_cells+30:
                self.progress_at=t;self.progress_cells=self.last_camera_count
                if e.camera_objective is not None:
                    e._last_substantial_view_gain=t
            if self.config.get('inspect_interior') and t-self.gap_time>=2.:
                if self.config.get('camera_component_inspection'):
                    from .gap_views import floor_components
                    gaps=floor_components(e)
                    self.gap=gaps[0] if gaps else None
                else:
                    from .interior import floor_gap
                    self.gap=floor_gap(e)
                self.gap_time=t
            reason=self.progress.update(t,e.pose,self.last_camera_count)
            if self.home_requested:reason='operator_request'
            elif e.active_result.state=='PARTIAL_UNRESOLVED':
                reason=e.active_result.reasons[0] if e.camera_objective else 'exploration_terminal'
            elif e.active_result.state=='COVERAGE_COMPLETE' and reason is None:
                reason='camera_coverage_complete' if e.camera_objective else 'exploration_terminal'
            elif getattr(e,'_blocked_return',False):reason='persistent_blockage_partial'
            elif t-e.began>=self.config['max_duration_s']:reason='exploration_budget'
            elif (t-self.progress_at>=self.config.get('camera_stall_s',35.) and
                  (e.goal is None or e.follower.reason!='tracking') and not self.gap):
                reason='no_active_view_partial'
            if reason is None:return cmd
            if e.camera_objective is not None:
                if reason!='camera_coverage_complete' and e.active_result.state!='PARTIAL_UNRESOLVED':
                    e._refresh_geometry()
                    e.camera_objective.update(e,t,reason)
                filename='camera_at_return.npz' if self.attempt_number==1 else 'camera_at_return_%d.npz'%self.attempt_number
                self.departure=dict(time_s=t,trigger=reason,coverage=e.completion_report(),
                                    evidence=e.camera_coverage.report(),file=filename)
                e.camera_coverage.save(self.folder/filename)
                masks=filename.replace('camera_at_return','targets_at_return')
                e.camera_objective.assess(e)
                e.camera_objective.save(self.folder/masks)
                self.departure['masks']=masks
            from .home_control import HomeControl
            self.home_control=HomeControl(e);self.home_control.start(t,reason)
            print('RETURN HOME',reason,'target',e.start[:2],flush=True)
            return (0.,0.,0.)
        cmd=self.home_control.step(t)
        if e.camera_objective is not None:
            # A new surface or a changed boundary on the way home invalidates
            # normal completion. Never promote a protective return en route.
            if self.home_control.done or (e.active_result.state=='COVERAGE_COMPLETE'
                                          and t-e._coverage_last>=self.config['coverage_period_s']):
                e._refresh_geometry()
                e._coverage_last=t
                if e.active_result.state=='COVERAGE_COMPLETE':
                    if e.camera_objective.update(e,t).state!='COVERAGE_COMPLETE':
                        e.camera_objective.partial('coverage_invalidated_on_return')
        e.last_reason=self.home_control.phase;e.last_command=np.asarray(cmd)
        return cmd

    def odom(self,msg):
        super().odom(msg)
        if self.level is None:return
        p=msg.pose.pose.position;q=msg.pose.pose.orientation
        T=np.eye(4);T[:3,3]=[p.x,p.y,p.z]
        T[:3,:3]=Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix()
        key=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
        self.poses[key]=self.level@T
        if len(self.poses)>200:del self.poses[min(self.poses)]
        ready=[];waiting=[]
        for cloud in self.pending:
            ns=cloud.header.stamp.sec*10**9+cloud.header.stamp.nanosec
            if ns in self.poses:ready.append(cloud)
            elif ns>key-1000000000:waiting.append(cloud)
        self.pending=waiting
        for cloud in ready:self._process_scan(cloud)
        self._process_camera_frames()

    def scan(self,msg):
        key=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
        if key not in self.poses:
            self.pending.append(msg)
            self.pending=self.pending[-20:]
            return
        self._process_scan(msg)

    def _process_scan(self,msg):
        super().scan(msg)
        if self.level is None or self.bridge_fault or (self.terminal and self.exit_on_finish):return
        key=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
        body=self.poses.get(key)
        if body is None:return  # Never combine a cloud with an unrelated pose.
        base=body@self.body_base
        pose=np.array([base[0,3],base[1,3],np.arctan2(base[1,0],base[0,0])])
        t=key*1e-9
        if self.last_good_scan is not None and t<=self.last_good_scan:return
        if self.previous_estimate is not None:
            old_t,old_pose=self.previous_estimate
            dt=t-old_t
            if dt<=0:return
            if dt<.6 and (np.linalg.norm(pose[:2]-old_pose[:2])>max(.25,dt*.8) or abs((pose[2]-old_pose[2]+np.pi)%(2*np.pi)-np.pi)>.4):
                self.abort('estimated_pose_jump',t);return
        if self.explorer is not None and (base[2,2]<.90 or not .20<base[2,3]<.48):
            self.abort('estimated_attitude_or_height_invalid',t);return
        self.previous_estimate=(t,pose.copy())
        self.last_good_scan=t
        if self.explorer is None:
            self.explorer=Explorer(self.config,pose)
            self.explorer.manual=self.manual
            # Spawn during stationary map initialization. No snapshot or goal
            # is submitted until the ordinary mission and safety checks run.
            if self.config.get('camera_route') in ('glide','adaptive') and self.config.get('async_selection'):
                self.explorer.warm_selector()
        xyz=np.ndarray((msg.width,3),'<f4',buffer=msg.data,strides=(msg.point_step,4))
        world=xyz@self.level[:3,:3].T+self.level[:3,3]
        sensor=(body@np.asarray(RIG['T_body_from_lidar']))[:3,3]
        t=key*1e-9
        if self.motion_guard is not None:
            self.motion_guard.observe(self.explorer.map,world,sensor,t)
        self.explorer.observe(world,sensor,pose,t,motion=self.motion_guard)
        if self.terminal:
            # Continue collecting real observations during manual inspection,
            # without reclassifying the already finished attempt as success.
            self.send_control(b'V',key,VELOCITY.pack(0.,0.,0.))
            if t-self.last_log>2.:
                self.last_log=t
                self.visualize(msg.header.stamp)
            return
        self.explorer.motion_evidence=self.stop_evidence(t)
        cmd=(0.,0.,0.) if t<4. else self._mission_command(t)
        if self.motion_guard is not None and not self.manual:
            cmd=self.motion_guard.filter(self.explorer,cmd,t,self.imu_time,self.home_control)
            if self.home_control is not None:self.home_control.last_command=cmd
        if self.explorer.current_conflict:self.save_conflict_snapshot()
        self.send_control(b'V',key,VELOCITY.pack(*cmd))
        if self.explorer.active_result is None:return
        report=self.explorer.report()
        if self.config.get('return_home') and t-self.last_checkpoint>=1.:
            self.last_checkpoint=t
            row=dict(t=t,attempt=self.attempt_number,pose=pose,cmd=cmd,cells=self.last_camera_count,
                     progress=self.progress.report(),goal=self.explorer.goal,reason=self.explorer.last_reason,
                     coverage_state=self.explorer.active_result.state,
                     return_trigger=self.home_control.reason if self.home_control else None,
                     phase=self.home_control.phase if self.home_control else 'manual' if self.manual else 'exploring')
            if self.explorer.camera_objective is not None:
                if self.config.get('camera_route') in ('flow','glide','adaptive'):
                    from .aisle import home_hits
                    row['home_obstacles']=self.explorer.map.conflict_evidence(home_hits(self.explorer))
                row['coverage_decision']=self.explorer.completion_report()
                row['planner']=dict(status=self.explorer.selection_stats.get('status'),
                                    worker=report.get('candidate_worker'),
                                    active_search=(self.explorer.last_plan_info.get('search_space')
                                                   if self.explorer.goal is not None and self.home_control is None else None))
                if t-self.last_camera_checkpoint>=45.:
                    self.last_camera_checkpoint=t
                    self._camera_checkpoint(t)
            with (self.folder/'mission.jsonl').open('a') as log:log.write(json.dumps(row,default=json_value)+'\n')
        if self.home_control:report['return_home']=self.home_control.report()
        self.status_pub.publish(String(data=json.dumps(report,default=json_value)))
        if t-self.last_log>2.:
            self.last_log=t
            metric_label='LiDAR diagnostic (NOT camera coverage)' if self.explorer.camera_coverage is not None else 'coverage'
            if self.explorer.camera_coverage is not None:
                print('Camera evidence:',self.explorer.camera_coverage.report(),flush=True)
            print(('Explore %.1fs %s '+metric_label+' %.2f%% goal %s | %s') % (t,
                  self.explorer.active_result.state,100*self.explorer.lidar_completion_report()['fraction'],
                  self.explorer.goal,self.explorer.last_reason), 'cmd',cmd,
                  'control_reject',getattr(self.explorer,'last_control_rejection',None),flush=True)
            self.visualize(msg.header.stamp)
        if self.explorer.active_result.state=='ABORTED':
            self.abort(self.explorer.fault or 'exploration_aborted',t)
        elif self.home_control is not None:
            if self.home_control.done:
                print('HOME RESULT',self.home_control.report(),flush=True)
                self.finish_attempt(key)
        elif not self.config.get('return_home') and self.explorer.active_result.state in ('COVERAGE_COMPLETE','PARTIAL_UNRESOLVED'):
            self.finish_attempt(key)

    def _camera_checkpoint(self,t):
        """Atomic evidence only, never a successful result or a resume file."""
        data=self.explorer.camera_coverage.export()
        metadata=data.pop('metadata')
        metadata.update(checkpoint_only=True,attempt=self.attempt_number,stamp_s=t,
                        initial_pose=self.explorer.start,returning=self.home_control is not None)
        pending=self.folder/'camera_checkpoint.pending.npz'
        np.savez(pending,metadata_json=json.dumps(metadata,default=json_value),**data)
        pending.replace(self.folder/'camera_checkpoint.npz')

    def save_conflict_snapshot(self):
        e=self.explorer
        fingerprint=tuple(tuple(v) for v in e.current_conflict.get('voxels',[]))
        if fingerprint in self._conflict_fingerprints or len(self._conflict_fingerprints)>=3:return
        self._conflict_fingerprints.add(fingerprint)
        prefix=self.folder/('conflict_%03d'%len(self._conflict_fingerprints))
        observations=list(e.raw_observations)
        lengths=[len(p[1]) for p in observations]
        np.savez_compressed(str(prefix)+'_map.npz',origin=e.map.origin,resolution=e.map.resolution,
            hits=e.map.hits,free=e.map.free,raw_hit_history=e.map.raw_hit_history,
            free_scan_counts=e.map.free_scan_counts,support_hits=e.map.support_hits,height_sum=e.map.height_sum,
            evidence_count=e.evidence.count,evidence_anchor=e.evidence.anchor,
            evidence_multiview=e.evidence.multiview,evidence_requires_multiview=e.evidence.requires_multiview,
            history=np.asarray(e.history),start=e.start,
            scan_starts=np.cumsum([0]+lengths),scan_times=np.asarray([p[0] for p in observations]),
            scan_points=np.concatenate([p[1] for p in observations]) if observations else np.empty((0,3)),
            scan_sensors=np.asarray([p[2] for p in observations]),scan_poses=np.asarray([p[3] for p in observations]))
        report=e.report()
        report['candidate_cursor']=e._candidate_cursor
        motion=e.motion_evidence
        report['motion_evidence']=vars(motion) if motion is not None and np.isfinite(motion.velocity_body).all() else None
        prefix.with_suffix('.json').write_text(json.dumps(report,indent=2,default=json_value)+'\n')
        print('Current-pose conflict snapshot:',prefix,flush=True)

    def visualize(self,t):
        e=self.explorer
        path=RosPath();path.header.frame_id='world';path.header.stamp=t
        for x,y,a in e.follower.path:
            p=PoseStamped();p.header=path.header;vector(p.pose.position,[x,y,.05])
            p.pose.orientation=quaternion(Rotation.from_euler('z',a).as_matrix());path.poses.append(p)
        self.plan_pub.publish(path)
        conflicts=Marker();conflicts.header=path.header;conflicts.ns='current_pose_conflict';conflicts.id=77
        if e.current_conflict and e.current_conflict.get('centers'):
            conflicts.type=Marker.CUBE_LIST;conflicts.pose.orientation.w=1.
            vector(conflicts.scale,[e.map.resolution]*3)
            conflicts.color.r,conflicts.color.g,conflicts.color.b,conflicts.color.a=1.,.25,.05,.9
            conflicts.points=[Point(x=float(v[0]),y=float(v[1]),z=float(v[2])) for v in e.current_conflict['centers']]
        else:conflicts.action=Marker.DELETE
        self.conflict_pub.publish(conflicts)
        m=OccupancyGrid();m.header=path.header
        m.info.resolution=e.map.resolution;m.info.width,m.info.height=e.map.shape[:2]
        vector(m.info.origin.position,[*e.map.origin[:2],.015]);m.info.origin.orientation.w=1.
        values=np.full(e.map.shape[:2],-1,np.int8)
        values[e.map.support_hits>0]=30
        values[e.evidence.confirmed]=0
        values[e.grid['obstacle']]=100
        m.data=values.T.ravel().tolist();self.grid_pub.publish(m)
        if e.goal is not None:
            goal=Marker();goal.header=path.header;goal.ns='next_view';goal.id=1;goal.type=Marker.ARROW
            vector(goal.pose.position,[*e.goal[:2],.1]);goal.pose.orientation=quaternion(Rotation.from_euler('z',e.goal[2]).as_matrix())
            vector(goal.scale,[.5,.1,.1]);goal.color.g=1.;goal.color.a=1.;self.goal_pub.publish(goal)

    def close(self):
        if self.home_control:self.home_control.close()
        if self.explorer is not None:self.explorer.close()

    def write_report(self):
        if self.explorer is None:
            if self.bridge_fault:
                (self.folder/'exploration.json').write_text(json.dumps(dict(run_state='ABORTED',
                    fault=self.bridge_fault,physics_evaluation=self.evaluation,
                    mode_events=self.mode_events,truth_used_for_planning=False),indent=2)+'\n')
            return
        report=self.explorer.report();report['physics_evaluation']=self.evaluation
        if self.motion_guard is not None:report['local_motion']=self.motion_guard.report()
        if self.explorer.cfg.get('camera_route') in ('glide','adaptive'):
            report['selection_events']=self.explorer.selection_events
        if self.explorer.camera_coverage is not None:
            report['camera_coverage']=self.explorer.camera_coverage.report()
            self.explorer.camera_coverage.save(self.folder)
            report['camera_frame_transport']=dict(processed=self.camera_frames_processed,
                dropped=self.camera_frames_dropped,pending=len(self.camera_pending),pose_source='FAST_LIO_exact_or_bracketed_SE3_interpolation_max_120ms')
            report['coverage_objective']='camera_surface'
            report.pop('view_coverage',None)
            report['camera_at_return']=self.departure
            report['camera_completion_certified']=bool(self.explorer.active_result and
                self.explorer.active_result.state=='COVERAGE_COMPLETE' and not self.explorer.fault)
            report['lidar_completion_diagnostic']=self.explorer.lidar_completion_report()
            report['latest_camera_targets']=self.explorer.camera_objective.assess(self.explorer)
            self.explorer.camera_objective.save(self.folder/'camera_targets.npz')

        if self.config.get('return_home'):
            report['interior_floor_gap']=self.gap
            report['exploration_progress']=self.progress.report()
            if self.config.get('local_navigation'):
                from .aisle import home_hits
                m=self.explorer.map
                report['low_rays']=dict(m.low_ray_stats,active_near_home=m.conflict_evidence(home_hits(self.explorer)))
            report['return_home']=self.home_control.report() if self.home_control else {'phase':'NOT_STARTED'}
            report['home_distance_m']=float(np.linalg.norm(self.explorer.pose[:2]-self.explorer.start[:2]))
            report['home_reached']=bool(self.home_control and self.home_control.success and not self.explorer.fault)
        report['source_hashes_at_launch']=self.source_hashes
        report['mode_events']=self.mode_events
        report['exit_on_finish']=self.exit_on_finish
        report['attempt_number']=self.attempt_number
        report['finished_attempts']=self.finished_attempts
        report['held_after_finish']=self.terminal and not self.exit_on_finish and not self.bridge_fault
        report['applied_command_samples']=self.applied_commands
        if self.explorer.camera_coverage is not None:
            from .camera_objective import mission_state
            report['run_state']=mission_state(self.explorer.active_result,self.home_control,
                                              self.evaluation,self.explorer.fault)
        else:
            report['run_state']='ABORTED' if self.explorer.fault else report['coverage']['state']
        (self.folder/'exploration.json').write_text(json.dumps(report,indent=2,default=json_value)+'\n')
        np.savez_compressed(self.folder/'exploration_map.npz',origin=self.explorer.map.origin,
            resolution=self.explorer.map.resolution,ground_hits=self.explorer.map.support_hits,
            confirmed=self.explorer.evidence.confirmed,occupied=self.explorer.grid['obstacle'],
            overhead=self.explorer.grid['overhead'],trajectory=np.asarray(self.explorer.history),
            task=self.explorer.task())
        if self.explorer.coverage_metric=='view_3d' and self.explorer.view_masks is not None:
            e=self.explorer
            counts=e.view_return_counts
            if e.camera_objective is not None:
                counts=e.map.raw_hit_history.copy()
                ground=e.map.world_to_grid([0.,0.,e.map.ground_z])[2]
                counts[:,:,ground]=np.maximum(counts[:,:,ground],e.map.support_hits)
            np.savez_compressed(self.folder/'view_evidence.npz',origin=e.map.origin,
                fine_resolution=e.map.resolution,observation_resolution=e.view_coverage.observation_resolution,
                task=e.task_volume(),free_scan_counts=e.map.free_scan_counts,
                raw_hit_history=e.map.raw_hit_history,active_occupied=e.map.hits>0,
                ground_hits=e.map.support_hits,view_return_counts=counts,
                observed=e.view_masks['observed'],
                inferred=e.view_masks['inferred'],
                unknown=e.view_masks['unknown'])
