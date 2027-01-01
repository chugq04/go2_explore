"""Return-home mission controller; observed-map planning, no exploration tick.

Snapshot creation and live safety checks run in the caller thread. A daemon
worker sees only an independent snapshot. Closing never waits on a planner.
"""
import copy
import math
import queue
import threading
import time
import numpy as np
from .async_select import snapshot
from .return_route import plan_return,return_valid,tight_pivots,approach_tail
from .search import wrap

ZERO = (0., 0., 0.)


class HomeControl:
    def __init__(self, e):
        self.e=e
        cfg=getattr(e,'cfg',{})
        self.timeout=float(cfg.get('home_timeout_s',180.))
        self.plan_budget=float(cfg.get('home_plan_wall_s',8.))
        self.stall_timeout=float(cfg.get('home_stall_timeout_s',25.))
        self.max_attempts=int(cfg.get('home_max_plan_attempts',12))
        if (not all(math.isfinite(v) and v>0 for v in (self.timeout,self.plan_budget,self.stall_timeout))
                or self.max_attempts<1):raise ValueError('Invalid home-control budgets')
        self.phase='idle';self.done=False;self.success=False
        self.home=None;self.reason=None;self.started=None;self.finished=None
        self._follower=copy.copy(e.follower);self._follower.path=[]
        self._follower.allow_reverse=False
        self._replies=queue.Queue();self._thread=None;self._generation=0
        self._last_try=-float('inf');self._last_progress=None;self._progress_pose=None
        self._settle_since=None;self._events=[];self._attempts=0;self._last_plan=None
        self._observed_once=False
        self._observing=None
        self._last_now=None;self._closed=False;self.last_command=ZERO

    def start(self, now, reason):
        if self._closed:raise RuntimeError('HomeControl is closed')
        if self.started is not None:raise RuntimeError('HomeControl already started')
        now=float(now)
        if not math.isfinite(now):raise ValueError('Finite simulation time required')
        self.e.invalidate_route()
        self.home=np.asarray(self.e.start,dtype=float).copy()
        if self.home.shape!=(3,) or not np.isfinite(self.home).all():raise ValueError('Finite home SE2 required')
        self.reason=str(reason);self.started=now;self._last_now=now
        self._last_progress=now;self._progress_pose=np.asarray(self.e.pose,float).copy()
        self.phase='stopping';self.last_command=ZERO
        self._events.append(dict(time=now,event='home_started',trigger=self.reason))
        return ZERO

    def _finish(self, now, success, reason):
        self.done=True;self.success=bool(success);self.phase='succeeded' if success else 'failed'
        self.finished=float(now);self._generation+=1;self._follower.set_path([])
        self._events.append(dict(time=float(now),event=self.phase,reason=reason))
        self.failure_reason=None if success else reason
        self.last_command=ZERO
        return ZERO

    def _submit(self, now):
        if self._thread is not None and self._thread.is_alive():return
        if self._attempts>=self.max_attempts:
            self._finish(now,False,'return_plan_attempts_exhausted');return
        from .home_observation import unresolved
        cells=[] if self._observed_once else unresolved(self.e)
        state=snapshot(self.e)
        state.start=self.home.copy();state.follower.allow_reverse=False
        self._generation+=1;generation=self._generation
        start=np.asarray(state.pose,float).copy()
        replies=self._replies;budget=self.plan_budget
        def worker():
            try:
                deadline=time.perf_counter()+budget
                path,info=plan_return(state,max_wall_s=budget)
                if not path and cells and info.get('reason')=='unsafe_home':
                    from .home_observation import propose
                    approach=propose(state,cells,deadline)
                    if approach:
                        info=dict(info,observation=dict(path=approach,cells=cells))
                result=(generation,start,path,info,None)
            except Exception as exc:
                result=(generation,start,[],{},type(exc).__name__+': '+str(exc))
            replies.put(result)
        self._attempts+=1;self._last_try=now;self.phase='planning'
        self._thread=threading.Thread(target=worker,name='go2-home-plan',daemon=True)
        self._thread.start()

    def _poll(self, now):
        try:generation,start,path,info,error=self._replies.get_nowait()
        except queue.Empty:return
        if generation!=self._generation:return
        self._last_plan=dict(info)
        if error:self._last_plan.update(reason='planner_exception',error=error)
        observation=info.get('observation')
        if not path and observation is None:
            self.phase='replan_wait';return
        pose=np.asarray(self.e.pose,float)
        if np.linalg.norm(pose[:2]-start[:2])>.08 or abs(wrap(pose[2]-start[2]))>.12:
            self.phase='replan_wait';self._last_plan['acceptance']='stale_start';return
        if observation is not None:
            from .home_observation import valid,unresolved
            cells=unresolved(self.e)
            try:
                approach=np.asarray(observation['path'],dtype=float)
                accepted=(not self._observed_once and not path and info.get('reason')=='unsafe_home'
                          and cells and cells==observation['cells']
                          and approach.shape==(3,3)
                          and np.allclose(approach[0],start,atol=1.e-8,rtol=0.)
                          and valid(self.e,approach,cells))
            except (ValueError,TypeError,KeyError,IndexError):
                accepted=False
            if not accepted:
                self.phase='replan_wait';self._last_plan['acceptance']='observation_rejected';return
            approach=approach.tolist()
            self._last_plan['acceptance']='observation_only'
            self._observed_once=True
            self._observing=cells
            self._follower.set_path(approach)
            self.phase='following'
            self._events.append(dict(time=now,event='home_reobservation',path=approach,cells=cells))
            return
        try:
            path=[tuple(float(v) for v in p) for p in path]
            if (not np.isfinite(np.asarray(path)).all() or
                    math.dist(path[-1][:2],self.home[:2])>.15 or
                    any((b[0]-a[0])*math.cos(b[2])+(b[1]-a[1])*math.sin(b[2])< -1e-8
                        for a,b in zip(path,path[1:])) or
                    not all(return_valid(self.e,a,b) for a,b in zip(path,path[1:])) or
                    not self.e.valid(path[-1],path[-1]) or
                    (info.get('method')=='offset_home_approach' and not approach_tail(self.e,path))):
                self.phase='replan_wait';self._last_plan['acceptance']='latest_map_or_direction_rejected';return
        except (ValueError,TypeError,IndexError):
            self.phase='replan_wait';self._last_plan['acceptance']='malformed_path';return
        # Leave enough longitudinal room for a laterally offset endpoint
        # inside the original 15 cm settling disk. Never widen arrival.
        self._follower.final_position_limit=.04 if info.get('method')=='offset_home_approach' else .12
        tight=tight_pivots(self.e,path)
        self._follower.set_path(path,tight_pivots=tight);self.phase='following'
        self._last_plan['acceptance']='latest_map_verified'
        self._events.append(dict(time=now,event='return_route_accepted',poses=len(path),
                                 method=info.get('method'),path=path,tight_pivots=tight,
                                 paired_search=next((s for s in info.get('stages',[])
                                                    if s.get('method')=='paired_visibility'),None)))

    def _stopped(self):
        evidence=getattr(self.e,'motion_evidence',None)
        if evidence is None:return False
        try:
            velocity=np.asarray(evidence.velocity_body,float)
            return bool(velocity.shape==(3,) and np.isfinite(velocity).all()
                and np.linalg.norm(velocity[:2])<=.02 and abs(velocity[2])<=.05
                and evidence.no_contact_confirmed and evidence.command_zero_confirmed
                and evidence.hold_seconds>=.6)
        except (TypeError,ValueError,AttributeError):return False

    def step(self, now):
        now=float(now);self.last_command=ZERO
        if self.done or self._closed:return ZERO
        if self.started is None:return ZERO
        if not math.isfinite(now) or now<self._last_now:
            return self._finish(self._last_now,False,'invalid_or_reversed_clock')
        self._last_now=now
        if getattr(self.e,'manual',False):return self._finish(now,False,'manual_takeover')
        if getattr(self.e,'fault',None):return self._finish(now,False,'navigation_fault:'+str(self.e.fault))
        if now-self.started>=self.timeout:return self._finish(now,False,'return_timeout')
        pose=np.asarray(self.e.pose,float)
        if pose.shape!=(3,) or not np.isfinite(pose).all():return self._finish(now,False,'invalid_pose')
        if not self.e.valid(pose,pose):return self._finish(now,False,'current_pose_unsafe')
        distance=float(np.linalg.norm(pose[:2]-self.home[:2]))
        if distance<=.15:
            self.phase='settling';self._generation+=1;self._follower.set_path([])
            if self._settle_since is None:self._settle_since=now
            if now-self._settle_since>=.6 and self._stopped():return self._finish(now,True,'home_reached_and_stopped')
            return ZERO
        self._settle_since=None
        if np.linalg.norm(pose[:2]-self._progress_pose[:2])>=.05 or abs(wrap(pose[2]-self._progress_pose[2]))>=.10:
            self._progress_pose=pose.copy();self._last_progress=now
        if now-self._last_progress>=self.stall_timeout:return self._finish(now,False,'return_stalled')
        self._poll(now)
        if self.phase=='following':
            if self._observing is not None:
                from .home_observation import unresolved,visible
                if (unresolved(self.e)!=self._observing or
                        not visible(self.e,self._follower.path[-1],self._observing)):
                    self._events.append(dict(time=now,event='home_observation_changed'))
                    self._observing=None
                    self._follower.set_path([]);self.phase='replan_wait'
                    return ZERO
            # PathFollower.command is the existing real API; it calls the live
            # complete swept-volume validator over its stopping horizon.
            command=self._follower.command(pose,lambda a,b:return_valid(self.e,a,b),
                cruise_ok=(lambda _:False) if self._observing is not None
                else getattr(self.e,'_open_straight',None))
            if self._observing is not None and command[0]>0.:
                # Keep the same live tracking, braking and turning refuge veto
                # on a sensing leg. Do not alter the exploration follower.
                from .local_route import guard_corridor
                context=copy.copy(self.e)
                context.follower=self._follower
                context.last_plan_info=dict(adaptive=True)
                command=guard_corridor(context,command)
            if command[0]< -1e-10:return self._finish(now,False,'reverse_command_rejected')
            if self._follower.reason in ('unsafe_swept_horizon','path_tracking_deviation',
                    'reverse_primitive_requires_replan','arrived','idle'):
                self._observing=None
                self._events.append(dict(time=now,event='route_replan_required',
                    reason=self._follower.reason,index=self._follower.index,pose=pose.tolist(),
                    rejection=(getattr(self.e,'last_rejection',None)
                               if self._follower.reason=='unsafe_swept_horizon' else None)))
                self._follower.set_path([]);self.phase='replan_wait'
                return ZERO
            self.last_command=tuple(float(v) for v in command);return self.last_command
        if now-self._last_try>=1.:
            self._submit(now)
        return ZERO

    def obstructed(self,now):
        """The downstream traffic guard vetoed a restart on this leg."""
        if self.done or self._closed or self.phase!='following':
            return
        self._observing=None
        self._follower.set_path([])
        self.last_command=ZERO
        self.phase='replan_wait'
        self._events.append(dict(time=now,event='traffic_replan_required'))

    def report(self):
        pose=np.asarray(self.e.pose,float)
        distance=None if self.home is None else float(np.linalg.norm(pose[:2]-self.home[:2]))
        return dict(phase=self.phase,done=self.done,success=self.success,trigger=self.reason,
            home=None if self.home is None else self.home.tolist(),distance_to_home_m=distance,
            acceptance_radius_m=.15,required_stopped_s=.6,started=self.started,finished=self.finished,
            failure_reason=getattr(self,'failure_reason',None),plan_attempts=self._attempts,
            last_plan=self._last_plan,events=list(self._events),last_command=list(self.last_command),
            planner_pending=bool(self._thread is not None and self._thread.is_alive()),
            truth_used_for_planning=False,global_path_optimality_claimed=False)

    def close(self):
        self._closed=True;self._generation+=1;self._follower.set_path([]);self.last_command=ZERO
        if not self.done:
            self.done=True;self.success=False;self.phase='closed'
            self.failure_reason='controller_closed'
