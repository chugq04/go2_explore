"""Spawned-process candidate planning; live safety checking never uses worker maps.

Snapshots are immutable copies of the actually observed map, not ground truth.
Only one task is in flight. Returned paths must be connected and checked on the
latest map before execution. Worker failure/timeouts are explicit holds, not a
claim that the room has no reachable viewpoints. No fork of ROS/DDS threads.
"""
import copy
from collections import deque
import multiprocessing as mp
import queue
import time
import traceback
import numpy as np


class FrozenEvidence:
    def __init__(self,confirmed):self.confirmed=confirmed.copy()


def snapshot(explorer,predicted_pose=None):
    e=copy.copy(explorer);m=copy.copy(explorer.map)
    for name in ('hits','free','support_hits','height_sum'):
        setattr(m,name,getattr(m,name).copy())
    if explorer.cfg.get('local_navigation') and explorer.cfg.get('camera_route')=='adaptive':
        from .home_observation import unresolved
        e._home_observation_cells=unresolved(explorer)
    m.raw_hit_history=np.empty(0,np.uint16);m.free_scan_counts=np.empty(0,np.uint16)
    m._hit_meta={};m._frame_stamps=set()
    m._support_cache=None if explorer.map._support_cache is None else explorer.map._support_cache.copy()
    # Geometric voxel caches are safe, but carrying thousands of cached arrays to
    # another process is wasteful. The body model stays identical.
    for name in ('_geometry_signature','_geometry_mid','_geometry_half','_cell_cache','_overlap_cache'):
        if name in m.__dict__:del m.__dict__[name]
    e.map=m;e.pose=explorer.pose.copy()
    if explorer.camera_coverage is not None:
        # Worker only queries cell counts. Never copy every historic frame.
        ledger=explorer.camera_coverage
        e.camera_coverage=type(ledger)(ledger.resolution,ledger.required_frames,ledger.min_range,ledger.max_range)
        e.camera_coverage.records=ledger.records.copy()
        e.camera_coverage.floor_records=ledger.floor_records.copy()
        e.camera_coverage.nonfloor_records=ledger.nonfloor_records.copy()
        if explorer.cfg.get('camera_route'):
            obj=explorer.camera_objective
            e._route_targets=(obj.targets.copy(),obj.origin.copy())
        # Never copy the live mission state into the planner process.
        e.camera_objective=None
    # A predicted terminal pose may seed look-ahead search, but it is NOT an
    # actually occupied unknown-space bootstrap. Preserve the real pose for all
    # snapshot safety queries; a planned volume never becomes observed/free.
    e._physical_pose=explorer.pose.copy()
    e._prefetch_anchor=None
    if predicted_pose is not None:
        e.pose=np.asarray(predicted_pose,float).copy()
        e._prefetch_anchor=e.pose.copy()
    e.history=list(explorer.history);e.failed=list(explorer.failed);e.goal_log=[]
    e.selection_events=[]
    e._turn_count=None
    e.raw_observations=deque(maxlen=0);e._selector=None
    e.evidence=FrozenEvidence(explorer.evidence.confirmed)
    e.follower=copy.copy(explorer.follower);e.follower.path=list(explorer.follower.path)
    e.grid={key:value.copy() if isinstance(value,np.ndarray) else value for key,value in explorer.grid.items()}
    # A snapshot needs the last qualified masks but not the ~40 MB lifecycle
    # histories. These masks are replaced (never mutated) on the live side.
    e.view_return_counts=None
    e.view_result=None
    e.view_coverage=copy.copy(explorer.view_coverage);e.view_coverage.reset()
    e._prefetched_result=None
    e.plan_free=None
    return e


def _worker(requests,replies):
    # Page through *requests* only, never retain a map, path, score or verdict.
    pages={}
    while True:
        item=requests.get()
        if item is None:return
        identity,e=item;started=time.perf_counter();epoch=e._route_epoch
        try:
            if getattr(e,'_selection_mode',None)=='repair':
                from .local_route import worker
                gain=worker(e)
            elif getattr(e,'_global_search_request',False):
                from .global_views import choose_reachable_view
                gain=choose_reachable_view(e,max_wall_s=float(e.cfg.get('global_view_search_wall_s',6.)))
            else:
                mode=e._selection_mode
                e._view_page=pages.pop(mode,None)
                gain=e._select()
                if getattr(e,'_next_view_page',None) is not None:
                    pages[mode]=e._next_view_page
            replies.put(dict(identity=identity,path=e.follower.path,goal=e.goal,gain=gain,
                selection=e.selection_stats,info=e.last_plan_info,cursor=e._candidate_cursor,
                mode=getattr(e,'_selection_mode','normal'),epoch=epoch,
                patrol_cursor=getattr(e,'_patrol_cursor',0),
                pose=e.pose.tolist(),map_revision=e.map.revision,
                prefetch_anchor=None if e._prefetch_anchor is None else e._prefetch_anchor.tolist(),
                wall_s=time.perf_counter()-started,error=None))
        except Exception:
            replies.put(dict(identity=identity,error=traceback.format_exc(),wall_s=time.perf_counter()-started))


class AsyncSelector:
    def __init__(self):
        context=mp.get_context('spawn')
        self.requests=context.Queue(maxsize=1);self.replies=context.Queue(maxsize=1)
        self.process=context.Process(target=_worker,args=(self.requests,self.replies),daemon=True)
        self.process.start();self.pending=False;self.identity=0;self.submitted_at=None
        self.last_wall_s=0.;self.last_error=None

    def submit(self,explorer):
        if self.pending:return False
        if not self.process.is_alive():self.last_error='candidate_worker_exited';return False
        predicted=explorer.goal if explorer._selection_mode=='prefetch' else None
        state=snapshot(explorer,predicted)
        self.identity+=1
        self.requests.put_nowait((self.identity,state))
        self.pending=True;self.submitted_at=time.perf_counter()
        return True

    def poll(self):
        try:result=self.replies.get_nowait()
        except queue.Empty:
            if not self.process.is_alive():self.last_error='candidate_worker_exited'
            return None
        self.pending=False;self.last_wall_s=result['wall_s'];self.last_error=result.get('error')
        return result

    def close(self):
        if self.process.is_alive():
            try:self.requests.put_nowait(None)
            except queue.Full:pass
            self.process.join(timeout=.5)
            if self.process.is_alive():self.process.terminate();self.process.join(timeout=2)
        for q in (self.requests,self.replies):
            q.cancel_join_thread();q.close()
