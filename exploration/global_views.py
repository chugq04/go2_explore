"""Bounded multi-target reachable-view search, not repeated unreachable goal A*.

All vertices/edges use the normal live-map snapshot 3-D checker. A budgeted
reachable subset may yield a useful verified observation route, but NEVER a
certificate that remaining views were exhausted. No hidden furniture map.
"""
import heapq,math,time
import numpy as np
from .search import wrap


def choose_reachable_view(e,max_wall_s=6.,max_expansions=600,step=.25,radius=3.5):
    start=tuple(e.pose);deadline=time.perf_counter()+max_wall_s
    stats=dict(status='GLOBAL_REACHABLE_SEARCH',expanded=0,edge_checks=0,searched_all=False,
               search_space='bounded_multi_target_se2',rejections={})
    if not e.valid(start,start):
        e._clear_active_path();stats.update(status='CURRENT_MAP_CONFLICT',current_check=e.last_rejection)
        e.selection_stats=stats;return 0.
    angle=start[2];c,s=math.cos(angle),math.sin(angle)
    def pose(k):
        i,j,h=k
        return (start[0]+step*(c*i-s*j),start[1]+step*(s*i+c*j),wrap(angle+h*math.pi/4))
    initial=(0,0,0);queue=[(0.,initial)];cost={initial:0.};parent={};best=None
    edge_cache={};seen_scores={}
    threshold=e.cfg.get('candidate_min_view_gain_m3',.003)
    trail=np.asarray([p[1:3] for p in e.history if e.now-90<p[0]<e.now-2.])
    while queue and stats['expanded']<max_expansions and time.perf_counter()<deadline:
        g,k=heapq.heappop(queue)
        if g>cost[k]+1e-9:continue
        stats['expanded']+=1;p=pose(k)
        distance=math.hypot(p[0]-start[0],p[1]-start[1]);turn=abs(wrap(p[2]-angle))
        if distance>=.24 or turn>=.39:
            gain=e._candidate_gain(p[:2],p[2]);seen_scores[k]=gain
            overlap=float(np.mean(np.linalg.norm(trail-p[:2],axis=1)<.35)) if len(trail) else 0.
            # Time accounts for actual pure-translation and pure-turn limits.
            score=gain*(1.-.8*overlap)/(2.+g)
            if gain>=threshold and (best is None or score>best[0]):best=(score,gain,k)
        i,j,h=k
        dx,dy=int(round(math.cos(h*math.pi/4))),int(round(math.sin(h*math.pi/4)))
        choices=[((i+dx,j+dy,h),step*math.hypot(dx,dy)/max(.05,e.cfg['speed_mps'])),
                 ((i-dx,j-dy,h),step*math.hypot(dx,dy)*1.2/max(.05,e.cfg['speed_mps'])),
                 ((i,j,(h+1)%8),(math.pi/4)/max(.1,e.cfg['yaw_speed_rps'])),
                 ((i,j,(h-1)%8),(math.pi/4)/max(.1,e.cfg['yaw_speed_rps']))]
        if not e.follower.allow_reverse:del choices[1]
        for q,dt in choices:
            if step*math.hypot(q[0],q[1])>radius:continue
            ng=g+dt
            if ng>=cost.get(q,float('inf')):continue
            pair=(k,q)
            if pair not in edge_cache:
                stats['edge_checks']+=1;edge_cache[pair]=e.valid(p,pose(q))
                if not edge_cache[pair]:
                    reason=getattr(e,'last_rejection',{}).get('reason','unknown')
                    stats['rejections'][reason]=stats['rejections'].get(reason,0)+1
            if not edge_cache[pair]:continue
            cost[q]=ng;parent[q]=k;heapq.heappush(queue,(ng,q))
    stats['budget_exhausted']=bool(queue)
    stats['scored_reachable']=len(seen_scores)
    e.selection_stats=stats
    if best is None:
        e._clear_active_path();stats['status']='SEARCH_INCOMPLETE' if queue else 'LOCAL_REACHABLE_EXHAUSTED'
        return 0.
    _,gain,k=best;keys=[k]
    while keys[-1]!=initial:keys.append(parent[keys[-1]])
    path=[pose(q) for q in reversed(keys)]
    e.follower.set_path(path);e.goal=np.array(path[-1]);e.goal_since=e.now;e.goal_timeout=e._path_timeout(path)
    stats['status']='SELECTED_GLOBAL_REACHABLE'
    e.last_plan_info=dict(reason='clear',search_space='bounded_multi_target_se2',expanded=stats['expanded'],
                         cost_seconds=cost[k],global_exhaustion_proven=False)
    return gain
