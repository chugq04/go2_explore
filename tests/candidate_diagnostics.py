"""Read-only candidate/termination audit; no truth map or production edits.

Runs minimal isolated reproductions against production functions and inspects
saved estimator-only NPZ/PCD artifacts. The saved NPZ does NOT contain free/hits
3-D evidence, failed-goal history or stage counters, so no exact replay or claim
that the 11th real candidate is reachable is made.
"""
from pathlib import Path
import hashlib,json,math,sys,types
import numpy as np
from scipy import ndimage as ndi

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from exploration.planner import Explorer
from exploration.search import astar,PathFollower
from exploration.coverage import Coverage
from exploration.envelope_map import EnvelopeVoxelMap

OUT=ROOT/'tests/candidate_diagnostics_results'
RUN=ROOT/'mapping_output/20261225_211358_299648'
SOURCES=['exploration/planner.py','exploration/search.py','exploration/envelope_map.py','exploration/coverage.py']


def synthetic_current_blocker():
    grid=EnvelopeVoxelMap((-2,-2,-.2),.05,(80,80,40),profile='general_slow')
    grid.free.fill(1);grid.support_hits.fill(1)
    # An estimator-map obstacle, NOT a simulator furniture position.
    blocker=grid.world_to_grid([0.,0.,.10]);grid.hits[tuple(blocker)]=1
    start=(0.,0.,-.373)
    def valid(p,q):return bool(grid.check_segment(p,q,current_pose=start))
    results=[]
    for goal in [(1,0,0),(-1,0,math.pi),(0,1,math.pi/2)]:
        path,info=astar(start,goal,valid,max_expansions=20)
        results.append(dict(goal=goal,path_found=bool(path),info=info))
    raw=grid.check_pose(*start,current_pose=start)
    fallback=grid.check_segment(start,(.1,0,start[2]),current_pose=start)
    assert raw.reason==fallback.reason=='occupied'
    assert all(not r['path_found'] and r['info']['expanded']==0 for r in results)
    return dict(current_reason=raw.reason,blocker=blocker.tolist(),fallback_reason=fallback.reason,
                paths=results,interpretation='start occupied blocks every query before global reachability is assessed')


def synthetic_top_ten():
    e=Explorer.__new__(Explorer)
    shape=(80,80)
    e.grid={'supported':np.ones(shape,bool),'obstacle':np.zeros(shape,bool)}
    e.start_region=None;e.pose=np.array([0.,0.,0.]);e.now=5.;e.failed=[];e.history=[]
    e.cfg={'candidate_min_gain_m2':.001};e.goal_log=[];e.goal=None
    e.follower=PathFollower();e.last_plan_info={}
    class Map:
        resolution=.05;half_extents=np.array([.4,.25])
        def grid_to_world(self,indices):return (np.asarray(indices)+.5)*.05-2.
    e.map=Map()
    gains=[];checked=[]
    # Make the score spatially unique; rank-11 is intentionally reachable.
    def gain(xy,yaw=None):
        value=.5+float(xy[0])*.031+float(xy[1])*.017
        gains.append((value/(.5+np.linalg.norm(xy)),tuple(xy),yaw))
        return value
    e._candidate_gain=gain
    # Every attempted endpoint is rejected. Record if more than ten are tried.
    def valid(p,q):
        if np.allclose(p,q):checked.append(tuple(p))
        return False
    e.valid=valid
    result=e._select()
    first_gain_calls=len(gains)
    ranked=sorted([g for g in gains if .45<np.linalg.norm(g[1])<3.5],key=lambda x:x[0],reverse=True)
    assert result==0 and e.goal is None and len(checked)==10
    # Make one of the lower-ranked endpoints feasible in a second pass. It
    # must remain untouched because all ten higher-ranked endpoints consume the
    # attempted-candidate cap before any path-search budget is used.
    unchecked=next((xy,yaw) for _,xy,yaw in ranked if (*xy,yaw) not in checked)
    hidden=(*unchecked[0],unchecked[1]);second_checked=[]
    def only_hidden_valid(p,q):
        if np.allclose(p,q):
            second_checked.append(tuple(p))
            return np.allclose(p,hidden)
        return False
    e.valid=only_hidden_valid;e.goal=None
    second=e._select()
    assert second==0 and hidden not in second_checked and len(second_checked)==10
    assert only_hidden_valid(hidden,hidden)
    # Exact production cutoff, not a claim about which real saved-map view is safe.
    return dict(gain_calls_first_pass=first_gain_calls,endpoint_checks=len(checked),
                at_least_one_candidate_unchecked=len(gains)>20,
                explicitly_feasible_lower_endpoint=list(hidden),lower_endpoint_was_checked=False,
                no_astar_run=True,selected_gain=result,
                interpretation='ten invalid high-score endpoints exhaust the cap; lower-ranked safe views can be starved')


def synthetic_stale_path():
    e=Explorer.__new__(Explorer)
    e.grid={'supported':np.zeros((20,20),bool),'obstacle':np.zeros((20,20),bool)}
    e.start_region=None;e.pose=np.zeros(3);e.now=5.;e.failed=[];e.history=[]
    e.cfg={'candidate_min_gain_m2':.1}
    class Map:
        resolution=.05;half_extents=np.array([.4,.25])
        def grid_to_world(self,indices):return np.asarray(indices,dtype=float)*.05
    e.map=Map();e.follower=PathFollower();e.follower.set_path([(0,0,0),(1,0,0)])
    e._candidate_gain=lambda xy,yaw=None:0.
    e.valid=lambda p,q:False
    gain=e._select()
    assert gain==0 and e.goal is None and len(e.follower.path)==2
    # Independent valid-horizon callback demonstrates the stale command latent
    # in this retained path, not a claim the current reported blocker is safe.
    command=e.follower.command((0,0,0),lambda p,q:True)
    assert command[0]>0
    return dict(goal_after_failed_select=None,retained_path=e.follower.path,
                latent_command_if_horizon_clear=command,
                interpretation='failed selection clears goal but not old follower path; task/coverage and execution can disagree')


def synthetic_snap():
    start=(0.,0.,.373)
    # A narrow corridor allows translation in the actual direction, but not
    # changing yaw by 21 degrees simply to fit the global lattice.
    def valid(p,q):return abs(q[2]-p[2])<.02
    path,info=astar(start,(math.cos(.373),math.sin(.373),.373),valid)
    assert not path and info['reason']=='unsafe_heading_snap' and info['expanded']==0
    assert valid(start,(.05*math.cos(.373),.05*math.sin(.373),.373))
    return dict(info=info,actual_heading_straight_primitive_valid=True,
                interpretation='global eight-heading snap can reject a valid heading-constrained corridor without any search')


def synthetic_blacklist():
    e=Explorer.__new__(Explorer)
    e.now=0.;e.grid={'known_free':np.zeros((20,20),bool)};e.began=0.
    e.map=types.SimpleNamespace(shape=(20,20,30))
    e.result=None;e.manual=False;e.last_plan=0.;e.goal=np.array([1.,0.,0.]);e.goal_since=0.
    e.failed=[];e.follower=PathFollower();e.follower.reason='unsafe_swept_horizon'
    e.pose=np.array([0.,0.,0.]);e.last_gain_time=0.;e.fault=None
    e.cfg={'no_progress_partial_s':25.,'max_duration_s':90.}
    e.boundary_trusted=True;e.evidence=types.SimpleNamespace(confirmed=np.zeros((20,20),bool))
    e.coverage=Coverage(.05);e.task=lambda:np.ones((20,20),bool)
    def no_path_because_start_blocked():e.goal=None;return 0.
    e._select=no_path_because_start_blocked
    e.valid=lambda p,q:False
    e.tick(5.)
    assert len(e.failed)==1 and np.allclose(e.failed[0],(1.,0.,5.))
    return dict(blacklisted_goal=list(e.failed[0]),
                interpretation='unsafe control horizon blacklists the destination before distinguishing current-map conflict from goal/path failure')


def synthetic_partial():
    # Caller supplies no candidates when its CURRENT pose is blocked. Coverage
    # has no API argument to distinguish this from an exhausted safe-view search.
    c=Coverage(.05,unresolved_seconds=25.)
    task=np.ones((20,20),bool);observed=np.zeros_like(task);solid=np.zeros_like(task)
    a=c.check(task,observed,solid,boundary_trusted=True,task_fixed=True,now=0.)
    b=c.check(task,observed,solid,boundary_trusted=True,task_fixed=True,now=25.1)
    assert str(b.state.value)=='PARTIAL_UNRESOLVED' and 'unresolved_without_safe_viewpoint' in b.reasons
    return dict(initial=a.state.value,final=b.state.value,reasons=list(b.reasons),
                interpretation='generic absence of candidate evidence starts the no-view timer even without an exhaustive search')


def read_xyz_pcd(path):
    raw=path.read_bytes();head,data=raw.split(b'DATA binary\n',1)
    meta={line.split()[0]:line.split()[1:] for line in head.decode('ascii').splitlines() if line and not line.startswith('#')}
    fields=meta['FIELDS'];sizes=list(map(int,meta['SIZE']));types=meta['TYPE'];counts=list(map(int,meta.get('COUNT',['1']*len(fields))))
    offsets=np.cumsum([0]+[s*n for s,n in zip(sizes,counts)])
    total=int(meta['POINTS'][0]);dt=np.dtype({'names':fields,'formats':[('<f4' if t=='F' and s==4 else '<u4') if n==1 else ('<f4',(n,)) for t,s,n in zip(types,sizes,counts)],'offsets':offsets[:-1],'itemsize':int(offsets[-1])})
    cloud=np.frombuffer(data,dtype=dt,count=total)
    return np.column_stack([cloud[k] for k in 'xyz'])


def artifact_diagnostics():
    report=json.loads((RUN/'exploration.json').read_text());saved=np.load(RUN/'exploration_map.npz')
    origin=saved['origin'];r=float(saved['resolution']);pose=saved['trajectory'][-1,1:]
    blocker=np.asarray(report['last_control_rejection']['details']['voxel'])
    world=origin+(blocker+.5)*r
    occ=saved['occupied'];support=saved['ground_hits']>0
    # Match production circular support-neighbourhood assumption, not ground truth.
    rad=int(math.floor(report['config']['support_radius_m']/r));ix,iy=np.meshgrid(np.arange(-rad,rad+1),np.arange(-rad,rad+1),indexing='ij')
    supported=ndi.maximum_filter(support,footprint=(ix*ix+iy*iy)*r*r<=report['config']['support_radius_m']**2+1e-12,mode='constant')
    clear=ndi.distance_transform_edt(~occ)*r
    eligible=supported&~occ
    counts={'supported':int(supported.sum()),'nonoccupied_supported':int(eligible.sum())}
    # The measured profile's minimum bounding half-extent is reproduced from
    # its serialized report, so evolving source constants cannot change audit.
    box=np.asarray(report['body_envelope']['bounds_m']);half=np.max(abs(box[:,:2]),axis=0)
    eligible &= clear>min(half);counts['after_circular_prefilter']=int(eligible.sum())
    yy,xx=np.indices(occ.shape);spacing=int(round(.4/r));coarse=(yy%spacing==0)&(xx%spacing==0)
    ridge=clear>=ndi.maximum_filter(clear,size=3)-1e-9
    medial=ridge&((yy%spacing==0)|(xx%spacing==0));eligible &= coarse|medial
    counts['after_coarse_or_medial']=int(eligible.sum())
    cells=np.argwhere(eligible);xy=origin[:2]+(cells+.5)*r;distance=np.linalg.norm(xy-pose[:2],axis=1)
    nearby=xy[(distance>.45)&(distance<3.5)];counts['positions_in_candidate_annulus']=len(nearby)
    bounds=report.get('boundary_inference',{}).get('bounds')
    counts['known_blacklist_entries']='not saved'
    if bounds:
        b=np.asarray(bounds);within=(nearby[:,0]>=b[0])&(nearby[:,0]<=b[1])&(nearby[:,1]>=b[2])&(nearby[:,1]<=b[3])
        counts['positions_inside_task']=int(within.sum())
    cloud=read_xyz_pcd(RUN/'world.pcd')
    # Display map is a downsampled estimate, not the actual saved voxel hit array.
    local=cloud[np.linalg.norm(cloud[:,:2]-world[:2],axis=1)<.10]
    detail=dict(count=int(len(local)))
    if len(local):detail.update(z_min=float(local[:,2].min()),z_max=float(local[:,2].max()),z_quantiles=np.quantile(local[:,2],[0,.1,.5,.9,1]).tolist())
    grid=EnvelopeVoxelMap(origin,r,(occ.shape[0],occ.shape[1],54),profile=report['config']['body_envelope'])
    shape_cells=grid.envelope_cells(*pose)
    matches=shape_cells[(shape_cells==blocker).all(axis=1)]
    assert len(matches)==1,'Reported blocker does not intersect the current envelope'
    return dict(saved_run=str(RUN.relative_to(ROOT)),state=report['coverage']['state'],
        final_pose=pose.tolist(),blocker_index=blocker.tolist(),blocker_world_center=world.tolist(),
        blocker_world_z_interval=[float(origin[2]+blocker[2]*r),float(origin[2]+(blocker[2]+1)*r)],
        blocker_in_current_shape=True,projected_blocker_occupied=bool(occ[tuple(blocker[:2])]),
        projected_candidates=counts,nearby_estimated_display_points=detail,
        artifact_limitations=['No 3-D hit/free arrays saved; cannot reconstruct exact collision evidence.',
          'No failed-goal history, candidate scores, search attempts or stage counters saved; cannot replay exact selection.',
          'world.pcd is a display-copy estimate with different publication time and downsampling, not occupancy truth.'])


def main():
    before={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in SOURCES}
    result={'artifacts':artifact_diagnostics(),'reproductions':{
        'current_blocker':synthetic_current_blocker(),'top_ten':synthetic_top_ten(),
        'heading_snap':synthetic_snap(),'blacklist':synthetic_blacklist(),'stale_path':synthetic_stale_path(),'partial_status':synthetic_partial()}}
    after={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in SOURCES}
    result['production_hashes_before']=before;result['production_hashes_after']=after
    result['production_unchanged_during_audit']=before==after
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
