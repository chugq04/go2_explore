"""Read-only online query profiling; fixed fixtures + real MID-360 original-scene scans.

No scene or production file edits. Output confined to performance_queries.
Run with MuJoCo environment: OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl python tests/profile_queries.py
"""
import argparse,cProfile,hashlib,io,json,pstats,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'tests/performance_queries'
from exploration.envelope_map import EnvelopeVoxelMap
from exploration.coverage import Coverage
from exploration.planner import Explorer


def timing(fn,n=10):
    values=[]
    for _ in range(n):
        t=time.perf_counter();fn();values.append((time.perf_counter()-t)*1000)
    return dict(n=n,min_ms=min(values),median_ms=float(np.median(values)),p95_ms=float(np.percentile(values,95)),max_ms=max(values))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--fixture-only',action='store_true');parser.add_argument('--tag',default='baseline')
    args=parser.parse_args();OUT.mkdir(exist_ok=True)
    sources=['exploration/planner.py','exploration/envelope_map.py','exploration/voxel.py','exploration/coverage.py']
    before={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources}
    result=dict(source_hashes=before,python=sys.version,fixture={},original_scene={})
    m=EnvelopeVoxelMap((-10,-10,-.2),.05,(400,400,54));m.free.fill(1);m.support_hits.fill(1)
    m.current_pose=(0,0,0,0)
    result['fixture']['envelope_cells_same_pose']=timing(lambda:m.envelope_cells(.013,.007,.237),50)
    counter=[0]
    def varied():
        counter[0]+=1;i=counter[0]
        return m.envelope_cells(.013+i*.00013,.007-i*.00011,.237+i*.00031)
    result['fixture']['envelope_cells_varied_pose']=timing(varied,50)
    result['fixture']['check_pose_clear']=timing(lambda:m.check_pose(0,0,.237),40)
    result['fixture']['check_segment_clear_15cm']=timing(lambda:m.check_segment((0,0,0),(.15,0,0)),10)
    m.free.fill(0)
    result['fixture']['check_pose_unknown_current']=timing(lambda:m.check_pose(0,0,0,current_pose=(0,0,0)),25)
    result['fixture']['check_segment_unknown_1cm']=timing(lambda:m.check_segment((0,0,0),(.01,0,0),current_pose=(0,0,0)),8)
    result['fixture']['query_2d']=timing(m.query_2d,10)
    mask=np.zeros((400,400),bool);mask[20:380,20:380]=True;known=np.zeros_like(mask);known[150:250,150:250]=True
    cov=Coverage(.05);clock=[0.]
    def coverage():clock[0]+=.1;return cov.check(mask,known,np.zeros_like(mask),now=clock[0])
    result['fixture']['coverage_check_dense_unknown']=timing(coverage,10)
    if not args.fixture_only:
        from run_office import load,lidar,mid360_pattern
        model,data=load();initial=np.array([data.qpos[0],data.qpos[1],0.])
        cfg=json.loads((ROOT/'exploration/office_start_prior.json').read_text());e=Explorer(cfg,initial)
        scans=[]
        for i in range(20):
            ranges,local=lidar(model,data,mid360_pattern(.1*i)[0][::3])
            sensor=data.site('lidar').xpos.copy();points=local@data.site('lidar').xmat.reshape(3,3).T+sensor
            scans.append((points,sensor))
        durations=[]
        for i,(points,sensor) in enumerate(scans):
            t=time.perf_counter();e.observe(points,sensor,initial,2+i*.1);durations.append((time.perf_counter()-t)*1000)
        result['original_scene']['observe_20_sweeps_ms']=dict(min=min(durations),median=float(np.median(durations)),max=max(durations))
        points,sensor=scans[0];clock=[5.]
        def update():clock[0]+=.1;return e.map.update(points,sensor,base_pose=initial,stamp=clock[0])
        result['original_scene']['map_update']=timing(update,5)
        result['original_scene']['valid_same_pose']=timing(lambda:e.valid(initial,initial),20)
        result['original_scene']['valid_forward_15cm']=timing(lambda:e.valid(initial,initial+[.15,0,0]),8)
        result['original_scene']['candidate_gain_one']=timing(lambda:e._candidate_gain(initial[:2]+[1,0],0),30)
        result['original_scene']['coverage_check']=timing(lambda:e.coverage.check(e.task(),e.evidence.confirmed,
                   np.zeros(e.map.shape[:2],bool),now=6.),5)
        e.now=6.
        pr=cProfile.Profile();t=time.perf_counter();pr.enable();gain=e._select();pr.disable()
        result['original_scene']['select_total_ms']=(time.perf_counter()-t)*1000
        result['original_scene']['select_gain']=gain;result['original_scene']['selection_stats']=e.selection_stats
        s=io.StringIO();pstats.Stats(pr,stream=s).strip_dirs().sort_stats('cumtime').print_stats(35)
        (OUT/(args.tag+'_select_profile.txt')).write_text(s.getvalue())
        np.savez_compressed(OUT/'sample_scans.npz',points=points,sensor=sensor,pose=initial)
    after={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources}
    result['production_unchanged_during_profile']=before==after
    (OUT/(args.tag+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
