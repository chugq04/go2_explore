"""Saved ONLINE-map start-heading route diagnostic. No scene/truth inputs.
Only this script and start_connector_results are diagnostic outputs.
"""
from pathlib import Path
import sys,json,time,hashlib,math,argparse,unittest
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from tests.audit_view_run import restore
from exploration.search import astar,wrap
OUT=ROOT/'tests/start_connector_results'


def plain(v):
 if isinstance(v,np.generic):return v.item()
 if isinstance(v,np.ndarray):return v.tolist()
 raise TypeError(type(v).__name__)


def search(e,goal,seconds=30.,resolution=.10):
 counts=Counter();examples={};calls=0
 def valid(a,b):
  nonlocal calls
  calls+=1;ok=e.valid(a,b)
  if not ok:
   rejection=getattr(e,'last_rejection',{})
   reason=rejection.get('reason','unknown');counts[reason]+=1
   examples.setdefault(reason,dict(rejection))
  return ok
 t=time.perf_counter()
 path,info=astar(e.pose,goal,valid,resolution=resolution,headings=8,max_expansions=100000,
                 tolerance=.12,max_seconds=seconds)
 elapsed=time.perf_counter()-t
 verified=[bool(e.valid(a,b)) for a,b in zip(path,path[1:])]
 turns=[i for i,(a,b) in enumerate(zip(path,path[1:])) if np.linalg.norm(np.asarray(a[:2])-b[:2])<1e-8 and abs(wrap(b[2]-a[2]))>1e-6]
 reverse=[]
 for i,(a,b) in enumerate(zip(path,path[1:])):
  delta=np.asarray(b[:2])-a[:2]
  if delta @ [math.cos(a[2]),math.sin(a[2])]<-1e-8:reverse.append(i)
 return dict(start=e.pose.tolist(),goal=list(goal),path=path,info=info,wall_s=elapsed,
  all_edges_strictly_valid=bool(path) and all(verified),edge_validation=verified,
  first_turn_edge=turns[0] if turns else None,reverse_edges=reverse,
  validity_calls=calls,rejection_counts=dict(counts),rejection_examples=examples,
  budget_is_not_unreachability=info['reason']=='search_budget',
  position_tolerance_m=.12,exact_requested_pose_reached=bool(path) and np.linalg.norm(np.asarray(path[-1][:2])-goal[:2])<1e-8,
  terminal_position_error_m=float(np.linalg.norm(np.asarray(path[-1][:2])-goal[:2])) if path else None)


class FixtureTests(unittest.TestCase):
 def test_reverse_then_turn_without_initial_turn_permission(self):
  # True start yaw pi/4 is safe, but turning is allowed only after retreating
  # >=.25m along it. Every returned edge must satisfy the same swept predicate.
  yaw=math.pi/4;u=np.array([math.cos(yaw),math.sin(yaw)])
  def valid(a,b):
   pa=np.asarray(a[:2]);pb=np.asarray(b[:2]);turn=abs(wrap(a[2]-b[2]))>1e-8
   if turn:return pa@u<=-.24 and pb@u<=-.24
   return max(np.linalg.norm(pa),np.linalg.norm(pb))<2.
  goal=(-.7,-.1,0.)
  path,info=astar((0,0,yaw),goal,valid,resolution=.1,max_seconds=3.,max_expansions=100000)
  self.assertTrue(path,info);self.assertTrue(all(valid(a,b) for a,b in zip(path,path[1:])))
  self.assertLess(np.dot(np.asarray(path[1][:2]),u),0.)


def main(args):
 OUT.mkdir(exist_ok=True)
 paths=['exploration/planner.py','exploration/guidance.py','exploration/search.py','exploration/envelope_map.py','exploration/voxel.py','scene.xml','office.xml']
 hashes=lambda:{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in paths}
 before=hashes();e,a=restore(args.run);goal=a['goals'][-1]['goal']
 report=dict(scope='offline replay of saved ONLINE evidence; no truth map, no safety relaxation, no simulator motion proof',
  run=args.run,start=e.pose.tolist(),original_goal=goal,source_hashes_before=before,
  start_safe=bool(e.valid(e.pose,e.pose)),original_goal_pose_safe=bool(e.valid(goal,goal)),
  original_goal_pose_rejection=getattr(e,'last_rejection',None),results={})
 if args.reverse_only:
  report=json.loads((OUT/'report.json').read_text())
 pairs=[] if args.reverse_only else [('original_yaw',tuple(goal)),('free_goal_yaw',(goal[0],goal[1],None))]
 for name,g in pairs:
  e,_=restore(args.run);result=search(e,g,args.seconds,args.resolution)
  report['results'][name]=result
  (OUT/(name+'.json')).write_text(json.dumps(result,indent=2,default=plain)+'\n')
  print(name,result['info'],'valid',result['all_edges_strictly_valid'],'seconds',result['wall_s'],flush=True)
 # Deliberately test a small reverse-only prefix followed by a real SE(2)
 # search, not another straight-connector length sweep. Prefix safety uses the
 # actual saved current pose; restoring e.pose after the search does not alter
 # e.map.current_pose or the real unknown-space bootstrap.
 if args.reverse_first:
  e,_=restore(args.run);start=e.pose.copy()
  back=start.copy();back[:2]-=.10*np.array([math.cos(start[2]),math.sin(start[2])])
  prefix_ok=bool(e.valid(start,back))
  reverse=dict(prefix_start=start.tolist(),prefix_end=back.tolist(),prefix_valid=prefix_ok)
  if prefix_ok:
   e.pose=back
   rr=search(e,(goal[0],goal[1],None),args.seconds,args.resolution)
   if rr['path']:rr['path']=[start.tolist()]+rr['path']
   e.pose=start
   rr['edge_validation']=[bool(e.valid(a,b)) for a,b in zip(rr['path'],rr['path'][1:])]
   rr['all_edges_strictly_valid']=bool(rr['path']) and all(rr['edge_validation'])
   reverse['search']=rr
  else:reverse['rejection']=getattr(e,'last_rejection',None)
  report['reverse_first']=reverse
  (OUT/'reverse_first.json').write_text(json.dumps(reverse,indent=2,default=plain)+'\n')
 # Find one new visited-distant safe view among reached paths first. Any route
 # prefix remains executable under this static saved map, never a truth path.
 history=np.asarray(e.history)[:,1:3]
 candidates=[]
 for label,result in report['results'].items():
  for index,p in enumerate(result['path']):
   novelty=float(np.linalg.norm(history-np.asarray(p[:2]),axis=1).min())
   if novelty>.20 and e.valid(p,p):
    gain=float(e._candidate_gain(p[:2],p[2]));candidates.append((novelty,gain,label,index,p))
 if candidates:
  novelty,gain,label,index,p=max(candidates,key=lambda v:(v[0],v[1]))
  route=report['results'][label]['path'][:index+1]
  report['new_safe_view']=dict(pose=p,distance_from_actual_trajectory_m=novelty,predicted_gain=gain,
    path=route,all_edges_strictly_valid=all(e.valid(x,y) for x,y in zip(route,route[1:])),
    observed_coverage_added=False)
 else:report['new_safe_view']=None
 report['source_hashes_after']=hashes();report['source_files_changed_during_run']=before!=report['source_hashes_after']
 (OUT/'report.json').write_text(json.dumps(report,indent=2,default=plain)+'\n')
 print('report',OUT/'report.json',flush=True)


if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',default='mapping_output/20261226_003104_641178');p.add_argument('--seconds',type=float,default=30.);p.add_argument('--resolution',type=float,default=.1);p.add_argument('--unit',action='store_true')
 p.add_argument('--reverse-first',action='store_true');p.add_argument('--reverse-only',action='store_true')
 args=p.parse_args()
 if args.reverse_only:args.reverse_first=True
 if args.unit:unittest.main(argv=[sys.argv[0]],exit=True)
 else:main(args)
