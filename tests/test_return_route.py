"""Strict sensor-map return planner, not a simulated return-flight claim."""
from pathlib import Path
import hashlib
import math
import json
import copy
import sys
import unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from exploration.planner import Explorer
from exploration.test_planner import config
from exploration.return_route import plan_return
from exploration.search import wrap


def make(current=(1.6,0.,math.pi),home=(0.,0.,0.)):
    c=config();c.update(map_extent_m=8.,body_envelope='general_slow',speed_mps=.15,
                       yaw_speed_rps=.2,allow_reverse=False,planning_interpolation_m=0.)
    e=Explorer(c,home);e.pose=np.array(current,float)
    e.map.free.fill(1);e.map.support_hits.fill(3);e.map.current_pose=(*current,0.)
    e.history=[[float(i),*p] for i,p in enumerate((home,(.3,0.,0.),(.6,0.,0.),(1.,0.,0.),current))]
    return e


def translation_length(path):
    return sum(math.dist(a[:2],b[:2]) for a,b in zip(path,path[1:]))


def is_forward(path):
    return all((b[0]-a[0])*math.cos(b[2])+(b[1]-a[1])*math.sin(b[2])>=-1e-8 for a,b in zip(path,path[1:]))


def evidence_hash(e):
    h=hashlib.sha256()
    for a in (e.map.hits,e.map.free,e.map.support_hits,e.map.height_sum):h.update(a.tobytes())
    if e.start_region is not None:
        h.update(e.start_region.free.tobytes());h.update(e.start_region.support.tobytes())
    return h.hexdigest()


class ReturnRouteTests(unittest.TestCase):
    def test_near_home_oblique_entry_is_rechecked(self):
        e=make(current=(.22,0.,math.pi))
        e.cfg['home_shortcuts']=True
        original=e.valid
        def constrained(p,q):
            if math.dist(p[:2],q[:2])>.001 and abs(wrap(p[2]-math.pi))<.30:
                return False
            return original(p,q)
        e.valid=constrained
        path,info=plan_return(e,2.)
        self.assertEqual(info['method'],'near_home_oblique')
        self.assertLess(info['distance_error_m'],.12)
        self.assertTrue(is_forward(path))
        self.assertTrue(all(e.valid(a,b) for a,b in zip(path,path[1:])))

    def test_global_visibility_detour_without_history(self):
        e=make();e.history=[];e.cfg['home_shortcuts']=True
        m=e.map;idx=m.world_to_grid([.8,0.,.20]);m.hits[tuple(idx)]=4
        before=evidence_hash(e)
        path,info=plan_return(e,5.)
        self.assertTrue(path,info);self.assertTrue(is_forward(path))
        self.assertEqual(info['reverse_prefix_m'],0.)
        self.assertTrue(any(v['method']=='sparse_visibility' for v in info['stages']))
        self.assertTrue(all(e.valid(a,b) for a,b in zip(path,path[1:])))
        self.assertEqual(evidence_hash(e),before)

    def test_visibility_cannot_cross_unknown_sheet(self):
        e=make();e.cfg['home_shortcuts']=True
        e.map.free[e.map.world_to_grid([.8,0.,.20])[0],:,:]=0
        before=evidence_hash(e);path,info=plan_return(e,.45)
        self.assertFalse(path);self.assertEqual(info['reverse_prefix_m'],0.)
        self.assertEqual(evidence_hash(e),before)

    def test_camera_direct_then_observed_bypass(self):
        e=make();e.cfg['camera_lookahead']=True
        path,info=plan_return(e,4.)
        self.assertEqual(info['method'],'direct_forward');self.assertAlmostEqual(translation_length(path),1.6)
        e.map.hits[tuple(e.map.world_to_grid([.8,0.,.3]))]=4
        before=evidence_hash(e);path,info=plan_return(e,5.)
        self.assertTrue(path,info);self.assertTrue(is_forward(path))
        self.assertGreater(translation_length(path),1.6)
        self.assertTrue(all(e.valid(a,b) for a,b in zip(path,path[1:])))
        self.assertEqual(before,evidence_hash(e))

    def test_free_map_returns_shortest_direct_translation_without_old_yaw(self):
        e=make();before=evidence_hash(e);path,info=plan_return(e,2.)
        self.assertTrue(path,info);self.assertEqual(info['reason'],'clear')
        self.assertEqual(info['method'],'sensor_guide')
        self.assertAlmostEqual(translation_length(path),1.6,places=8)
        self.assertLess(info['distance_error_m'],1e-8)
        self.assertAlmostEqual(abs(wrap(path[-1][2])),math.pi)
        self.assertIsNone(info['requested_home'][2]);self.assertFalse(info['global_path_optimality_claimed'])
        self.assertEqual(evidence_hash(e),before)
        self.assertTrue(all(e.valid(a,b) for a,b in zip(path,path[1:])))

    def test_full_envelope_routes_around_new_obstacle(self):
        e=make();m=e.map
        lo=m.world_to_grid([.65,-.45,.06]);hi=m.world_to_grid([.85,.45,.80])
        m.hits[lo[0]:hi[0]+1,lo[1]:hi[1]+1,lo[2]:hi[2]+1]=3
        before=evidence_hash(e);path,info=plan_return(e,4.)
        self.assertTrue(path,info);self.assertGreater(translation_length(path),1.6)
        self.assertTrue(is_forward(path));self.assertEqual(evidence_hash(e),before)
        self.assertTrue(all(e.valid(a,b) for a,b in zip(path,path[1:])))

    def test_unknown_home_not_authorized_by_historical_visit(self):
        e=make();e.map.free.fill(0);before=evidence_hash(e)
        path,info=plan_return(e,2.)
        self.assertFalse(path);self.assertEqual(info['reason'],'unsafe_home')
        self.assertEqual(evidence_hash(e),before)

    def test_occupied_home_is_rejected_in_all_headings(self):
        e=make();e.map.hits[tuple(e.map.world_to_grid([0.,0.,.30]))]=4
        path,info=plan_return(e,2.)
        self.assertFalse(path);self.assertEqual(info['reason'],'unsafe_home')

    def test_unsafe_current_never_emits_a_motion_path(self):
        e=make();e.map.hits[tuple(e.map.world_to_grid([1.6,0.,.3]))]=4
        path,info=plan_return(e,2.)
        self.assertFalse(path);self.assertEqual(info['reason'],'unsafe_current')

    def test_forward_only_turns_before_returning_behind(self):
        e=make((1.6,0.,0.));path,info=plan_return(e,2.)
        self.assertTrue(path,info);self.assertTrue(is_forward(path))
        self.assertTrue(any(abs(wrap(b[2]-a[2]))>.1 and math.dist(a[:2],b[:2])<1.e-9 for a,b in zip(path,path[1:])))

    def test_zero_budget_returns_search_budget_not_unreachable(self):
        e=make()
        with patch.object(e,'valid',side_effect=AssertionError('zero budget must not check motion')):
            path,info=plan_return(e,0.)
        self.assertEqual(path,[]);self.assertEqual(info['reason'],'search_budget')
        self.assertIsNone(info['actual_goal']);self.assertIsNone(info['distance_error_m'])

    def test_negative_or_nan_budget_is_invalid(self):
        for budget in (-1.,float('nan'),float('inf')):
            with self.assertRaises(ValueError):plan_return(make(),budget)

    def test_home_can_use_a_safe_heading_instead_of_original_yaw(self):
        e=make();original=e.valid
        # An observed narrow destination only admits the west-facing arrival.
        def valid(a,b):
            for p in (a,b):
                if math.hypot(p[0],p[1])<.05 and abs(wrap(p[2]-math.pi))>.06:return False
            return original(a,b)
        e.valid=valid;path,info=plan_return(e,2.)
        self.assertTrue(path,info);self.assertAlmostEqual(abs(wrap(path[-1][2])),math.pi)
        self.assertFalse(valid(e.start,e.start))

    def test_breadcrumbs_face_travel_direction_and_recheck_new_hits(self):
        e=make();m=e.map
        lo=m.world_to_grid([.65,-.45,.06]);hi=m.world_to_grid([.85,.45,.80])
        m.hits[lo[0]:hi[0]+1,lo[1]:hi[1]+1,lo[2]:hi[2]+1]=3
        e.history=[[0.,0.,0.,0.],[1.,0.,-1.2,0.],[2.,1.6,-1.2,0.],[3.,1.6,0.,0.]]
        before=evidence_hash(e)
        with patch('exploration.return_route.route_with_start_connectors',return_value=([],{'reason':'forced_guide_failure'})):
            path,info=plan_return(e,4.)
        self.assertTrue(path,info);self.assertEqual(info['method'],'breadcrumbs')
        self.assertTrue(is_forward(path));self.assertGreater(translation_length(path),1.6)
        self.assertTrue(all(e.valid(a,b) for a,b in zip(path,path[1:])))
        self.assertEqual(evidence_hash(e),before)

    def test_old_breadcrumbs_cannot_cross_a_new_solid_wall(self):
        e=make();m=e.map;i=m.world_to_grid([.75,0.,.1])[0];m.hits[i,:,:]=3
        before=evidence_hash(e)
        with patch('exploration.return_route.route_with_start_connectors',return_value=([],{'reason':'forced_guide_failure'})):
            path,info=plan_return(e,.5)
        self.assertFalse(path);self.assertIn(info['reason'],('search_budget','no_safe_return_path'))
        self.assertEqual(evidence_hash(e),before)

    def test_bounded_astar_fallback_reports_actual_near_home_goal(self):
        e=make();e.history=[]
        with patch('exploration.return_route.route_with_start_connectors',return_value=([],{'reason':'forced_guide_failure'})):
            path,info=plan_return(e,2.)
        self.assertTrue(path,info);self.assertEqual(info['method'],'bounded_se2')
        self.assertLessEqual(info['distance_error_m'],.12)
        self.assertTrue(is_forward(path));self.assertEqual(info['actual_goal'],list(path[-1]))
        self.assertTrue(all(e.valid(a,b) for a,b in zip(path,path[1:])))

    def test_returned_guide_is_rechecked_against_new_occupancy(self):
        e=make();m=e.map
        def stale_result(*args,**kwargs):
            i=m.world_to_grid([.75,0.,.1])[0];m.hits[i,:,:]=4
            return [tuple(e.pose),(0.,0.,math.pi)],{'reason':'clear'}
        with patch('exploration.return_route.route_with_start_connectors',side_effect=stale_result):
            path,info=plan_return(e,.3)
        self.assertFalse(path);self.assertIn(info['reason'],('search_budget','no_safe_return_path'))

    def test_manual_state_and_active_controller_are_not_changed(self):
        e=make();e.manual=True;e.goal=np.array([1.8,.2,0.]);e.follower.set_path([(1.6,0,0),(1.8,.2,0)])
        old_path=list(e.follower.path);old_goal=e.goal.copy();old_command=e.last_command.copy()
        path,info=plan_return(e,2.)
        self.assertTrue(path,info);self.assertTrue(e.manual)
        self.assertEqual(e.follower.path,old_path);np.testing.assert_array_equal(e.goal,old_goal)
        np.testing.assert_array_equal(e.last_command,old_command)

    def test_already_home_is_a_stationary_valid_candidate(self):
        e=make((.05,0.,.2));path,info=plan_return(e,2.)
        self.assertEqual(path,[tuple(e.pose)]);self.assertEqual(info['method'],'already_home')
        self.assertAlmostEqual(info['distance_error_m'],.05)


def replay_return(folder,wall_s=16.):
    """Replay the actual last estimated pose against its saved ONLINE map."""
    from tests.audit_view_run import restore,plain
    folder=Path(folder);e,run=restore(folder);p=e.pose.copy();before=evidence_hash(e)
    direction=np.r_[math.cos(p[2]),math.sin(p[2]),0.]
    def probe(a,b):
        clear=e.valid(a,b)
        return dict(start=list(a),end=list(b),clear=clear,
                    rejection=None if clear else copy.deepcopy(e.last_rejection))
    diag={'current':probe(p,p),'forward_stop':probe(p,p+.15*1.12*direction),
          'turn_left':probe(p,p+[0.,0.,3.13]),'turn_right':probe(p,p-[0.,0.,3.13])}
    # Use a clean restored map to exclude any benefit from cached probe cells.
    e,_=restore(folder);path,info=plan_return(e,wall_s)
    checks=[probe(a,b) for a,b in zip(path,path[1:])]
    assert evidence_hash(e)==before,'replay mutated occupancy, support or bootstrap'
    assert not path or (is_forward(path) and all(v['clear'] for v in checks))
    commands=[]
    if path:
        f=copy.copy(e.follower);f.set_path(path)
        for pose in path[:-1]:
            command=f.command(pose,e.valid,cruise_ok=e._open_straight)
            commands.append(dict(pose=pose,command=command,reason=f.reason))
    result=dict(run=folder.name,online_original=run['return_home'],bounds=e.inferred_bounds,
                start_pose=p,home=e.start,diagnosis=diag,wall_budget_s=wall_s,
                method_info=info,path=path,length_m=translation_length(path),
                verified_edges=checks,command_probes_at_exact_vertices=commands,
                pure_forward_verified=bool(path) and is_forward(path),evidence_sha256=before,
                evidence_unchanged=True,truth_used=False,physical_execution=False,
                caveat='Frozen final online evidence replay; vertex probes are not continuous execution or a success certificate.',
                sources={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
                         ('exploration/return_route.py','tests/test_return_route.py','tests/audit_view_run.py')},
                inputs={name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in
                        ('exploration.json','view_evidence.npz','exploration_map.npz')})
    out=ROOT/'tests/return_replay_results';out.mkdir(exist_ok=True)
    (out/(folder.name+'.json')).write_text(json.dumps(result,default=plain,allow_nan=False,indent=2)+'\n')
    print(folder.name,info,len(path),result['length_m'],[r['command'] for r in commands])
    return result


if __name__=='__main__':
    if sys.argv[1:2]==['--replay']:
        for name in sys.argv[2:]:replay_return(name)
    else:unittest.main()
