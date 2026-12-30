"""OFFLINE simulation view acceptance; never used for navigation or live stopping.

This judges a finite sensor-reference/observation-scale contract, not absolute
continuous 100%, cabinet interiors, ceiling inspection or online convergence.
A simulator run may correctly remain PARTIAL in its literal volume ledger while
its external observable surface/free/floor acceptance passes. Both states remain
separate and are always printed; this tool never edits the planner's run_state.
"""
from pathlib import Path
import argparse,hashlib,json,math,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tests.evaluate_view_run import evaluate


SCENE_FILES=('run_office.py','scene.xml','office.xml','robot/go2.xml','robot/sensors.xml','locomotion.py')


def judge(evaluation,run,minimum=.97,max_blind_diameter=.30,max_blind_component=.03):
    checks={}
    def above(name,value):checks[name]=isinstance(value,(int,float)) and math.isfinite(value) and value>=minimum
    above('external_reference_surface',evaluation.get('surface',{}).get('matched_fraction'))
    above('true_free_reference_volume',evaluation.get('actual_free',{}).get('matched_fraction'))
    above('repeat_ground_fine',evaluation.get('actual_ground',{}).get('matched_fraction'))
    above('repeat_ground_declared_view_bins',evaluation.get('actual_ground',{}).get('declared_view_matched_fraction'))
    blind=evaluation.get('actual_free',{}).get('missed',{})
    d=blind.get('ball_upper_diameter_m');v=blind.get('volume_m3')
    checks['no_30cm_free_blind_ball']=isinstance(d,(int,float)) and math.isfinite(d) and 0<=d<max_blind_diameter
    checks['no_large_free_blind_component']=isinstance(v,(int,float)) and math.isfinite(v) and 0<=v<=max_blind_component
    physics=run.get('physics_evaluation') or {}
    checks['physics_audit_present']=physics.get('steps',0)>0
    checks['no_abnormal_contact']=physics.get('contacts')==[]
    checks['no_fall']=physics.get('fell') is False
    checks['no_truth_planning']=run.get('truth_used_for_planning') is False
    checks['no_manual_takeover']=not any(e.get('mode')=='manual' for e in run.get('mode_events',[]))
    checks['sensor_view_objective_declared']=run.get('coverage_objective')=='view_3d'
    checks={key:bool(value) for key,value in checks.items()}
    accepted=all(checks.values())
    return dict(state='OFFLINE_SIMULATION_VIEW_COVERAGE_VALIDATED' if accepted else 'NOT_VALIDATED',
        checks=checks,thresholds=dict(minimum_each_fraction=minimum,max_blind_diameter_m=max_blind_diameter,
                                    max_blind_component_m3=max_blind_component),
        online_run_state_unchanged=run.get('run_state'),online_stop_reason=run.get('reason'),
        online_navigation_hold=run.get('navigation_hold'),
        literal_volume_unknown_m3=(run.get('view_coverage') or {}).get('unknown_volume_m3'),
        whole_volume_complete_claimed=False,continuous_absolute_100_percent_claimed=False,
        ceiling_coverage_claimed=False,global_path_optimality_claimed=False,
        online_completion_certified=False,
        scope='current scene, ground-based Go2+MID-360, declared 10cm view bins and 0..2.5m band, finite independent reference',
        reference_surface_tolerance_m=evaluation.get('surface',{}).get('distance_tolerance_m'),
        free_ground_alignment_tolerance_m=evaluation.get('actual_free',{}).get('one_voxel_alignment_tolerance_m'))


def verify(folder):
    folder=Path(folder)
    reference=json.loads((ROOT/'tests/coverage_feasibility_results/report.json').read_text())
    mismatches=[name for name in SCENE_FILES if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=reference['source_hashes'].get(name)]
    if mismatches:raise ValueError('Reference scene/robot changed; regenerate independent reference first: '+', '.join(mismatches))
    ev=evaluate(folder);run=json.loads((folder/'exploration.json').read_text())
    result=judge(ev,run);result['scene_reference_hashes_match']=True
    result['evaluation_file']='view_evaluation.json'
    (folder/'view_acceptance.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run');a=p.parse_args()
    sys.exit(0 if verify(a.run)['state']=='OFFLINE_SIMULATION_VIEW_COVERAGE_VALIDATED' else 1)
