"""Build a portable source-and-assets zip without stale build paths or extracted old projects."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

ROOT=Path(__file__).resolve().parent
TARGET=ROOT/'go2_office_exploration.zip'
SINGLE=['README.md','requirements.txt','start_mapping.sh','start_exploration.sh','start_view_coverage.sh','start_camera_coverage.sh','start_underdesk_demo.sh','tests/narrow_visual_servo.py','tests/narrow_map_check.py',
        'build_office.py','check_office.py','import_sensors.py','run_office.py',
        'locomotion.py','scene.xml','office.xml','package_project.py','tests/nearfield_diagnostics.py',
        'tests/candidate_diagnostics.py','tests/inspect_autonomy_desktop.py',
        'tests/profile_exploration.py','tests/profile_queries.py',
        'tests/coverage_feasibility.py','tests/evaluate_view_run.py','tests/verify_view_coverage.py','tests/underdesk_online_diagnostic.py',
        'tests/render_view_evaluation.py','tests/audit_view_run.py','tests/route_metrics.py',
        'tests/inspect_view_coverage_desktop.py','tests/smooth_control_results/report.json',
        'tests/start_connector_diagnostics.py','tests/profile_cruise.py','tests/profile_fast.py','tests/compare_camera_routes.py','tests/profile_narrow.py','tests/narrow_entry_feasibility.py',
        'tests/camera_reference.py','tests/camera_study.py','tests/replay_camera_gaps.py','tests/run_camera_regressions.sh',
        'tests/summarize_motion.py','tests/envelope_interval_diagnostics.py','tests/test_narrow_passage.py']
TREES=['mapping','exploration','locomotion_assets','robot','textures','navigation',
       'tests/camera_audit_results','tests/underdesk_results','tests/underdesk_online_results','tests/underdesk_profiled_results',
       'tests/underdesk_start_prior_results','tests/body_envelope_results',
       'tests/nearfield_results','tests/start_prior_results',
       'tests/candidate_diagnostics_results','tests/finish_hold_results','tests/planner_visual_results',
       'tests/performance_queries','tests/performance_voxel','tests/performance_results',
       'tests/coverage_feasibility_results','tests/view_coverage_results','tests/start_connector_results',
       'tests/view_coverage_desktop_results','tests/profile_switch_results',
       'tests/cruise_results','tests/fast_results','tests/narrow_servo_results','tests/narrow_map_results','tests/return_replay_results','tests/cruise_motion_results','tests/portal_results',
       'tests/narrow_results','tests/narrow_entry_results','tests/narrow_passage_results',
       'tests/envelope_interval_results']
LIO=['lio_ws/src','lio_ws/README.md','lio_ws/build.sh','lio_ws/verify.sh','lio_ws/.gitignore']
PREVIEWS=['previews/overview.jpg','previews/navigation.png','previews/overhead.jpg',
          'previews/desks.jpg','previews/exploration_rviz.png']


def build():
    files=set()
    for name in SINGLE+TREES+LIO+PREVIEWS:
        p=ROOT/name
        if p.is_file():files.add(p)
        elif p.is_dir():files.update(x for x in p.rglob('*') if x.is_file())
    files.update((ROOT/'tests').glob('test_*.py'))
    files.update((ROOT/'tests').glob('*.md'))
    files={p for p in files if '__pycache__' not in p.parts and p.suffix!='.pyc'
           and p.name not in ('profile_data.npz','COVERAGE_PRIORITY_NOTES.md','PLANNER_FIX_NOTES.md')
           and p.suffix!='.prof'}  # large regenerable offline fit traces, not runtime assets
    if TARGET.exists():
        with ZipFile(TARGET) as previous:
            print('Replacing prior generated bundle:',TARGET.name,len(previous.namelist()),'entries')
    prefix=TARGET.stem+'/'
    with ZipFile(TARGET,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(files):z.write(p,prefix+p.relative_to(ROOT).as_posix())
    with ZipFile(TARGET) as z:
        assert z.testzip() is None
        names=z.namelist()
        for key in ['locomotion_assets/go2_cts_150k.npz','robot/mid360.npz',
                    'exploration/planner.py','lio_ws/src/fast_lio/src/laserMapping.cpp',
                    'tests/test_exploration_ros.py']:
            assert prefix+key in names,key
        assert not any('/build/' in s or '/install/' in s or '__pycache__' in s for s in names)
    print(TARGET.name,len(files),'files',round(TARGET.stat().st_size/1024**2,2),'MiB')


if __name__=='__main__':build()
