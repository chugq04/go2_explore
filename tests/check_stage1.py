"""Offline regression subset of stage 1. Does not grant stage or coverage approval."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shlex

import numpy as np


# (layout, traffic, lidar stride, exploration budget in seconds)
CASES = [('office', None, 3, 240), ('islands', None, 3, 240),
         ('oblique', None, 3, 240), ('office', 'cross', 1, 45), ('office', 'block', 1, 45)]
REPEATS = 3


def home_ok(row, home):
    return (row['home'] and home['success'] and home['done'] and home['phase'] == 'succeeded'
            and home['acceptance_radius_m'] <= .15 and row['home_error_m'] <= .15
            and home['required_stopped_s'] >= .6 and bool(home['events'])
            and home['events'][-1].get('reason') == 'home_reached_and_stopped')


def recovery_motion(evidence, track):
    """Positive projection before return, using the original 6 s window."""
    stop = evidence['first_zero_sample_after_trigger_s']
    resume = evidence['first_forward_sample_after_zero_s']
    if stop is None or resume is None:
        return None, None
    end = min(evidence['return_started_s'], resume+6.)
    segment = track[(track[:, 0] >= resume) & (track[:, 0] < end)]
    if len(segment) < 2:
        return resume-stop, None
    yaw = segment[0, 3]
    progress = (segment[:, 1:3]-segment[0, 1:3]) @ [np.cos(yaw), np.sin(yaw)]
    return resume-stop, float(np.max(progress)) if np.isfinite(progress).all() else None


def encounter(row, evidence, track):
    trigger = (row['actor'] or {}).get('trigger_s')
    if trigger is None:
        return ['未触发相遇']
    stop = evidence['first_zero_sample_after_trigger_s']
    if stop is None or not any(trigger <= t <= stop for t in row['yield_s']):
        return ['缺少让行和零速回执']
    if row['traffic'] == 'block':
        return []
    delay, progress = recovery_motion(evidence, track)
    if delay is None or not 0 < delay <= 5.:
        return ['停车后 5 s 内未恢复前进指令']
    if progress is None:
        return ['缺少恢复行走的位姿']
    if progress < .5:
        return ['恢复后 6 s 内有效前进不足 0.50 m']
    return []


def inspect(folder, row):
    from verify_local_trials import verify
    evidence = verify(folder, row)
    report = json.loads((folder/'exploration.json').read_text())
    cfg = report['config']
    cmd = shlex.split((folder/'command.txt').read_text())
    case = (row['layout'], row['traffic'], row['stride'], row['budget_s'])
    if (case not in CASES or not row['local_navigation'] or cfg['camera_route'] != 'adaptive'
            or not {'--headless', '--unpaced', '--local-navigation', '--fast'} <= set(cmd)
            or int(cmd[cmd.index('--stride')+1]) != row['stride']):
        raise ValueError(f'{folder}: not a stage 1 regression configuration')
    issues = []
    camera = report['camera_coverage']
    if (cfg['stable_seconds'] < 5 or cfg['resolution'] != .05 or cfg['task_bounds'] is not None
            or cfg['boundary_trusted'] or cfg['view_height_band_m'] != [0., 2.5]
            or cfg['known_start_region'] != dict(radius_m=.8, height_m=.7)
            or camera['lidar_counts_as_camera'] or camera['min_range_m'] != .2
            or camera['max_range_m'] != 5 or not camera['frames']):
        issues.append('感知或任务配置异常')
    if (row['contacts'] or row['fell'] or row['reverse'] or row['worker_error']
            or report['mode_events'] or row['state'] not in ('PARTIAL_UNRESOLVED', 'MISSION_COMPLETE')):
        issues.append('接触、跌倒、倒车、接管或运行异常')
    if not home_ok(row, report['return_home']):
        issues.append('未通过返航停稳检查')
    if row['state'] == 'MISSION_COMPLETE' and not row['certified']:
        issues.append('任务成功缺少覆盖认证')
    home = report['return_home']
    details = [f"返航规划 {home['plan_attempts']} 次", f"误差 {row['home_error_m']:.3f} m"]
    if home['finished'] is not None:
        details.append(f"返航用时 {home['finished']-home['started']:.1f} s")
    if row['traffic']:
        with np.load(folder/'exploration_map.npz') as archive:
            track = archive['trajectory']
            issues.extend(encounter(row, evidence, track))
            delay, progress = recovery_motion(evidence, track)
        if (row['actor'] or {}).get('trigger_s') is not None:
            details.append(f"最小间距 {row['actor']['clearance_m']:.3f} m")
        if delay is not None:
            details.append(f"恢复 {delay:.1f} s")
        if progress is not None:
            details.append(f"前进 {progress:.3f} m")
    else:
        details.append(f"最大位移 {evidence['peak_displacement_m']:.2f} m")
        details.append(f"误让行 {len(row['yield_s'])} 次")
        if not np.isfinite(evidence['peak_displacement_m']) or evidence['peak_displacement_m'] < 2.:
            issues.append('最大位移不足 2 m')
        if row['yield_s']:
            issues.append('静态场景误让行')
    return case, issues, details


def revision_folders(roots, revision):
    """Select all matching receipts, including failed and untriggered runs."""
    matches = []
    for root in roots:
        if not root.is_dir():
            raise ValueError(f'Missing trial root {root}')
        for path in root.glob('*/local_trial.json'):
            if json.loads(path.read_text())['commit'] == revision:
                matches.append(path.parent)
    if not matches:
        raise ValueError(f'No trials for {revision}')
    return sorted(matches, key=lambda p: p.name)


def incomplete_runs(roots, folders):
    """Never silently drop a launch with matching sources and no receipt.

    launch.json predates the trial summary and lacks stride and Git revision.
    Matching launches veto approval, but cannot supply a completed sample.
    """
    sources = [json.loads((folder/'launch.json').read_text())['source_hashes']
               for folder in folders]
    missing = []
    for root in roots:
        for path in root.glob('*/launch.json'):
            if (path.parent/'local_trial.json').exists():
                continue
            launch = json.loads(path.read_text())
            if launch['source_hashes'] in sources:
                missing.append(path.parent)
    return sorted(missing, key=lambda p: p.name)


def complete(passed, total):
    return all(total[c] >= REPEATS and total[c] == passed[c] for c in CASES)


def review(folders):
    from local_trial import ROOT
    envelope = json.loads((ROOT/'exploration/fast_tiles.json').read_text())['expanded_sha256']
    rows = [json.loads((folder/'local_trial.json').read_text()) for folder in folders]
    if not rows or len({(r['commit'], r['mujoco']) for r in rows}) != 1:
        raise ValueError('Provide trials from one revision and MuJoCo version')
    if len({r['run'] for r in rows}) != len(rows):
        raise ValueError('Duplicate trial')
    passed, total, settings = Counter(), Counter(), {}
    print(f"控制提交 {rows[0]['commit']}。仅检查第一阶段的固定回归子集。")
    for folder, row in zip(folders, rows):
        case, issues, details = inspect(folder, row)
        settings_key = row['config_sha256'], row['scene_sha256']
        if row['body_sha256'] != envelope or settings.setdefault(case, settings_key) != settings_key:
            raise ValueError(f'{folder}: different envelope, configuration or scene')
        total[case] += 1
        passed[case] += int(not issues)
        print(row['run'], row['traffic'] or row['layout'], row['state'],
              '，'.join(issues) if issues else '子项通过', '，'.join(details))
    for case in CASES:
        result = f'通过 {passed[case]}/{total[case]}' if total[case] else '缺测'
        print(case[0], case[1] or 'static', f'{result}，要求至少 {REPEATS} 次且全部通过')
    return complete(passed, total)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O to enable camera evidence checks.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+')
    parser.add_argument('--revision', help='Inspect all receipts for this commit under the given output roots')
    args = parser.parse_args()
    missing = []
    if args.revision:
        from local_trial import git
        revision = git('rev-parse', '--verify', args.revision+'^{commit}').decode().strip()
        roots = args.folders
        args.folders = revision_folders(roots, revision)
        missing = incomplete_runs(roots, args.folders)
    passed = review(args.folders)
    for folder in missing:
        print(folder.name, '同源码启动缺少完整回执，单列失败，不能放行。')
    if missing or not passed:
        raise SystemExit('固定回归有失败或样本不足，不能放行。')
    print('固定回归通过。仍须独立验收局部规划接口、确有绕路和无路拒行试验。')
