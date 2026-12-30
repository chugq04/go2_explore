"""Recheck archived local trials, including the pre-return camera decision."""
import argparse
import json
from pathlib import Path

from adaptive_study import check_evidence
from local_trial import ROOT, digest, summarize


def verify(folder, expected):
    if summarize(folder, expected['commit'], expected['stride']) != expected:
        raise ValueError(f'{folder}: incompatible source, metrics or receipts')
    report = json.loads((folder/'exploration.json').read_text())
    departure = report['camera_at_return']
    coverage = departure['coverage']
    evidence = check_evidence(folder, None, coverage)
    if report['return_home']['truth_used_for_planning']:
        raise ValueError(f'{folder}: ground truth in return plan')
    if report['home_reached'] != report['return_home']['success']:
        raise ValueError(f'{folder}: inconsistent return status')
    if expected['certified'] and (coverage['state'] != 'COVERAGE_COMPLETE'
                                  or not coverage['boundary_trusted']):
        raise ValueError(f'{folder}: inconsistent coverage status')
    # Keep command samples distinct from prediction events and physical rest.
    actor = expected['actor']
    trigger = actor and actor['trigger_s']
    stop = forward = None
    if trigger is not None:
        for t, vx, vy, yaw in report['applied_command_samples']:
            if not trigger <= t < departure['time_s']:
                continue
            if stop is None and vx == vy == yaw == 0.:
                stop = t
            elif stop is not None and vx > 0.:
                forward = t
                break
    return dict(run=folder.name, zero_one_two_frames={
                    k: v['zero_one_two_frames'] for k, v in evidence.items()},
                peak_displacement_m=report['max_displacement_estimated_m'],
                first_zero_sample_after_trigger_s=stop,
                first_forward_sample_after_zero_s=forward,
                return_started_s=departure['time_s'],
                return_attempts=report['return_home']['plan_attempts'],
                evidence_sha256={f: digest((folder/f).read_bytes()) for f in
                                 ('camera_at_return.npz', 'targets_at_return.npz')})


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Camera evidence checks need Python assertions enabled.')
    parser = argparse.ArgumentParser()
    parser.add_argument('roots', type=Path, nargs='+',
                        help='Run directories are resolved unambiguously across these worktrees')
    parser.add_argument('--manifest', type=Path, default=ROOT/'docs/local-trials.json')
    args = parser.parse_args()
    trials = json.loads(args.manifest.read_text())
    if not trials or len({t['run'] for t in trials}) != len(trials):
        raise ValueError('Missing or duplicate trial')
    results = []
    for t in trials:
        matches = [root/t['run'] for root in args.roots if (root/t['run']).is_dir()]
        if len(matches) != 1:
            raise ValueError(f"{t['run']}: expected one run directory, found {len(matches)}")
        results.append(verify(matches[0], t))
    print(json.dumps(results, indent=2, allow_nan=False))
