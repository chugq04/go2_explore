"""Run real MuJoCo + CTS + FAST-LIO2, without a GUI or real robot.

A successful test does NOT mean that the office has been fully explored. It
checks honest partial-completion reporting, no physical collision/fall, and
separates strict evidence from explicitly enabled flat-office assumptions.
Usage: python tests/test_exploration_integration.py [--experimental]
"""
import argparse
import json
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def run(experimental=False):
    env=os.environ.copy()
    env['OFFICE_DOMAIN_ID']='103'
    command=['bash',str(ROOT/'start_exploration.sh'),'--headless','--unpaced',
             '--duration','16' if experimental else '12']
    if experimental:command+=['--exploration-config',str(ROOT/'exploration/office_assumptions.json')]
    result=subprocess.run(command,cwd=str(ROOT),env=env,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,text=True,timeout=240)
    print(result.stdout)
    if result.returncode:raise AssertionError('Exploration process failed: %d'%result.returncode)
    log=next(line.split('logs: ',1)[1] for line in result.stdout.splitlines() if 'logs: ' in line)
    report=json.loads((Path(log)/'exploration.json').read_text())
    assert report['truth_used_for_planning'] is False
    assert report['coverage']['state']=='PARTIAL_UNRESOLVED',report
    assert 'boundary_untrusted' in report['coverage']['reasons'],report
    physics=report['physics_evaluation']
    assert physics and not physics['fell'] and not physics['contacts'],physics
    assert physics['steps']>5000
    if experimental:
        assert report['max_displacement_estimated_m']>.20,report['max_displacement_estimated_m']
        assert any(abs(sample[1])>.01 for sample in report['applied_command_samples'])
        assert report['assumptions']['free_interpolation_m']>0
    else:
        # Integrating SLAM jitter can accumulate nonzero path length while standing.
        # Test maximum displacement AND the actually applied command samples instead.
        assert report['max_displacement_estimated_m']<.03
        assert all(max(abs(x) for x in sample[1:])==0 for sample in report['applied_command_samples'])
        assert report['assumptions']['free_interpolation_m']==0
    print('Integration checks PASS:',log)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experimental',action='store_true')
    run(parser.parse_args().experimental)
