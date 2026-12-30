"""Capture/replay helpers for the no-safe-viewpoint bug; no scene truth inputs.

Original 21:13 log lacks 3-D evidence and cannot truthfully be replayed as if it
had it. New conflict_NNN snapshots contain raw hits/free and last real scans.
Usage with the MuJoCo Python: python tests/test_current_conflict_replay.py DIR
"""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from exploration.planner import Explorer


def json_value(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return value.tolist()
    raise TypeError(type(value).__name__)


def restore(folder):
    path=Path(folder)
    report=json.loads(path.with_suffix('.json').read_text())
    data=np.load(str(path)+'_map.npz')
    e=Explorer(report['config'],data['start'])
    for name in ('hits','free','raw_hit_history','free_scan_counts','support_hits','height_sum'):
        getattr(e.map,name)[:]=data[name]
    e.map.origin[:]=data['origin'];e.map._support_cache=None
    e.evidence.count[:]=data['evidence_count'];e.evidence.anchor[:]=data['evidence_anchor']
    e.evidence.multiview[:]=data['evidence_multiview'];e.evidence.requires_multiview[:]=data['evidence_requires_multiview']
    e.history=data['history'].tolist();e.pose=np.array(e.history[-1][1:]);e.now=e.history[-1][0]
    e.map.current_pose=(*e.pose,0.)
    e.grid=e.map.query_2d();e.began=e.history[0][0]
    return e,report


if __name__=='__main__':
    e,old=restore(sys.argv[1]);before=e.map.hits.copy();e.tick(e.now)
    print(json.dumps(dict(reason=e.last_reason,navigation_hold=e.navigation_hold,
                          conflict=e.current_conflict,selection=e.selection_stats),indent=2,default=json_value))
    np.testing.assert_array_equal(before,e.map.hits)
