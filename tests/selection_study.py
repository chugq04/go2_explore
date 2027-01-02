"""Summarize selection decisions from verified, rendered camera trials.

Worker wall time and simulator time are different clocks. The latter is
sampled at mission log checkpoints and is not a duration of computation.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from departure_study import read


def group(events):
    durations=[s['worker_wall_s'] for s in events if s.get('worker_wall_s') is not None]
    details=[s['diagnostics'] for s in events if 'diagnostics' in s]
    out=dict(replies=len(events),accepted=sum(s['accepted'] for s in events),
             statuses=dict(Counter(s['status'] for s in events)),
             worker_incomplete=sum(s['worker_status']=='SEARCH_INCOMPLETE' for s in events),
             worker_max_wall_s=max(durations,default=None),diagnosed=len(details))
    if not details:
        return out
    rejected=Counter()
    for d in details:
        rejected.update(d.get('rejections',{}))
    attempts=[a for d in details for a in d.get('attempts',[])]
    out.update(
        fallback_replies=sum('fallback_wall_s' in d for d in details),
        resumed_replies=sum(d.get('queue_resumed',0)>0 for d in details),
        fallback_goals=len(attempts),
        result_before_reserve=dict(Counter(a['reason'] for a in attempts)),
        screening_and_search=dict(rejected),
        max_wall_s={k:max((d[k] for d in details if k in d),default=None)
                    for k in ('primary_wall_s','ranking_wall_s','fallback_wall_s','deep_wall_s','patrol_wall_s')},
        linked_screened=sum(d.get('linked_views',{}).get('screened',0) for d in details),
        linked_checked=sum(d.get('linked_views',{}).get('checked',0) for d in details),
        gap_reordered=sum(d.get('gap_departures',{}).get('reordered',False) for d in details),
        home_observation=dict(Counter(d['home_observation'] for d in details if 'home_observation' in d)))
    return out


def summarize(folder):
    row,verified,report=read(folder)
    end=verified['return_started_s']
    events=[s for s in report['selection_events'] if s['time']<end]
    logs=[json.loads(line) for line in (folder/'mission.jsonl').read_text().splitlines()]
    active=[r for r in logs if r['t']<end]
    holds=[r['t'] for r in active if r['reason']=='candidate_search_budget_pending']
    goals=[g for g in report['goals'] if g['time']<end]
    return dict(run=row['run'],commit=row['commit'],return_trigger_s=end,
                search_hold_checkpoints=len(holds),exploring_checkpoints=len(active),
                modes={mode:group([s for s in events if s['mode']==mode])
                       for mode in sorted({s['mode'] for s in events})},
                home_low_at_last_checkpoint=logs[-1].get('home_obstacles'),
                low_rays=report.get('low_rays'),
                home_inspections=[g['time'] for g in goals if g['search'].get('search_space')=='home_inspection'],
                linked=[g for g in goals if g['search'].get('linked_view')])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',nargs='+',type=Path)
    print(json.dumps([summarize(p) for p in parser.parse_args().folders],indent=2,allow_nan=False))
