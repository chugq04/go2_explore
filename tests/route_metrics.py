"""Read-only route/continuity metrics from completed go2_exp run artifacts.

No MuJoCo, ROS or scene truth is read. Times are SIMULATION seconds except fields
explicitly ending in wall_s. Command intervals are representative 0.1s samples,
not exact actuator histories; zero commands are NOT mechanical immobility.

CLI:
  python tests/route_metrics.py mapping_output/RUN [RUN ...] \
      --output tests/route_metrics_results
Each run emits metrics.json and trajectory.png, plus a multi-run summary.json.
Denoising defaults: 0.5s median smoothing and 0.02m positional anchor deadband;
return/retrace counts use a fixed metric grid with a 1s minimum revisit gap.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = ('20261225_220008_442072', '20261225_223936_585487',
                '20261225_224833_165601')


def clean_samples(value, columns):
    a = np.asarray(value, dtype=float)
    if not a.size:
        return np.empty((0, columns), float)
    if a.ndim != 2 or a.shape[1] < columns:
        raise ValueError('Expected timestamped Nx%d samples' % columns)
    a = a[:, :columns]
    a = a[np.isfinite(a).all(axis=1)]
    a = a[np.argsort(a[:, 0], kind='stable')]
    # Last sample wins when a log contains repeated timestamps.
    return a[np.r_[np.diff(a[:, 0]) > 1e-10, True]] if len(a) else a


def median_smooth(values, timestamps, seconds):
    a = np.asarray(values, float)
    if len(a) < 3 or seconds <= 0:
        return a.copy()
    out = np.empty_like(a)
    for i, t in enumerate(timestamps):
        lo = np.searchsorted(timestamps, t-seconds/2, side='left')
        hi = np.searchsorted(timestamps, t+seconds/2, side='right')
        out[i] = np.median(a[lo:hi], axis=0)
    return out


def anchored_path(trajectory, smoothing=.5, deadband=.02):
    if not len(trajectory):
        return trajectory.copy()
    result = trajectory.copy()
    result[:, 1:3] = median_smooth(result[:, 1:3], result[:, 0], smoothing)
    result[:, 3] = median_smooth(np.unwrap(result[:, 3]), result[:, 0], smoothing)
    keep = [0]
    for i in range(1, len(result)):
        if np.linalg.norm(result[i, 1:3]-result[keep[-1], 1:3]) >= deadband:
            keep.append(i)
    # Do not add the final sub-deadband jitter merely because logging ended.
    return result[keep]


def distribution(a):
    v = np.asarray(a, float)
    if not len(v):
        return dict(count=0, median=None, p95=None, maximum=None, total=0.)
    return dict(count=len(v), median=float(np.median(v)), p95=float(np.percentile(v, 95)),
                maximum=float(v.max()), total=float(v.sum()))


def wrap(a):
    return (a+np.pi) % (2*np.pi)-np.pi


def pose_at(trajectory, timestamp):
    if not len(trajectory):
        return None
    yaw = np.unwrap(trajectory[:, 3])
    return np.array([np.interp(timestamp, trajectory[:, 0], trajectory[:, 1]),
                     np.interp(timestamp, trajectory[:, 0], trajectory[:, 2]),
                     np.interp(timestamp, trajectory[:, 0], yaw)])


def command_intervals(commands, start, end, v_epsilon=.01, w_epsilon=.03):
    if not len(commands) or end <= start:
        return []
    periods = np.diff(commands[:, 0])
    nominal = float(np.median(periods[periods > 0])) if len(periods) else .1
    intervals = []
    for i, row in enumerate(commands):
        left = max(start, commands[i-1, 0] if i else row[0]-nominal)
        right = min(end, row[0])
        if right <= left:
            continue
        x, y, w = row[1:4]
        translation = math.hypot(x, y) > v_epsilon
        turning = abs(w) > w_epsilon
        kind = ('mixed' if turning and translation else 'translation' if translation
                else 'turn_only' if turning else 'zero_or_subthreshold')
        intervals.append(dict(start=float(left), end=float(right), duration=float(right-left),
                              kind=kind, raw_nonzero=bool(max(abs(x), abs(y), abs(w)) > 1e-6),
                              forward=bool(x > v_epsilon), reverse=bool(x < -v_epsilon),
                              velocity=[float(x), float(y), float(w)]))
    return intervals


def bouts(intervals):
    out = []
    for v in intervals:
        if out and out[-1]['kind'] == v['kind'] and abs(out[-1]['end']-v['start']) < 1e-7:
            out[-1]['end'] = v['end']
            out[-1]['duration'] += v['duration']
        else:
            out.append({k: v[k] for k in ('start', 'end', 'duration', 'kind')})
    return out


def grid_route(path, resolution=.1, gap=1.):
    """Path-cell reentry, not sensor coverage, with interpolated crossings.

    A reentry counts only after leaving and returning >=gap simulated seconds
    later. Opposite-direction reentry is a retrace indicator, not exact overlap
    area. Neighbouring cells / localization uncertainty are not swept footprints.
    """
    visits = []
    for a, b in zip(path[:-1], path[1:]):
        distance = np.linalg.norm(b[1:3]-a[1:3])
        count = max(1, int(math.ceil(distance/(resolution*.25))))
        direction = math.atan2(b[2]-a[2], b[1]-a[1])
        for f in np.linspace(0., 1., count+1):
            xy = a[1:3]+f*(b[1:3]-a[1:3])
            cell = tuple(np.floor(xy/resolution).astype(int))
            t = float(a[0]+f*(b[0]-a[0]))
            if not visits or visits[-1][0] != cell:
                visits.append((cell, t, direction))
    seen = {}; repeat = opposite = 0; unique = set(); transitions = []
    for cell, t, direction in visits:
        unique.add(cell)
        if cell in seen and t-seen[cell][0] >= gap:
            repeat += 1
            if abs(float(wrap(direction-seen[cell][1]))) > math.pi*2/3:
                opposite += 1
        seen[cell] = (t, direction)
        transitions.append([cell[0], cell[1], t, direction])
    bearings = []
    if len(path) > 1:
        delta = np.diff(path[:, 1:3], axis=0)
        bearings = np.arctan2(delta[:, 1], delta[:, 0])
    backtracks = int((abs(wrap(np.diff(bearings))) > math.pi*2/3).sum()) if len(bearings) > 1 else 0
    return dict(grid_resolution_m=resolution, revisit_min_gap_sim_s=gap,
                unique_path_cells=len(unique), path_cell_area_m2=len(unique)*resolution**2,
                cell_entries=len(visits), repeated_cell_entries=repeat,
                opposite_direction_reentries=opposite,
                repeat_entry_fraction=float(repeat/max(1, len(visits))),
                anchor_heading_reversals_over_120deg=backtracks,
                area_definition='trajectory centreline cells, NOT sensor coverage or swept robot area')


def load_run(run):
    path = Path(run)
    if not path.exists():
        path = ROOT/'mapping_output'/str(run)
    if path.is_file():
        path = path.parent
    report = path/'exploration.json'
    points = path/'exploration_map.npz'
    a = json.loads(report.read_text())
    if not points.is_file():
        raise ValueError('Missing exploration_map.npz trajectory; will not invent pose samples')
    with np.load(points, allow_pickle=False) as z:
        traj = clean_samples(z['trajectory'], 4)
        masks = {k: np.asarray(z[k]).copy() for k in ('task', 'confirmed', 'occupied') if k in z}
    commands = clean_samples(a.get('applied_command_samples', []), 4)
    return path.resolve(), a, traj, commands, masks


def analyze_run(run, smoothing=.5, deadband=.02, grid=.1, startup_cut=4.,
                v_threshold=.025, w_threshold=.05):
    folder, report, trajectory, commands, masks = load_run(run)
    if len(trajectory) < 2:
        raise ValueError('Need >=2 recorded estimated poses')
    start = max(float(trajectory[0, 0]), startup_cut)
    end = float(trajectory[-1, 0])
    traj = trajectory[(trajectory[:, 0] >= start) & (trajectory[:, 0] <= end)]
    route = anchored_path(traj, smoothing, deadband)
    smooth = traj.copy()
    smooth[:, 1:3] = median_smooth(traj[:, 1:3], traj[:, 0], smoothing)
    smooth[:, 3] = median_smooth(np.unwrap(traj[:, 3]), traj[:, 0], smoothing)
    dt = np.diff(smooth[:, 0])
    velocities = np.linalg.norm(np.diff(smooth[:, 1:3], axis=0), axis=1)/dt
    yaw_rate = abs(np.diff(smooth[:, 3]))/dt
    estimated_motion = (velocities > v_threshold) | (yaw_rate > w_threshold)
    interval = command_intervals(commands, start, end)
    command_bouts = bouts(interval)
    durations = {k: float(sum(p['duration'] for p in interval if p['kind'] == k))
                 for k in ('translation', 'turn_only', 'mixed', 'zero_or_subthreshold')}
    observed = float(sum(p['duration'] for p in interval))
    durations['raw_nonzero'] = float(sum(p['duration'] for p in interval if p['raw_nonzero']))
    durations['reverse_translation'] = float(sum(p['duration'] for p in interval if p['reverse']))
    zeros = [p for p in command_bouts if p['kind'] == 'zero_or_subthreshold']
    goal_events = sorted([g for g in report.get('goals', []) if 'time' in g and 'goal' in g], key=lambda p: p['time'])
    arrival_wait = []
    for i, g in enumerate(goal_events):
        until = min(end, goal_events[i+1]['time'] if i+1 < len(goal_events) else end)
        points = smooth[(smooth[:, 0] >= g['time']) & (smooth[:, 0] <= until)]
        target = np.asarray(g['goal'], float)
        if not len(points):
            continue
        reached = (np.linalg.norm(points[:, 1:3]-target[:2], axis=1) <= .10) & (abs(wrap(points[:, 3]-target[2])) <= .20)
        if reached.any():
            t = float(points[np.flatnonzero(reached)[0], 0])
            wait = sum(max(0., min(p['end'], until)-max(p['start'], t)) for p in zeros)
            arrival_wait.append(dict(goal_index=i, inferred_arrival_sim_s=t,
                                     next_selection_sim_s=None if i+1 == len(goal_events) else float(until),
                                     zero_command_until_next_selection_sim_s=float(wait),
                                     time_to_next_selection_sim_s=float(until-t),
                                     final_goal_right_censored=bool(i+1 == len(goal_events))))
    near_goal_zeros = []
    for p in zeros:
        active = [g for g in goal_events if g['time'] <= p['start']]
        q = pose_at(smooth, p['start'])
        near = bool(active and q is not None and np.linalg.norm(q[:2]-np.asarray(active[-1]['goal'])[:2]) < .15)
        # A synchronous producer can select the NEXT goal before the following
        # zero-command sample is emitted. Preserve that pause as near a PREVIOUS
        # reached target rather than falsely calling it unrelated to handoff.
        historical_near = bool(q is not None and any(np.linalg.norm(q[:2]-np.asarray(g['goal'])[:2]) < .15 for g in active))
        recent_selection = any(p['start']-1. <= g['time'] <= p['end']+1. for g in goal_events)
        near_goal_zeros.append(dict(p, near_active_goal=near, near_any_previously_selected_goal=historical_near,
                                   possible_handoff_pause=historical_near and recent_selection))
    selected_wall = [g['worker_wall_s'] for g in goal_events if 'worker_wall_s' in g]
    final_selection = report.get('selection', {})
    first_goal = goal_events[0]['time'] if goal_events else end
    initial_wait = sum(max(0., min(p['end'], first_goal)-max(p['start'], start)) for p in zeros)
    # Newer producers may write richer events. Existing logs only preserve final
    # selection status and accepted-goal wall time, so do not infer lost stale events.
    history = report.get('selection_events')
    stale = None if history is None else sum(e.get('status') == 'STALE_START_REPLAN' for e in history)
    performance = report.get('physics_evaluation') or {}
    coverage = report.get('coverage') or {}
    goals = []
    for g in goal_events:
        p = pose_at(smooth, g['time'])
        goal = np.asarray(g['goal'], float)
        goals.append(dict(time_sim_s=float(g['time']), goal=goal.tolist(),
                          start_to_goal_distance_m=None if p is None else float(np.linalg.norm(goal[:2]-p[:2])),
                          start_to_goal_yaw_rad=None if p is None else abs(float(wrap(goal[2]-p[2]))),
                          fallback=g.get('fallback'), worker_wall_s=g.get('worker_wall_s'),
                          predicted_gain_m2=g.get('predicted_gain')))
    raw_length = float(np.linalg.norm(np.diff(traj[:, 1:3], axis=0), axis=1).sum())
    denoised_length = float(np.linalg.norm(np.diff(route[:, 1:3], axis=0), axis=1).sum())
    goal_distance = [g['start_to_goal_distance_m'] for g in goals if g['start_to_goal_distance_m'] is not None]
    out = dict(schema_version=1, run=folder.name, source_run=str(folder),
        source_truth_used=False,
        time=dict(unit='simulation seconds unless *_wall_s', analysis_start_sim_s=start,
                  analysis_end_sim_s=end, analysis_duration_sim_s=end-start,
                  trajectory_samples=len(traj), command_observed_duration_sim_s=observed),
        command=dict(duration_sim_s=durations,
                     fractions={k: float(v/max(observed, 1e-9)) for k, v in durations.items()},
                     zero_bouts=distribution([p['duration'] for p in zeros]),
                     zero_bout_details=near_goal_zeros,
                     possible_handoff_zero_sim_s=distribution([p['duration'] for p in near_goal_zeros if p['possible_handoff_pause']]),
                     initial_wait_before_first_goal_sim_s=float(initial_wait),
                     translation_bouts=distribution([p['duration'] for p in command_bouts if p['kind'] == 'translation']),
                     turn_bouts=distribution([p['duration'] for p in command_bouts if p['kind'] == 'turn_only']),
                     definition='commands are representative preceding intervals; effective zero uses |v|<=.01m/s and |w|<=.03rad/s'),
        estimated_motion=dict(duration_above_threshold_sim_s=float(dt[estimated_motion].sum()),
                     stationary_duration_sim_s=float(dt[~estimated_motion].sum()),
                     fraction_above_threshold=float(dt[estimated_motion].sum()/max(dt.sum(), 1e-9)),
                     translation_threshold_mps=v_threshold, yaw_threshold_rps=w_threshold,
                     total_abs_yaw_rad=float(abs(np.diff(smooth[:, 3])).sum()),
                     net_yaw_rad=float(smooth[-1, 3]-smooth[0, 3]),
                     warning='smoothed estimated pose rates, NOT true joint/contact motion; command zero is not a stop measurement'),
        route=dict(raw_estimated_length_m=raw_length, denoised_length_m=denoised_length,
                   smoothing_window_sim_s=smoothing, anchor_deadband_m=deadband,
                   removed_jitter_length_m=max(0., raw_length-denoised_length),
                   start_end_distance_m=float(np.linalg.norm(smooth[-1, 1:3]-smooth[0, 1:3])),
                   efficiency_anchor_displacement_over_length=float(np.linalg.norm(route[-1, 1:3]-route[0, 1:3])/max(denoised_length, 1e-9)),
                   uncounted_final_sub_deadband_m=float(np.linalg.norm(smooth[-1, 1:3]-route[-1, 1:3])),
                   grid_revisit=grid_route(route, grid),
                   reverse_distance_while_commanded_m=float(sum(np.linalg.norm(b[1:3]-a[1:3]) for a, b in zip(smooth[:-1], smooth[1:])
                       if any(v['reverse'] and v['start'] <= (a[0]+b[0])/2 <= v['end'] for v in interval)))),
        goals=dict(count=len(goals), start_distance_m=distribution(goal_distance),
                   short_targets_under_035m=sum(d < .35 for d in goal_distance),
                   fallback_counts={str(k): sum(g['fallback'] == k for g in goals) for k in sorted(set(g['fallback'] for g in goals), key=str)},
                   inferred_arrivals=arrival_wait,
                   arrival_zero_pause_sim_s=distribution([g['zero_command_until_next_selection_sim_s'] for g in arrival_wait if not g['final_goal_right_censored']]),
                   events=goals),
        selection=dict(final_status=final_selection.get('status'), final_stats=final_selection,
                       accepted_goal_worker_wall_s=distribution(selected_wall),
                       worker_wait_sim_s=None, stale_result_count=stale,
                       stale_results_observed_lower_bound=int(final_selection.get('status') == 'STALE_START_REPLAN'),
                       final_worker=report.get('candidate_worker'),
                       limitation='Existing reports have no submit/result/status timeline; exact worker-wait and historical STALE counts unavailable. Arrival pauses are a proxy, not worker time.'),
        coverage=dict(state=coverage.get('state'), fraction=coverage.get('fraction'),
                      scope=report.get('coverage_scope'), observed_cells=coverage.get('covered_cells'),
                      denoised_path_m_per_confirmed_m2=None),
        physics=performance,
        limitations=['No scene geometry or truth map used',
                     'A/B runs with different duration, task scope or coverage cannot establish globally shortest route',
                     'Repeated trajectory cells are not repeated sensor-covered area',
                     'No historical selection/status stream in the preferred legacy runs'])
    if coverage.get('covered_cells') and (folder/'exploration_map.npz').is_file():
        with np.load(folder/'exploration_map.npz') as z:
            r = float(z['resolution'])
        out['coverage']['denoised_path_m_per_confirmed_m2'] = denoised_length/(coverage['covered_cells']*r*r)
    return out, dict(raw=traj, smooth=smooth, anchors=route, commands=interval, goals=goals)


def font(size):
    choices = ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
               '/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf')
    for p in choices:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def draw_plot(metrics, data, target):
    page = Image.new('RGB', (1500, 1080), '#f4f6f3'); d = ImageDraw.Draw(page)
    ink, grey = '#19373b', '#607377'
    def text(x, y, msg, size=20, fill=ink): d.text((x, y), msg, fill=fill, font=font(size))
    text(35, 22, metrics['run']+'  |  estimated route and continuity', 30)
    raw, anchors = data['raw'], data['anchors']
    lower = raw[:, 1:3].min(0)-.3; upper = raw[:, 1:3].max(0)+.3
    for g in data['goals']:
        lower = np.minimum(lower, np.asarray(g['goal'])[:2]-.2)
        upper = np.maximum(upper, np.asarray(g['goal'])[:2]+.2)
    lo, hi = np.array([55., 100.]), np.array([1040., 720.])
    scale = min(*(hi-lo)/np.maximum(.6, upper-lower))
    origin = (lo+hi)/2 - scale*(lower+upper)/2*np.array([1,-1])
    def pixel(xy):
        a = origin+np.asarray(xy)*[scale, -scale]
        return tuple(np.rint(a).astype(int))
    for axis in (0, 1):
        for v in np.arange(math.floor(lower[axis]), math.ceil(upper[axis])+1):
            a, b = lower.copy(), upper.copy(); a[axis] = b[axis] = v
            d.line([pixel(a), pixel(b)], fill='#dae1de', width=1)
    if len(raw)>1:d.line([pixel(x) for x in raw[:, 1:3]], fill='#bdc9c8', width=3)
    for i, (a, b) in enumerate(zip(anchors[:-1], anchors[1:])):
        ratio=i/max(1,len(anchors)-1);color=(int(25+180*ratio),int(135-35*ratio),int(141-90*ratio))
        d.line([pixel(a[1:3]), pixel(b[1:3])], fill=color, width=5)
    for i, g in enumerate(data['goals']):
        x,y=pixel(g['goal'][:2]);d.ellipse((x-5,y-5,x+5,y+5),fill='#d38d36')
        if i%max(1,len(data['goals'])//20)==0:text(x+5,y-16,str(i),14)
    for label, xy, color in [('START',raw[0,1:3],'#1b9b75'),('END',raw[-1,1:3],'#b6473a')]:
        x,y=pixel(xy);d.ellipse((x-8,y-8,x+8,y+8),fill=color);text(x+10,y+3,label,17)
    route=metrics['route'];cmd=metrics['command'];motion=metrics['estimated_motion']
    y=105
    for line in ['Denoised length: %.3f m'%route['denoised_length_m'],
                 'Raw estimate: %.3f m'%route['raw_estimated_length_m'],
                 'Translation cmd: %.1f%%'%(100*cmd['fractions']['translation']),
                 'Turn-only cmd: %.1f%%'%(100*cmd['fractions']['turn_only']),
                 'Zero/subthreshold: %.1f%%'%(100*cmd['fractions']['zero_or_subthreshold']),
                 'Estimated motion: %.1f%%'%(100*motion['fraction_above_threshold']),
                 'Goals: %d'%metrics['goals']['count'],
                 'Short targets: %d'%metrics['goals']['short_targets_under_035m'],
                 'Cell reentries: %d'%route['grid_revisit']['repeated_cell_entries'],
                 'Historical STALE: unavailable']:
        text(1070,y,line,18);y+=36
    text(55,756,'Command timeline (simulation time, not actuator motion)',23)
    colors={'translation':'#167d75','turn_only':'#d18c29','mixed':'#9b58a2','zero_or_subthreshold':'#c8cfce'}
    start,end=metrics['time']['analysis_start_sim_s'],metrics['time']['analysis_end_sim_s']
    for v in data['commands']:
        x0=55+(v['start']-start)/max(1e-9,end-start)*1380
        x1=55+(v['end']-start)/max(1e-9,end-start)*1380
        d.rectangle((x0,805,x1,860),fill=colors[v['kind']])
    for t in np.linspace(start,end,7):
        x=55+(t-start)/max(1e-9,end-start)*1380;d.line((x,860,x,872),fill=grey);text(x-18,875,'%.1fs'%t,16)
    x=55
    for label,color in colors.items():d.rectangle((x,930,x+20,950),fill=color);text(x+28,926,label,18);x+=340
    text(55,990,'Grey trace: raw pose; coloured trace: denoised anchors; orange points: selected goals.',18,grey)
    text(55,1020,'No scene truth. Cell revisit != sensor area overlap. Worker wait cannot be reconstructed exactly.',18,grey)
    page.save(target)


def self_test():
    # A stationary jittering estimate must not manufacture driven path length.
    t=np.arange(0,10,.1);j=np.column_stack((t,.001*np.sin(t*9),.001*np.cos(t*7),t*0))
    assert len(anchored_path(j)) == 1
    forward=np.column_stack((t,.1*t,t*0,t*0))
    p=anchored_path(forward);assert .94 < np.linalg.norm(np.diff(p[:,1:3],axis=0),axis=1).sum() <= .99
    commands=np.array([[.1,0,0,0],[.2,.15,0,0],[.3,0,0,.2],[.4,0,0,0]])
    a=command_intervals(commands,0,.4)
    assert [v['kind'] for v in a]==['zero_or_subthreshold','translation','turn_only','zero_or_subthreshold']
    back=np.array([[0,0,0,0],[1,1,0,0],[2,0,0,math.pi]])
    q=grid_route(back,.1,.5);assert q['opposite_direction_reentries']>0
    print('route_metrics self-test PASS')


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs',nargs='*')
    parser.add_argument('--output',type=Path,default=ROOT/'tests/route_metrics_results')
    parser.add_argument('--smooth-window',type=float,default=.5)
    parser.add_argument('--deadband',type=float,default=.02)
    parser.add_argument('--grid',type=float,default=.1)
    parser.add_argument('--startup-cut',type=float,default=4.)
    parser.add_argument('--motion-threshold',type=float,default=.025)
    parser.add_argument('--yaw-threshold',type=float,default=.05)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test()
    runs=args.runs or ([] if args.self_test else DEFAULT_RUNS)
    args.output.mkdir(parents=True,exist_ok=True)
    summaries=[]
    for run in runs:
        metrics,data=analyze_run(run,args.smooth_window,args.deadband,args.grid,args.startup_cut,args.motion_threshold,args.yaw_threshold)
        dest=args.output/metrics['run'];dest.mkdir(exist_ok=True)
        (dest/'metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
        draw_plot(metrics,data,dest/'trajectory.png')
        summaries.append(metrics)
        print(metrics['run'],'length %.3fm'%metrics['route']['denoised_length_m'],
              'translation %.1f%%'%(100*metrics['command']['fractions']['translation']),
              'zero %.1f%%'%(100*metrics['command']['fractions']['zero_or_subthreshold']))
    if summaries:
        (args.output/'summary.json').write_text(json.dumps(summaries,indent=2,allow_nan=False)+'\n')
        print(args.output/'summary.json')


if __name__=='__main__':main()
