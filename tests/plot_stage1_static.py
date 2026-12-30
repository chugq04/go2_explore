"""Compare static stage 1 receipts, keeping legacy and GUI protocols separate."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from local_trial import ROOT, summarize
from flow_study import motion, retrace_samples
from route_metrics import anchored_path


LAYOUTS = {'office': '双排桌办公室', 'islands': '岛式障碍', 'oblique': '斜向桌柜'}


def read_runs(folders, repeats=False, gui_comparison=False):
    runs = {}
    for folder in folders:
        study = None
        if gui_comparison:
            from departure_study import summarize as gui_summary
            study, _, _, row = gui_summary(folder)
        else:
            row = json.loads((folder/'local_trial.json').read_text())
        layout = row['layout']
        key = row['commit'] if gui_comparison else row['run'] if repeats else layout
        if (row['traffic'] or key in runs or layout not in LAYOUTS or
                not row['local_navigation'] or row['stride'] != (1 if gui_comparison else 3)
                or row['budget_s'] != 240):
            raise ValueError(f'{folder} is not a distinct static regression case')
        if not gui_comparison and summarize(folder, row['commit'], row['stride']) != row:
            raise ValueError(f'{folder} failed source or receipt verification')
        report = json.loads((folder/'exploration.json').read_text())
        with np.load(folder/'exploration_map.npz') as z:
            path = z['trajectory']
        with np.load(folder/'targets_at_return.npz') as z:
            mask = z['targets'][:, :, 0].astype(int)
            mask += (z['confirmed'][:, :, 0] & (mask > 0)).astype(int)
            if np.sum(mask == 1) != row['missing']['floor']:
                raise ValueError('Inconsistent ground evidence')
            res = float(z['resolution_m'])
            x, y = z['origin_xy_cells']*res
            extent = (x, x+res*mask.shape[0], y, y+res*mask.shape[1])
        runs[key] = row, report, path, mask, extent, study
    if gui_comparison:
        keys = ('layout','scene_sha256','mujoco','body_sha256')
        if len(runs)!=3 or len({tuple(v[0][k] for k in keys) for v in runs.values()})!=1:
            raise ValueError('Provide one verified GUI run per version on the same layout')
        return list(runs.values())
    keys = ('commit', 'mujoco', 'body_sha256', 'config_sha256')
    if repeats:
        keys += ('layout','scene_sha256')
    if (len(runs)!=3 or (not repeats and runs.keys()!=LAYOUTS.keys()) or
            len({tuple(v[0][k] for k in keys) for v in runs.values()}) != 1):
        raise ValueError('Provide three matched runs, one per layout or three repeats')
    return [runs[k] for k in (sorted(runs) if repeats else LAYOUTS)]


def draw(runs, output):
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'mapping_output'/'mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Circle

    font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    ink, muted, teal, orange = '#163247', '#506678', '#a5dcd3', '#f59956'
    blue, purple, red, gray = '#06469c', '#832985', '#b11b3b', '#e5ebef'
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 7.7))
    fig.subplots_adjust(left=.035, right=.977, bottom=.254, top=.805, wspace=.09)
    ref = runs[0][0]
    comparison = runs[0][-1] is not None
    repeats = not comparison and len({row['layout'] for row,*_ in runs}) == 1
    def text(x, y, message, size=11, color=ink):
        fig.text(x, y, message, fontproperties=font, size=size, color=color)
    text(.035, .925, 'Go2   /   静态布局的行走轨迹与地面观测', 21)
    subtitle = '同一布局三次独立启动' if repeats else '每种布局各一次'
    if comparison:
        text(.035, .874, f"MuJoCo 图形闭环   ·   FAST-LIO2   ·   {LAYOUTS[ref['layout']]}   ·   雷达步幅 1   ·   探索预算 240 秒   ·   每版一次", 11, muted)
    else:
        text(.035, .874, f"MuJoCo   ·   FAST-LIO2   ·   {ref['commit'][:7]}   ·   雷达步幅 3   ·   探索预算 240 秒   ·   {subtitle}", 11, muted)
    for i, (ax, run) in enumerate(zip(axes, runs),1):
        row, report, path, mask, extent, study = run
        name = LAYOUTS[row['layout']] + (f'  /  {i}' if repeats else '')
        if comparison:
            mode = '启用侧移' if study['lateral_enabled'] else '未启用侧移'
            name = f"{row['commit'][:7]}   /   {mode}"
        start = report['camera_at_return']['time_s']
        before = motion(path, np.asarray(report['applied_command_samples']), start)
        ax.imshow(mask.T, extent=extent, origin='lower', cmap=ListedColormap([gray, orange, teal]),
                  interpolation='nearest', vmin=0, vmax=2)
        bounds = report['boundary_inference'].get('bounds')
        if bounds is None:
            raise ValueError('No measured bounds available for plotting')
        ax.set(xlim=bounds[:2], ylim=bounds[2:], xticks=[], yticks=[], facecolor=gray)
        for spine in ax.spines.values():
            spine.set_color('#abbdc6')
        ax.set_title(name, loc='left', size=15, color=ink, fontproperties=font, pad=11)
        ax.set_title(row['run'][9:], loc='right', size=10, color=muted, pad=12)
        ax.plot(*path[:, 1:3].T, color='white', lw=4.4)
        ax.plot(*path[:, 1:3].T, color=blue, lw=2)
        ax.plot(*path[path[:, 0]>=start, 1:3].T, color=purple, lw=2.3)
        if comparison:
            dwell = study['dwell']['longest']
            ax.add_patch(Circle(dwell['center_xy'], study['dwell']['radius_m'],
                                facecolor='none', edgecolor=red, lw=2, zorder=4))
            for move in study['lateral_goals']:
                if move['applied_samples']:
                    step = path[(path[:,0]>=move['first_applied_s']) &
                                (path[:,0]<=move['last_applied_s']+.1)]
                    ax.plot(*step[:,1:3].T, lw=5, color='#ffdf4c', zorder=3)
        if repeats:
            end = report['applied_command_samples'][-1][0]
            xy,_,opposite,step = retrace_samples(anchored_path(path[(path[:,0]>=4.) & (path[:,0]<=end)]))
            retraced = xy[opposite<.35]
            if len(retraced)*step != row['opposite_m']:
                raise ValueError('Inconsistent retrace samples')
            ax.scatter(*retraced.T, s=9, color='#ffdf4c', edgecolors=ink, linewidths=.3, zorder=3)
        ax.scatter(*path[0, 1:3], c=ink, edgecolors='white', s=53, zorder=4)
        for event in report['local_motion']['events']:
            if event['event']=='yield':
                ax.scatter(*event['pose'][:2], s=68, c=red, marker='X', edgecolors='white', zorder=5)
        x, y = ax.get_position().x0, ax.get_position().y0
        if comparison:
            text(x, y-.041, f"最长驻留 {dwell['seconds']:.1f} s    时段 {dwell['start_s']:.1f}–{dwell['end_s']:.1f} s")
            repeat=study['opposite']
            text(x, y-.078, f"反向重走    探索 {repeat['exploration_m']:.2f} m    返航 {repeat['return_m']:.2f} m")
        else:
            text(x, y-.041, f"全程 {row['LIO_length_m']:.2f} m    反向重走 {row['opposite_m']:.2f} m")
            text(x, y-.078, f"返航前反向重走 {before['opposite_m']:.2f} m    误让行 {len(row['yield_s'])} 次")
        status = '返航停稳' if row['home'] else '返航失败'
        text(x, y-.115, f"地面缺 {row['missing']['floor']:,} 格    {status}    误差 {100*row['home_error_m']:.1f} cm",
             10, muted)
    handles = [Patch(color=teal, label='地面已确认'), Patch(color=orange, label='地面待确认'),
               Patch(color=gray, label='未纳入地面目标'), Line2D([], [], color=blue, label='探索'),
               Line2D([], [], color=purple, label='返航'),
               Line2D([], [], color=ink, marker='o', ls='', label='起点'),
               Line2D([], [], color=red, marker='X', ls='', label='误让行位置')]
    if comparison:
        handles.extend([Line2D([], [], color=red, marker='o', markerfacecolor='none',
                               ls='', label='最长驻留区域'),
                        Line2D([], [], color='#ffdf4c', lw=5, label='实际侧移')])
    if repeats:
        handles.append(Line2D([], [], markerfacecolor='#ffdf4c', markeredgecolor=ink,
                              marker='o', ls='', label='反向重走'))
    fig.legend(handles=handles, ncol=len(handles), loc='lower left', bbox_to_anchor=(.027,.072),
               frameon=False, prop=font, labelcolor=ink)
    note = '圆圈标出探索时连续驻留最久的半径 0.5 米区域。' if comparison else '相邻停车标记可能重叠。'
    text(.035, .04, '地面格按返航前的在线目标和相机首交点统计。'+note+'返航停稳不代表视觉覆盖完成。', 10, muted)
    fig.savefig(output, dpi=135)
    plt.close(fig)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs=3)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--repeats', action='store_true',
                        help='Compare three independent starts in one static layout')
    group.add_argument('--gui-comparison', action='store_true',
                       help='Compare three control versions in a single paced GUI layout')
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    draw(read_runs(args.folders,args.repeats,args.gui_comparison),args.output)
