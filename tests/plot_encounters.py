"""Compare encounters from one build. Offline only, using recorded commands and FAST-LIO."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from local_trial import ROOT, summarize


def read_trials(folders):
    reference = None
    rows = []
    for folder in folders:
        row = json.loads((folder/'local_trial.json').read_text())
        if row != summarize(folder, row['commit'], row['stride']):
            raise ValueError(f'{folder} has changed since evaluation')
        if not row['actor'] or row['actor']['trigger_s'] is None:
            raise ValueError(f'{folder} has no recorded encounter')
        report = json.loads((folder/'exploration.json').read_text())
        config = report['config'].copy()
        config.pop('local_navigation', None)
        key = (row['commit'], row['layout'], row['stride'], row['scene_sha256'],
               row['body_sha256'], row['mujoco'], config)
        if reference is not None and key != reference:
            raise ValueError('Trials must match in build, layout, sensing and mission settings')
        reference = key
        with np.load(folder/'exploration_map.npz') as data:
            track = data['trajectory']
        rows.append((row, report, track))
    return rows


def draw(rows, output):
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'mapping_output'/'mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    ink, muted = '#143148', '#536d7c'
    plt.rcParams.update({'text.color': ink, 'axes.edgecolor': '#bed0db',
                         'xtick.color': muted, 'ytick.color': muted})
    n = len(rows)
    fig, axes = plt.subplots(n, 2, squeeze=False, figsize=(12, 2.15*n+2.3),
                             gridspec_kw={'width_ratios': [1, 1.4]})
    fig.subplots_adjust(left=.22, right=.965, bottom=.13, top=.82, hspace=.48, wspace=.16)
    first = rows[0][0]
    fig.text(.037, .935, 'Go2   /   行人进场后的控制与返航', fontproperties=font, size=21)
    fig.text(.037, .895, f"MuJoCo   ·   {first['commit'][:7]}   ·   {first['layout']}   ·   "
             f"雷达步幅 {first['stride']}   ·   探索预算 {first['budget_s']:g} s",
             fontproperties=font, color=muted, size=11)
    for ax, title in zip(axes[0], ('采样前向速度指令  (m/s)', '距起点的 FAST-LIO 估计距离  (m)')):
        ax.set_title(title, loc='left', fontproperties=font, fontsize=13, pad=13)
    duration = max(r['sim_s']-r['actor']['trigger_s'] for r, _, _ in rows)
    max_y = max(np.linalg.norm(track[:, 1:3]-report['return_home']['home'][:2], axis=1).max()
                for _, report, track in rows)
    for (left, right), (r, report, track) in zip(axes, rows):
        t0 = r['actor']['trigger_s']
        cmd = np.asarray(report['applied_command_samples'])
        colour = '#167c76' if r['local_navigation'] else '#54667c'
        for ax in left, right:
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', color='#e1e9ee', linewidth=.75)
            ax.axvline(0., color='#bf591d', linestyle='--', lw=1.2)
            ax.tick_params(length=0, pad=5, labelsize=9)
        left.step(cmd[:, 0]-t0, cmd[:, 1], where='post', color=colour, lw=2)
        left.set(xlim=(-2, 10), ylim=(-.045, max(.21, cmd[(cmd[:, 0]-t0 <= 10), 1].max()+.04)))
        distances = np.linalg.norm(track[:, 1:3]-report['return_home']['home'][:2], axis=1)
        right.plot(track[:, 0]-t0, distances, color=colour, lw=2)
        right.set(xlim=(-2, duration+2), ylim=(-.05, max_y*1.12))
        if report['camera_at_return']:
            start = report['camera_at_return']['time_s']
            mask = track[:, 0] >= start
            right.plot(track[mask, 0]-t0, distances[mask], color='#802d91', lw=2.4)
        mode = '开启' if r['local_navigation'] else '关闭'
        case = {'cross': '横穿', 'block': '占道'}[r['traffic']]
        result = '返航停稳' if r['home'] else '未能返航'
        y = left.get_position().y0 + left.get_position().height/2
        fig.text(.037, y+.033, f'{case}   ·   局部避障{mode}', fontproperties=font, size=12)
        fig.text(.037, y-.001, result, fontproperties=font, size=11, color=colour)
        fig.text(.037, y-.033, r['run'][9:], color=muted, size=9)
    fig.text(.22, .056, '横轴为相对进场时间（秒）。橙色虚线为进场触发，紫色为返航阶段。',
             fontproperties=font, size=11)
    fig.text(.22, .026, '指令每 0.1 秒采样一次。停车指令不等于机身静止，返航停稳不代表覆盖完成。',
             fontproperties=font, color=muted, size=10)
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folders', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    draw(read_trials(args.folders), args.output)
