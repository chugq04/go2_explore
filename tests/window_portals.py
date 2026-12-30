"""Report final-map checks separately from actual crossing goals."""
from pathlib import Path
import json

DEST=Path(__file__).resolve().parent/'camera_audit_results/window'

def read(name):
    return json.loads((DEST/name).read_text())


def render():
    lines=['# 最终雷达地图的穿越检查','',
           '仅离线枚举沿两个坐标轴的双向直线。普通模式使用在线包络，窄模式额外保留已退休命中，并分别验证切换工作区和整段。两种模式独立生成候选。未放行仅说明当前采样和地图没有提供足够证据。双端合格只代表入口与出口分别通过，未代表中途安全。','',
           '窄模式末两列仅统计双端合格的直线，使用全部连续扫掠体素。多帧命中和未知可同时存在。在线接收穿越目标数另见[任务记录](results.md)。','',
           '| 试验 | 普通合格 / 检查 | 普通双端合格 | 窄合格 / 检查 | 窄双端合格 | 路径含至少三帧命中 | 路径含未知 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for row in read('trials.json')[1:]:
        run=row['run']
        if not row['boundary']['trusted']:
            lines.append(f"| {row['variant']} | 边界未确认，未审核 | — | — | — | — | — |")
            continue
        wide=read(run+'_general.json')
        narrow=read(run+'.json')
        assert wide['run']==narrow['run']==run and not wide['executed']
        assert not narrow['portal_stats']['truncated'] and not wide['statistics']['truncated']
        blocked=narrow['full_sweep_open_ends']
        lines.append(f"| {row['variant']} | [{len(wide['accepted'])} / {wide['statistics']['checked']}]({run}_general.json) | "
                     f"{sum(wide['open_ends'].values())} | [{len(narrow['accepted'])} / {narrow['portal_stats']['checked']}]({run}.json) | "
                     f"{narrow['both_ends_clear']} | {blocked['any_three_or_more']} | {blocked['any_unknown']} |")
    (DEST/'portals.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    render()
