"""Paired offline proposal ablation. No execution, voting or reference images.

Use final sensor maps and final vote deficits at a fixed set of past positions.
Compare identical queries with only the relative yaw lattice changed. This
deliberately uses later measurements and is not a closed-loop performance test.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tests.preview_visual_route import load
from exploration import adaptive_route as policy, aisle
from exploration.async_select import snapshot
from exploration.home_field import HomeField
from exploration.search import wrap
from exploration.residual_views import route_gains

DEST=ROOT/'tests/camera_audit_results/adaptive'


def query(source,t,trace,step):
    e=snapshot(source)
    e.pose=np.array(trace[-1][1:4])
    e._physical_pose=e.pose.copy()
    e.map.current_pose=(*e.pose,0.)
    e.now=t
    e.history=trace
    e.goal=None
    e.selection_stats={}
    e.follower.set_path([])
    e.failed=[]
    if not e.valid(e.pose,e.pose):
        return dict(status='pose_conflict')
    clear=ndi.distance_transform_edt(~e.grid['obstacle'])*e.map.resolution
    supported=e.grid['supported']
    if e.start_region is not None:
        supported=supported|e.start_region.support
    e._home_field=HomeField(e,clear,supported)
    e._home_cost=e._home_field.estimate(e.pose[:2])
    # Body-relative 0, +/-90 and 180 deg are a strict subset of 24 rays.
    angles=policy.headings(e.pose[2])[::step]
    with patch.object(policy,'headings',return_value=angles):
        proposal=policy.propose(e,clear)
    if proposal is None:
        return dict(status='no_proposal')
    path,gain,meta=proposal
    assert all(e.valid(a,b) for a,b in zip(path,path[1:]))
    assert policy.reserve(e,path)
    targets,floor,roof,weak=next(route_gains(e,tuple(e.pose),[path]))
    return dict(status='proposed',end=path[-1],length_m=meta['length_m'],
                turn_rad=wrap(meta['travel_yaw']-e.pose[2]),
                predicted_targets=targets,floor=floor,under_roof=roof,
                one_frame_short=weak,estimated_home_m=meta['estimated_home_m'],
                second_leg=meta['exit_prediction'] is not None)


def paired(folder):
    log=json.loads((folder/'exploration.json').read_text())
    assert log['config']['camera_route']=='adaptive' and not log['truth_used_for_planning']
    for name,digest in log['source_hashes_at_launch'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, name
    source=load(folder)
    # Reconstruct the base height used in the existing map replay tools.
    # Pose selection is fixed by elapsed simulation time, independent of gains.
    rows=[]
    for t in np.arange(30.,log['return_home']['started'],30.):
        trace=[p for p in source.history if p[0]<=t]
        if not trace:continue
        a=query(source,float(t),trace,6)
        b=query(source,float(t),trace,1)
        rows.append(dict(t=float(t),pose=trace[-1][1:4],four=a,twenty_four=b))
    return dict(run=folder.name,layout=json.loads((folder/'sim_layout.json').read_text())['layout'],
                base_height_m=source.base_height,final_map=True,final_votes=True,executed=False,
                queries=rows)


def main(paths):
    rows=[paired(folder) for folder in paths]
    (DEST/'ablation.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    lines=['# 相同感知图上的方向采样消融','',
           '每隔 30 秒取实际轨迹位姿和当时之前的行走历史，给两个选择器同一张终局传感器地图和同一份终局相机票数。回放相机按水平机身、高度 0.30 m 估计。仅改变相对机身的航向采样数，其他评分和安全检查相同。统计首次候选段的预测新增目标，扣除当前视野，包含转身时的视线。未提出候选时按零计。','',
           '这里使用了晚于查询时刻的数据，只用于比较方向采样的影响。未实际执行，不能据此推断覆盖率、闭环路程或返航成功率。','',
           '| 场景 | 查询 | 位姿冲突 | 4 向有候选 | 24 向有候选 | 4 向 / 24 向预测目标均值 | 24 向采纳非直角方向 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for item in rows:
        q=item['queries']
        if not q:continue
        def count(k):
            return sum(row[k]['status']=='proposed' for row in q)
        def avg(k):
            return np.mean([row[k].get('predicted_targets',0) for row in q])
        changed=sum(abs(math.remainder(row['twenty_four'].get('turn_rad',0),math.pi/2))>.01 for row in q)
        conflicts=sum(row['four']['status']=='pose_conflict' for row in q)
        lines.append('| %s | %d | %d | %d | %d | %.1f / %.1f | %d |'%(item['layout'],len(q),
            conflicts,count('four'),count('twenty_four'),avg('four'),avg('twenty_four'),changed))
    (DEST/'ablation.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[-len(rows):]))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',nargs='+',type=Path)
    main(parser.parse_args().folders)
