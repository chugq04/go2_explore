"""Offline narrow gate replay and camera evidence for measured low-roof floor.

Run: OPENBLAS_NUM_THREADS=1 python -B tests/desk_latest.py
No scene geometry, camera pose truth or ROS. Never update the saved maps.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests import narrow_map_check as replay

RUN = '20261229_203239_498061'
SRC = ROOT/'mapping_output'/RUN
OUT = ROOT/'tests/desk_latest_results'


def camera_floor():
    with np.load(SRC/'camera_coverage.npz', allow_pickle=False) as cam:
        meta = json.loads(str(cam['metadata_json']))
        c, votes, origin, scale = cam['cells'], cam['counts'], cam['origin'], float(cam['resolution'])
    with np.load(SRC/'exploration_map.npz', allow_pickle=False) as m:
        roof, blocked, floor, task = m['overhead'], m['occupied'], m['ground_hits'], m['task']
        lo, res = m['origin'], float(m['resolution'])
    with np.load(SRC/'view_evidence.npz', allow_pickle=False) as d:
        assert np.allclose(lo,d['origin']) and np.isclose(res,float(d['fine_resolution']))
        hit = d['raw_hit_history'];active = d['active_occupied']
    assert scale == .10 and res == .05 and np.all(origin == 0) and meta['required_frames']==3
    assert len(c)==len(votes) and (votes>=3).sum()==meta['confirmed_surface_voxels']
    z=lo[2]+res*(np.arange(hit.shape[2])+.5)
    # At least three frames at ONE fine cell in the tabletop-height band.
    # An overhead flag alone (e.g. 1.1m shelves) is insufficient. No closing.
    top=(z>=.65)&(z<.85)
    low_roof=roof & task & ((hit[:,:,top]>=3)&active[:,:,top]).any(axis=2)
    high=(active[:,:,z>=1.30]).any(axis=2)
    labels,_=ndi.label(low_roof,np.ones((3,3),bool))
    sizes=np.bincount(labels.ravel());sizes[0]=0
    ids=sorted(np.argsort(-sizes)[:2],key=lambda j:np.where(labels==j)[1].mean())
    assert len(ids)==2 and all(sizes[j]>0 for j in ids)
    # Avoid counting feet of cabinets/back panels as ground. Even a low
    # historical return, later retired, excludes the affected XY column.
    obstructed=blocked | (hit[:,:,(z>=.05)&(z<.65)]>0).any(axis=2)
    # The optical and navigation lattices have different XY origins. Use the
    # actual footprint of each camera bin; a centre-only check is secondary.
    begin=np.floor(lo[:2]/scale).astype(int)+1
    end=np.floor((lo[:2]+np.asarray(roof.shape)*res)/scale).astype(int)
    ij=np.stack(np.meshgrid(*[np.arange(a,b) for a,b in zip(begin,end)],indexing='ij'),axis=-1).reshape(-1,2)
    xy=(ij+.5)*scale
    first=np.floor((ij*scale-lo[:2]+1e-9)/res).astype(int)
    last=np.floor(((ij+1)*scale-lo[:2]-1e-9)/res).astype(int)
    center=np.floor((xy-lo[:2])/res).astype(int)
    # For this run each camera bin overlaps exactly 3x3 navigation cells.
    assert np.all(last-first==2) and np.all(first>=0) and np.all(last<roof.shape)
    xx=first[:,0,None,None]+np.arange(3)[None,:,None]
    yy=first[:,1,None,None]+np.arange(3)[None,None,:]
    def block(mask):return mask[xx,yy]
    def anycol(mask):return block(mask).any(axis=(1,2))
    def allcol(mask):return block(mask).all(axis=(1,2))
    def centercol(mask):return mask[tuple(center.T)]
    # Grade negative and nonnegative Z separately: same-frame observations
    # may straddle zero. Never sum two vote counts to qualify the floor.
    index={tuple(k):int(v) for k,v in zip(c,votes)}
    neg,pos=[np.array([index.get((i,j,k),0) for i,j in ij]) for k in (-1,0)]
    best=np.maximum(neg,pos)
    def summarize(mask):
        n=int(mask.sum());confirmed=int((mask&(best>=3)).sum());weak=int((mask&(best>0)&(best<3)).sum())
        absent=int((mask&(best==0)).sum());assert confirmed+weak+absent==n
        return dict(xy_bins=n,confirmed=confirmed,weak_only=weak,no_camera_endpoint=absent,
                    not_confirmed=n-confirmed,confirmed_fraction=confirmed/n if n else None,
                    confirmed_negative_z=int((mask&(neg>=3)).sum()),
                    confirmed_only_nonnegative_z=int((mask&(neg<3)&(pos>=3)).sum()),
                    missing_examples_xy_m=xy[mask&(best==0)][:5].round(3).tolist())
    out=dict(run=RUN,camera_frames=meta['frames'],camera_resolution_m=scale,map_resolution_m=res,
             map_origin=lo.tolist(),camera_origin=origin.tolist(),
             overhead_xy_5cm=int(roof.sum()),high_1p30_or_above_xy_5cm=int(high.sum()),
             high_without_confirmed_low_roof_xy_5cm=int((high&~low_roof).sum()),
             low_roof_xy_5cm=int(low_roof.sum()),low_band_m=[.65,.85],
             camera_z_bins=[-1,0],camera_height_interval_m=[-.10,.10],
             denominator='10cm camera XY bins wholly under one of the two largest measured low-roof components, no 5-65cm obstacle column in bin, at least one overlapping 5cm ground cell with >=3 actual floor hits',
             limitations='Proxy only. No semantic desk truth, no precise Z/normal within camera voxels. Absence means no endpoint in the saved floor band, not proof of physical invisibility or free space. No inference about the unmeasured extent of tabletops or ceiling.',components=[])
    valid=np.zeros(len(ij),bool);secondary=valid.copy();allunder=valid.copy();parent=np.zeros(len(ij),np.int16)
    for j in ids:
        panel=labels==j
        core=allcol(panel)&~anycol(obstructed)
        primary=core&anycol(floor>=3)
        broad=centercol(panel&~obstructed&(floor>=3))
        parent[primary]=j;valid|=primary;secondary|=broad;allunder|=core
        cells=np.argwhere(panel)
        out['components'].append(dict(label=int(j),size_5cm=int(sizes[j]),
            bounds_xy_m=[(lo[:2]+cells.min(0)*res).tolist(),(lo[:2]+(cells.max(0)+1)*res).tolist()],
            primary=summarize(primary),center_sensitivity=summarize(broad),core_including_unconfirmed_ground=summarize(core)))
    out.update(primary=summarize(valid),center_sensitivity=summarize(secondary),core_including_unconfirmed_ground=summarize(allunder))
    np.savez_compressed(OUT/'floor_bins.npz',xy_bins=ij[allunder],confirmed_lidar_ground=valid[allunder],
                        component_if_primary=parent[allunder],votes_z_minus_1=neg[allunder],votes_z_0=pos[allunder],resolution=scale,origin=origin)
    render(ij,valid,core_mask=allunder,votes=best)
    return out


def render(ij,valid,core_mask,votes):
    from PIL import Image, ImageDraw, ImageFont
    def font(size):return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',size)
    colors=['#20C7AC','#F3B44B','#E66771','#68778F']
    image=Image.new('RGB',(1110,980),'#101B2A');draw=ImageDraw.Draw(image)
    x0,y0=ij[core_mask].min(axis=0);x1,y1=ij[core_mask].max(axis=0)
    scale=min(16,940//(x1-x0+1),775//(y1-y0+1))
    def pt(i,j):return (102+int(i-x0)*scale,115+int(y1-j)*scale)
    draw.text((45,20),'Under-desk floor evidence  |  10 cm camera bins',font=font(25),fill='white')
    draw.text((46,61),'FAST-LIO map  /  '+RUN+'  /  Empty background is outside the sample, not free space.',font=font(16),fill='#B4C3D8')
    for i in range(x0,x1+1):
        if i%10==0:draw.text((pt(i,y1)[0],90),str(i/10),font=font(14),fill='white')
    for j in range(y0,y1+1):
        if j%10==0:draw.text((55,pt(x0,j)[1]),str(j/10),font=font(14),fill='white')
    for (i,j),ok,score in zip(ij[core_mask],valid[core_mask],votes[core_mask]):
        x,y=pt(i,j);kind=3 if not ok else 0 if score>=3 else 1 if score else 2
        draw.rectangle((x,y,x+scale-2,y+scale-2),fill=colors[kind])
    labels=['Confirmed 3+','Weak 1-2','No endpoint','Ground not established']
    counts=[(valid&(votes>=3)).sum(),(valid&(votes>0)&(votes<3)).sum(),(valid&(votes==0)).sum(),(core_mask&~valid).sum()]
    for x,label,n,color in zip([50,305,520,765],labels,counts,colors):
        draw.rectangle((x,922,x+16,938),fill=color);draw.text((x+23,919),label+' : '+str(n),font=font(17),fill='white')
    image.save(OUT/'floor_evidence.png')


def main():
    OUT.mkdir(exist_ok=True)
    sources=['camera_coverage.npz','exploration_map.npz','view_evidence.npz','exploration.json']
    def hashes():return {name:hashlib.sha256((SRC/name).read_bytes()).hexdigest() for name in sources}
    before=hashes();previous=replay.OUT
    try:
        replay.OUT=OUT
        gates=replay.audit(RUN)
    finally:replay.OUT=previous
    report=dict(source_sha256=before,narrow_candidate_count=gates['portal_stats']['checked'],
        narrow_accepted=len(gates['accepted']),open_ends=gates['both_ends_clear'],
        open_ends_reasons=gates['gate_counts']['narrow_open_ends'],full_sweep=gates['full_sweep_open_ends'],
        floor=camera_floor())
    assert before==hashes()
    (OUT/'report.json').write_text(json.dumps(report,indent=2,default=replay.plain)+'\n')
    print(json.dumps(report['floor'],indent=2))


if __name__=='__main__':main()
