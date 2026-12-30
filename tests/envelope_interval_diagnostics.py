"""Read-only production diagnostic: preserve multiple Y intervals per 4cm XZ tile.

Uses ORIGINAL full analytic primitive AABBs, never reverse-engineers gaps from
single min/max slabs. Output is diagnostic only, not a certified new gait model.
No runtime map, hit, unknown policy, safety margin or robot control is modified.
"""
from pathlib import Path
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from exploration.body_envelope import BodyEnvelope,Margins

OUT=ROOT/'tests/envelope_interval_results'
PRODUCTION=['exploration/body_envelope.py','exploration/body_envelope_manifest.json',
 'exploration/planner.py','exploration/voxel.py','exploration/envelope_map.py',
 'locomotion.py','scene.xml','office.xml','robot/go2.xml','robot/sensors.xml']


def hashes():return {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in PRODUCTION}


def merge(intervals):
    if not len(intervals):return np.empty((0,2))
    a=np.asarray(intervals,float);a=a[np.argsort(a[:,0],kind='stable')]
    ends=np.maximum.accumulate(a[:,1]);split=np.r_[True,a[1:,0]>ends[:-1]+1e-12]
    starts=np.flatnonzero(split);last=np.r_[starts[1:]-1,len(a)-1]
    return np.column_stack((a[starts,0],ends[last]))


def fit_multi(bounds,old_raw):
    b=bounds.reshape(-1,2,3);boxes=[];tile_stats=[]
    # Exactly the ORIGINAL XZ boundaries, not regridding the old slab interiors.
    # Original full AABBs determine every Y interval below.
    for old in old_raw:
        lo,hi=old
        use=((b[:,0,0]<=hi[0]+1e-9)&(b[:,1,0]>=lo[0]-1e-9)&
             (b[:,0,2]<=hi[2]+1e-9)&(b[:,1,2]>=lo[2]-1e-9))
        intervals=b[use,:,1].copy()
        intervals[:,0]=np.floor(intervals[:,0]*1000)/1000
        intervals[:,1]=np.ceil(intervals[:,1]*1000)/1000
        united=merge(intervals)
        for yl,yh in united:boxes.append([[lo[0],round(float(yl),6),lo[2]],[hi[0],round(float(yh),6),hi[2]]])
        gaps=[(float(a[1]),float(c[0])) for a,c in zip(united,united[1:])]
        tile_stats.append(dict(xz=[float(lo[0]),float(hi[0]),float(lo[2]),float(hi[2])],
                               y_intervals=united.tolist(),gap_lengths=[v-u for u,v in gaps],
                               source_aabbs=int(use.sum())))
    return np.asarray(boxes),tile_stats


def certify(bounds,raw):
    """Continuous AABB containment, not just corner samples.

    XZ tiles partition every query AABB. Within a tile the Y intervals are
    disjoint; a connected full query Y interval must fit one merged interval.
    Thus sum of certified overlap AREAS must equal the entire AABB XZ area.
    """
    b=bounds.reshape(-1,2,3);fail=0;examples=[];max_deficit=0.
    for start in range(0,len(b),512):
        q=b[start:start+512];lo=q[:,0];hi=q[:,1]
        dx=np.maximum(0.,np.minimum(hi[:,None,0],raw[None,:,1,0])-np.maximum(lo[:,None,0],raw[None,:,0,0]))
        dz=np.maximum(0.,np.minimum(hi[:,None,2],raw[None,:,1,2])-np.maximum(lo[:,None,2],raw[None,:,0,2]))
        yfit=(lo[:,None,1]>=raw[None,:,0,1]-1e-10)&(hi[:,None,1]<=raw[None,:,1,1]+1e-10)
        covered=(dx*dz*yfit).sum(1);required=(hi[:,0]-lo[:,0])*(hi[:,2]-lo[:,2])
        deficit=required-covered;bad=np.flatnonzero(deficit>1e-10)
        fail+=len(bad);max_deficit=max(max_deficit,float(deficit.max(initial=0.)))
        for i in bad[:max(0,5-len(examples))]:examples.append(dict(flat_index=int(start+i),bounds=q[i].tolist(),deficit_m2=float(deficit[i])))
    return dict(checked_full_aabbs=len(b),failed_aabbs=fail,all_contained=fail==0,
                maximum_xz_area_deficit_m2=max_deficit,examples=examples,
                method='all supplied analytic primitive AABBs; complete XZ partition area and connected full-Y interval containment')


def expand(raw):
    m=Margins();radius=np.linalg.norm(np.maximum(abs(raw[:,0,:2]),abs(raw[:,1,:2])),axis=1)
    pad_xy=m.tracking_xy+m.localization_xy+m.model_sampling_xy+2*radius*np.sin(m.yaw_radians/2)
    pad=np.c_[pad_xy,pad_xy,np.full(len(raw),m.vertical)]
    return np.stack((raw[:,0]-pad,raw[:,1]+pad),axis=1)


def union_volume(boxes):
    """Exact orthogonal partition volume, including overlapping expanded boxes."""
    xs=np.unique(boxes[:,:,[0]].ravel());zs=np.unique(boxes[:,:,[2]].ravel());total=0.
    for x0,x1 in zip(xs,xs[1:]):
        if x1-x0<1e-12:continue
        a=boxes[(boxes[:,0,0]<(x0+x1)/2)&(boxes[:,1,0]>(x0+x1)/2)]
        for z0,z1 in zip(zs,zs[1:]):
            if z1-z0<1e-12:continue
            use=(a[:,0,2]<(z0+z1)/2)&(a[:,1,2]>(z0+z1)/2)
            y=merge(a[use,:,1]);total+=(x1-x0)*(z1-z0)*float((y[:,1]-y[:,0]).sum())
    return total


def section(boxes,z=.075):
    a=boxes[(boxes[:,0,2]<=z)&(boxes[:,1,2]>=z)]
    xs=np.unique(a[:,:,0].ravel());rows=[];area=0.;middle=0.
    for x0,x1 in zip(xs,xs[1:]):
        use=(a[:,0,0]<(x0+x1)/2)&(a[:,1,0]>(x0+x1)/2)
        y=merge(a[use,:,1]);length=float((y[:,1]-y[:,0]).sum());area+=(x1-x0)*length
        hits_middle=bool(((y[:,0]<=0)&(y[:,1]>=0)).any())
        if hits_middle:middle+=x1-x0
        gaps=[]
        for lo,hi in zip(y,y[1:]):
            if lo[1]<0<hi[0]:gaps.append([float(lo[1]),float(hi[0])])
        rows.append(dict(x_range=[float(x0),float(x1)],y_intervals=y.tolist(),centerline_occupied=hits_middle,centerline_gap=gaps))
    return dict(z_m=z,occupied_xy_area_m2=area,centerline_occupied_x_length_m=middle,partitions=rows)


def unit():
    bounds=np.array([[[[-.04,-.2,0.], [.04,-.1,.08]], [[-.04,.1,0.],[.04,.2,.08]]]])
    old=np.array([[[-.04,-.2,0.],[0.,.2,.04]],[[0.,-.2,0.],[.04,.2,.04]],
                  [[-.04,-.2,.04],[0.,.2,.08]],[[0.,-.2,.04],[.04,.2,.08]]])
    raw,_=fit_multi(bounds,old);proof=certify(bounds,raw)
    assert proof['all_contained'] and len(raw)==8
    assert not any((b[0,1]<=0<=b[1,1]) for b in raw)
    broken=raw.copy();broken[:,1,1]-=.02
    assert not certify(bounds,broken)['all_contained']
    # An unsampled mid-Y hole must fail even if query corners fit outer pieces.
    bridge=np.array([[[[-.02,-.18,.01],[.02,.18,.07]]]])
    assert not certify(bridge,raw)['all_contained']
    return dict(pass_=True,source_boxes=2,multi_boxes=len(raw),corner_only_counterexample_rejected=True)


def plot_sections(result):
    from PIL import Image,ImageDraw,ImageFont
    names=list(result['profiles']);im=Image.new('RGB',(1400,180+250*len(names)),'#f4f7f6');d=ImageDraw.Draw(im)
    f=lambda n:ImageFont.truetype('DejaVuSans.ttf',n)
    d.text((25,15),'Diagnostic only: complete AABB-derived multi-Y envelope',font=f(26),fill='#183e45')
    d.text((25,54),'z = 0.075 m, ALL original uncertainty margins retained; no production/profile changes',font=f(18),fill='#42616a')
    for row,name in enumerate(names):
        p=result['profiles'][name];top=110+row*250
        for column,(key,label) in enumerate([('old_expanded','Old one Y range / XZ tile'),('multi_expanded','Diagnostic union of Y intervals')]):
            left=35+column*690;d.text((left,top),name+' | '+label,font=f(17),fill='#183e45')
            box=(left,top+32,left+640,top+215);d.rectangle(box,fill='white',outline='#a5b9bb')
            def xy(x,y):return (left+(x+.5)/1.*640,top+32+(.35-y)/.7*183)
            for r in p['sections'][key]['partitions']:
                x0,x1=r['x_range']
                for yl,yh in r['y_intervals']:
                    a=xy(x0,yh);b=xy(x1,yl);d.rectangle((*a,*b),fill='#658b91' if column==0 else '#29a18a')
            a=xy(-.5,0);b=xy(.5,0);d.line((*a,*b),fill='#dc745c',width=2)
            d.text((left,top+220),'body-local X forward / Y left; red is Y=0',font=f(14),fill='#42616a')
    d.text((25,im.height-48),'A gap is supported only by the supplied state set. General signed/transition/arc validation is not renewed.',font=f(17),fill='#8a423c')
    im.save(OUT/'critical_section.png')


def main(args):
    OUT.mkdir(exist_ok=True);before=hashes();data=ROOT/'tests/body_envelope_results/profile_data.npz'
    if not data.exists():raise RuntimeError('Original full primitive AABB dataset absent; cannot infer gaps from filled RAW slabs')
    bank=np.load(data);result=dict(diagnostic_only=True,production_profile_published=False,
        source=str(data.relative_to(ROOT)),source_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
        production_hashes_before=before,unit_fixture=unit(),profiles={})
    arrays={}
    for name in args.profiles:
        started=time.perf_counter();bounds=bank[name+'_bounds'];old=BodyEnvelope(name).raw
        if bounds.ndim!=4 or bounds.shape[1:]!=(34,2,3):raise ValueError('Not complete 34-primitive analytic AABBs')
        if not np.isfinite(bounds).all() or (bounds[:,:,1]<bounds[:,:,0]).any():raise ValueError('Invalid source AABBs')
        multi,tiles=fit_multi(bounds,old);proof=certify(bounds,multi);assert proof['all_contained'],proof
        original_fit=np.asarray(bank[name+'_slabs']).reshape(-1,2,3)
        source_matches=np.array_equal(original_fit,old)
        oe=expand(old);ne=expand(multi)
        oldvolume=float(np.prod(old[:,1]-old[:,0],axis=1).sum());newvolume=float(np.prod(multi[:,1]-multi[:,0],axis=1).sum())
        oldexpand=union_volume(oe);newexpand=union_volume(ne)
        sections={kind:section(box) for kind,box in [('old_raw',old),('multi_raw',multi),('old_expanded',oe),('multi_expanded',ne)]}
        band_sections={str(z):{kind:section(box,z) for kind,box in [('old_raw',old),('multi_raw',multi),('old_expanded',oe),('multi_expanded',ne)]} for z in (.05,.10)}
        widths=[float(a[:,1,1].max()-a[:,0,1].min()) for a in (oe,ne)]
        cube_tests={}
        for label,boxes in [('old_expanded',oe),('multi_expanded',ne)]:
            rows=[]
            for x in (-.30,-.20,-.10,0.,.10,.20,.30):
                center=np.array([x,0.,.075]);half=.025
                intersects=bool(((boxes[:,0]<=center+half+1e-10)&(boxes[:,1]>=center-half-1e-10)).all(1).any())
                rows.append(dict(center_m=center.tolist(),cube_side_m=.05,intersects=intersects))
            cube_tests[label]=rows
        result['profiles'][name]=dict(states=len(bounds),primitives_per_state=34,full_aabb_shape=list(bounds.shape),
            frozen_raw_matches_dataset=source_matches,certificate=proof,old_boxes=len(old),multi_boxes=len(multi),
            multi_interval_tiles=sum(len(t['y_intervals'])>1 for t in tiles),
            old_raw_volume_m3=oldvolume,multi_raw_volume_m3=newvolume,raw_volume_reduction_fraction=1-newvolume/oldvolume,
            old_expanded_union_volume_m3=oldexpand,multi_expanded_union_volume_m3=newexpand,
            expanded_volume_reduction_fraction=1-newexpand/oldexpand,
            old_expanded_width_m=widths[0],multi_expanded_width_m=widths[1],
            unchanged_margins=vars(Margins()),sections=sections,critical_band_endpoint_sections=band_sections,
            whole_5cm_centerline_voxel_tests=cube_tests,tiles=tiles,
            validation_scope='Only original stored state set; no transition/arc or arbitrary-state certification. General signed coverage provenance must be checked separately.',
            seconds=time.perf_counter()-started)
        arrays[name+'_multi_raw']=multi;arrays[name+'_multi_expanded']=ne
        print(name,'states',len(bounds),'boxes',len(old),'->',len(multi),'rawreduction',1-newvolume/oldvolume,'expandedreduction',1-newexpand/oldexpand,'cert',proof['all_contained'],flush=True)
    after=hashes();result['production_hashes_after']=after;result['production_unchanged']=before==after
    np.savez_compressed(OUT/'diagnostic_intervals.npz',**arrays)
    (OUT/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    plot_sections(result)
    print(OUT/'report.json',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--profiles',nargs='+',choices=['low_speed_straight','general_slow'],default=['low_speed_straight','general_slow'])
    main(p.parse_args())
