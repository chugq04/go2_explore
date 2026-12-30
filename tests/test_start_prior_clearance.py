"""Truth-only evaluation of the declared initialization patch, never planner input.

The configured 0.8m x 0.7m cylinder is an operator/given prior, not inferred from
these tests at runtime. This test fails if furniture intrudes into that declared
patch in the current office. Floor support is checked separately. Original files
are read only; the phantom evaluation geometry exists only in a temporary model.
"""
from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mujoco as mj
import numpy as np


def main():
    paths=['scene.xml','office.xml','robot/go2.xml','robot/sensors.xml']
    before={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in paths}
    assets={p.relative_to(ROOT).as_posix():p.read_bytes() for directory in ['robot','textures']
            for p in (ROOT/directory).rglob('*') if p.is_file()}
    assets.update({name:(ROOT/name).read_bytes() for name in ['scene.xml','office.xml']})
    xml='''<mujoco><include file="scene.xml"/><worldbody>
      <geom name="evaluated_start_patch" type="cylinder" pos="-3.72 -3.32 .35"
            size=".8 .35" contype="0" conaffinity="0" group="5"/>
    </worldbody></mujoco>'''
    m=mj.MjModel.from_xml_string(xml,assets=assets);d=mj.MjData(m)
    mj.mj_resetDataKeyframe(m,d,m.key('home').id);mj.mj_forward(m,d)
    patch=m.geom('evaluated_start_patch').id;floor=m.geom('floor').id
    ids=np.flatnonzero((m.geom_group==0)&(m.geom_contype!=0))
    values=[];native=[]
    for i in ids:
        if i==floor:continue
        native.append(float(mj.mj_geomDistance(m,d,patch,int(i),2.,None)))
        # 3.2.3's convex distance query produced negative values for a clearly
        # separated large box/cylinder (independent minimal reproduction). Use
        # an analytic lower bound against each enclosing WORLD AABB instead.
        R=d.geom_xmat[i].reshape(3,3)
        centre=d.geom_xpos[i]+R@m.geom_aabb[i,:3]
        half=abs(R)@m.geom_aabb[i,3:]
        lo,hi=centre-half,centre+half
        delta=np.maximum(0.,np.maximum(lo[:2]-[-3.72,-3.32],[-3.72,-3.32]-hi[:2]))
        horizontal=max(0.,float(np.linalg.norm(delta))-.8)
        vertical=max(0.,float(lo[2]-.7),float(-hi[2]))
        dist=float(np.hypot(horizontal,vertical))
        values.append((dist,m.geom(int(i)).name,m.body(int(m.geom_bodyid[i])).name))
    smallest=min(values)
    assert smallest[0]>.025,smallest
    assert m.geom_type[floor]==mj.mjtGeom.mjGEOM_BOX
    assert np.isclose(d.geom_xpos[floor,2]+m.geom_size[floor,2],0)
    assert before=={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in paths}
    result=dict(prior_center_xy=[-3.72,-3.32],radius_m=.8,height_m=.7,
                min_obstacle_distance_m=smallest[0],closest_geom=smallest[1],closest_body=smallest[2],
                horizontal_ground_support=True,scene_unchanged=True,
                distance_definition='analytic cylinder to conservative world-AABB lower bound',
                native_query_minimum_diagnostic=min(native),
                purpose='offline evaluation of a declared prior; NOT live planner furniture input')
    out=ROOT/'tests/start_prior_results';out.mkdir(exist_ok=True)
    (out/'clearance.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':main()
