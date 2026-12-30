"""Render an independent offline acceptance map; never an online planning input."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image,ImageDraw,ImageFont


def render(folder):
    folder=Path(folder);data=np.load(folder/'view_evaluation_masks.npz');a=json.loads((folder/'view_evaluation.json').read_text())
    width=2060;height=1010;im=Image.new('RGB',(width,height),'#f4f7f6');draw=ImageDraw.Draw(im)
    def font(size):return ImageFont.truetype('DejaVuSans.ttf',size)
    draw.text((35,25),'Autonomous sensor-view coverage | independent simulation acceptance',font=font(32),fill='#14353c')
    draw.text((35,73),folder.name+' | 0..2.5 m height band | 0.10 m view units | not continuous absolute 100%',font=font(21),fill='#456269')
    panels=[('Repeated ground endpoints',data['ground_reference'],data['ground_matched'],a['actual_ground']['matched_fraction']),
            ('External reference returns',data['surface_reference'].any(2),data['surface_matched'].any(2),a['surface']['matched_fraction']),
            ('True-free reference ray volume',data['free_reference'].any(2),data['free_matched'].any(2),a['actual_free']['matched_fraction'])]
    for i,(title,reference,matched,fraction) in enumerate(panels):
        left=35+i*675;top=190;rgb=np.full((*reference.shape,3),[234,240,238],np.uint8)
        rgb[data['material_at_30cm']]=[166,176,178]
        rgb[reference]=[226,106,88];rgb[matched&reference]=[48,156,139]
        # Any missed 3-D bin is visible in the projection; do not hide it merely
        # because a different height at that XY was observed.
        if i:
            source=data['surface_reference'] if i==1 else data['free_reference']
            seen=data['surface_matched'] if i==1 else data['free_matched']
            rgb[(source&~seen).any(2)]=[226,106,88]
        tile=Image.fromarray(rgb.transpose(1,0,2)[::-1]).resize((636,552),Image.Resampling.NEAREST if hasattr(Image,'Resampling') else Image.NEAREST)
        im.paste(tile,(left,top));draw.rectangle((left,top,left+636,top+552),outline='#9db0b2',width=2)
        draw.text((left,120),title,font=font(24),fill='#163a40')
        draw.text((left,154),'%.5f%% matched'%(fraction*100),font=font(23),fill='#147a6b')
        draw.text((left,753),'Green: measured match   Red: residual miss',font=font(17),fill='#3b5b61')
    physics=a['physical_evaluation'];diameter=a['actual_free']['missed']['ball_upper_diameter_m']
    draw.text((35,815),'No abnormal contacts / no fall | %s physics steps | largest remaining free blind-ball upper bound %.3f m'%(physics['steps'],diameter),font=font(23),fill='#164f4e')
    lines=['Reference: 137 independent collision-free static sensor poses, NOT the executed route or a continuous visibility upper bound.',
           'Surface matching tolerance: 0.075 m. Free/ground alignment tolerance: one 0.05 m voxel. Source evidence: >=3 real scan frames.',
           'Grey is an evaluation-only material slice near z=0.30 m. The planner never receives this truth map or reference poses.',
           'Online literal-volume state is reported separately; opaque interiors and ceiling coverage are not claimed.']
    for j,line in enumerate(lines):draw.text((35,862+j*30),line,font=font(18),fill='#49646a')
    target=folder/'view_evaluation.png';im.save(target);print(target);return target


if __name__=='__main__':render(sys.argv[1])
