"""Final map diagnostic of the horizontal screen used to propose return paths."""
import sys
import numpy as np
from pathlib import Path
from scipy import ndimage as ndi
from PIL import Image,ImageDraw
from preview_visual_route import load,OUT

def draw(folder):
    e=load(folder)
    m=e.map
    z=m.origin[2]+(np.arange(m.shape[2])+.5)*m.resolution
    band=(z>.06)&(z<.32)
    free=m.free[:,:,band].all(axis=2)|e.start_region.free[:,:,band].all(axis=2)
    clear=ndi.distance_transform_edt(free & ~e.grid['obstacle'])*m.resolution
    arr=np.zeros((*clear.shape,3),np.uint8)
    for c,color in [(~free,[105,105,105]),(free,[210,210,210]),(clear>=min(m.half_extents),[128,195,175]),
                    (clear>m.radius+.025,[58,146,135]),(e.grid['obstacle'],[195,66,51])]:
        arr[c]=color
    lo=np.maximum(0,np.argwhere(e.task()).min(axis=0)-5)
    hi=np.minimum(m.shape[:2],np.argwhere(e.task()).max(axis=0)+6)
    im=Image.fromarray(arr[lo[0]:hi[0],lo[1]:hi[1]].transpose(1,0,2)[::-1]).resize(tuple(4*(hi-lo)),0)
    def px(xy):
        i,j=m.world_to_grid(xy[:2])
        return (int(i-lo[0])*4+2,int(hi[1]-1-j)*4+2)
    d=ImageDraw.Draw(im)
    d.line([px(p[1:3]) for p in e.history],fill='blue',width=2)
    for p,color in [(e.start,'yellow'),(e.pose,'white')]:
        i,j=px(p)
        d.ellipse((i-6,j-6,i+6,j+6),fill=color)
    im.save(OUT/'route'/(folder.name+'_corridors.png'))

if __name__=='__main__':
    for name in sys.argv[1:]:
        draw(Path(name))
