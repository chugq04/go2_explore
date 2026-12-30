"""Build the static MJCF office. Coordinates and full furniture dimensions are metres."""
from pathlib import Path
from xml.etree import ElementTree as ET
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent
TEX = ROOT / 'textures'
X, Y, HEIGHT = 5.1, 4.4, 3.10       # room half-length, half-width, ceiling
BANKS = (1.72, -1.72)
LEFT, PITCH, N = -3.24, 1.44, 4
WIDTH, TOP = 1.40, 0.75
# row, side (-1 south), workstation, chair type, offset out from screen, yaw offset in degrees
SEATS = [
    (0, -1, 1, 'task', .86, -12),
    (0, -1, 3, 'lime', .76, 12),
]
MONITORS = {(0,-1,1), (0,-1,2), (0,-1,3), (0,1,2), (1,1,1), (1,1,2), (1,-1,0), (1,-1,1)}
PALETTE = {
    'wall':'eeede8', 'trim':'474948', 'porcelain':'f8f8f4', 'edge':'cdd0c9', 'drawer':'e8eae6',
    'seam':'a7aba3', 'panel':'97b93b', 'green':'a7c443', 'lime':'aac747', 'marker':'296494',
    'onyx':'191c1e', 'ink':'2a3033', 'screen':'101922', 'glass':'1e2933', 'glass2':'29383e',
    'frame':'384042', 'alum':'adbac0', 'steel':'737b7e', 'ivory':'deddd0', 'toe':'767976',
    'birch':'eadbc1', 'orange':'f0a03b', 'pale':'d1d4cb', 'pine':'c18f5a', 'charcoal':'51595b',
    'silver':'d9dcd4', 'slate':'5a6666', 'shadow':'364349', 'power':'65d8c5', 'cream':'faf4df',
}


def fmt(a):
    if isinstance(a, str): return a
    if isinstance(a, (int, float)): return f'{a:.7g}'
    return ' '.join(f'{v:.7g}' for v in a)


def node(parent, tag, **kw):
    return ET.SubElement(parent, tag, {k: fmt(v) for k,v in kw.items() if v is not None})


def body(parent, name, x, y, yaw=0, z=0):
    a = math.radians(yaw)/2
    return node(parent, 'body', name=name, pos=(x,y,z), quat=(math.cos(a),0,0,math.sin(a)) if yaw else None)


def shape(p, kind, size, mat, solid=True, name=None, **kw):
    # Group 1 adds flush trim, drawer faces, etc. to sensor returns without duplicate contacts.
    if not solid: kw.update(contype=0, conaffinity=0, group=1)
    return node(p,'geom',name=name, type=kind, material='of_'+mat, size=size, **kw)


def box(p, pos, dims, mat, solid=True, name=None, **kw):
    return shape(p,'box',tuple(d/2 for d in dims),mat,solid,name,pos=pos,**kw)


def rod(p, a, b, r, mat, solid=True, kind='capsule'):
    return shape(p,kind,(r,),mat,solid,fromto=(*a,*b))


def cam(world, name, pos, look, fovy):
    z = np.subtract(pos,look); z /= np.linalg.norm(z)
    x = np.cross((0,0,1),z)
    x = x / np.linalg.norm(x) if np.linalg.norm(x) else np.array([1,0,0])
    node(world,'camera', name=name, pos=pos, xyaxes=(*x,*np.cross(z,x)), fovy=fovy)


def assets(root):
    a = node(root,'asset')
    node(a,'texture',type='skybox',builtin='flat',rgb1=(.84,.85,.85),rgb2=(.84,.85,.85),width=32,height=192)
    for name, color in PALETTE.items():
        rgb = tuple(c/255 for c in bytes.fromhex(color))
        gloss = .44 if name in ('alum','steel','screen','glass','glass2') else .10
        node(a,'material',name='of_'+name, rgba=(*rgb,1), specular=gloss,shininess=.36)
    node(a,'texture',name='of_active',type='2d',file='textures/active.png')
    node(a,'material',name='of_active',texture='of_active',emission=.35,specular=.08)
    for name,scale in [('tile',(1,1)),('oak',(1.6,1.5)), ('web',(8,8)),('fabric',(7,7))]:
        node(a,'texture',name='of_'+name,type='2d',file='textures/'+name+'.png')
        node(a,'material',name='of_'+name,texture='of_'+name,texrepeat=scale,
             texuniform='false' if name=='tile' else 'true',specular=.14 if name=='tile' else .06,shininess=.24)


def shell(w):
    # One seamless physics floor: the grout lines are baked into the texture, not raised edges.
    box(w,(0,0,-.04),(2*X,2*Y,.08),'tile',True,'floor',friction=(.9,.005,.0001))
    box(w,(0,0,HEIGHT+.05),(2*X,2*Y,.10),'wall',True,'ceiling',group=4)
    for s,side,end in [(-1,'south','west'),(1,'north','east')]:
        box(w,(0,s*(Y+.06),HEIGHT/2),(2*X+.24,.12,HEIGHT),'wall',True,'wall_'+side)
        box(w,(s*(X+.06),0,HEIGHT/2),(.12,2*Y,HEIGHT),'wall',True,'wall_'+end)
        box(w,(0,s*(Y-.009),.046),(2*X,.018,.092),'trim')
        box(w,(s*(X-.009),0,.046),(.018,2*Y,.092),'trim')
    # North blackout panel, west windows and a dark glazed entrance on the east wall.
    for name,x,y,yaw,width,bottom,h,panes in [
        ('north_glass',.51,Y,0,2.04,.10,2.53,1),('west_glass',-X,.20,90,5.8,.86,1.83,4),
        ('entrance',X,-2.63,-90,2.04,.015,2.76,2)]:
        g=body(w,name,x,y,yaw)
        box(g,(0,-.038,bottom+h/2),(width,.076,h),'onyx')
        for i in range(panes):
            u = (i+.5)*width/panes-width/2
            box(g,(u,-.078,bottom+h/2),(width/panes-.066,.009,h-.10),'glass' if not i%2 else 'glass2',False)
        if name=='entrance':
            box(g,(0,-.094,2.22),(width,.032,.063),'onyx',False)
            for s in (-1,1):
                rod(g,(s*.076,-.17,.78),(s*.076,-.17,1.33),.014,'alum')
                for z in (.85,1.26): rod(g,(s*.076,-.08,z),(s*.076,-.17,z),.012,'steel',False)
            box(g,(0,-.11,.013),(width,.065,.026),'steel')
    # Small wall fixtures and painted conduit visible in the source frames.
    for x in (1.98,2.35):
        box(w,(x,Y-.022,1.56),(.19,.044,.14),'silver',False)
        box(w,(x,Y-.046,1.57),(.14,.008,.072),'slate',False)
    for z in (1.14,1.28): rod(w,(-1.62,Y-.025,z),(-.52,Y-.025,z),.009,'steel',False)
    for x in (-4.76,3.02): rod(w,(x,Y-.04,.05),(x,Y-.04,HEIGHT),.033,'ink')
    box(w,(X-.025,-.5,1.4),(.05,.30,.15),'silver',False)
    box(w,(X-.052,-.5,1.4),(.008,.23,.09),'slate',False)


def cupboard(w, name, x, y, yaw, width=.96, h=1.94, oak=False):
    p=body(w,name,x,y,yaw)
    d=.46; finish='oak' if oak else 'ivory'
    box(p,(0,0,.044),(width-.05,d-.05,.088),'toe')
    box(p,(0,0,(h+.08)/2),(width,d,h-.08),finish,True,name+'_carcass')
    y0=-d/2
    if oak:
        # Recessed upper shelf with pale back panel, a centre stile and two shelves.
        box(p,(0,y0-.003,h*.683),(width-.074,.01,.59*h),'seam',False)
        for j in (0,.30,.60): box(p,(0,y0-.026,h*(.38+j)),(width,.058,.029),'silver',False)
        for j in (-1,0,1): box(p,(j*(width/2-.018),y0-.025,.68*h),(.032,.06,.6*h),'silver',False)
        box(p,(-.235,y0-.042,.44*h),(.25,.045,.105*h),'birch',False)
    dh = (.38*h-.09 if oak else h-.095)
    for s in (-1,1):
        box(p,(s*width*.25,y0-.012,.086+dh/2),(width/2-.009,.024,dh),finish,False)
        z=.086+dh*(.78 if oak else .49)
        rod(p,(s*.046,y0-.053,z-.065),(s*.046,y0-.053,z+.065),.008,'alum',False)
        for dz in (-.065,.065): rod(p,(s*.046,y0-.024,z+dz),(s*.046,y0-.053,z+dz),.008,'alum',False)


def storage(w):
    for i,x in enumerate((-3.48,-2.49)):
        cupboard(w,'north_locker_'+str(i),x,Y-.25,0,.985)
    cupboard(w,'north_short',-1.36,Y-.25,0,.60,1.64)
    cupboard(w,'north_shelf',3.77,Y-.25,0,1.02,2.04,True)
    for i,y in enumerate((1.03,2.01,2.99)):
        cupboard(w,'east_locker_'+str(i),X-.25,y,-90,.97,1.86,i==2)
    cupboard(w,'south_shelf',3.80,-Y+.25,180,1.06,2.08,True)
    cupboard(w,'south_tall',2.76,-Y+.25,180,.98,2.08)
    # Wood side bench opposite the entrance aisle, clear underneath except at the ends.
    p=body(w,'side_bench',-.58,-Y+.296,180)
    box(p,(0,0,.766),(2.18,.58,.040),'oak')
    for s in (-1,1): box(p,(s*1.05,0,.373),(.04,.55,.746),'oak')
    box(p,(0,.247,.53),(2.06,.034,.4),'oak')
    box(p,(-.68,-.023,.791),(.66,.34,.009),'ink',False)


def desk(w, row, y):
    p=body(w,'desk_'+str(row),LEFT,y)
    length=PITCH*N
    box(p,(length/2,0,TOP-.018),(length,WIDTH,.036),'porcelain',True,'desktop_'+str(row))
    box(p,(length/2,0,TOP-.051),(length-.04,.15,.066),'edge')
    for i in range(N+1):
        x=max(.032,min(i*PITCH,length-.032))
        for s in (-1,1):
            box(p,(x,s*.611,.356),(.051,.056,.712),'drawer')
            box(p,(x,s*.611,.013),(.055,.059,.026),'toe',False)
        box(p,(x,0,.686),(.05,1.27,.056),'edge')
    for i in range(N):
        x=(i+.5)*PITCH
        # Separate lime acoustic panels, inset silver name rail and two white clips.
        box(p,(x,0,.995),(PITCH-.055,.032,.453),'panel')
        for s in (-1,1):
            box(p,(x+s*.494,0,.782),(.045,.108,.064),'porcelain',False)
            box(p,(x,s*.019,1.137),(.91,.009,.02),'silver',False)
            box(p,(x+.376,s*.025,1.123),(.129,.005,.069),'porcelain',False)
            box(p,(x+.385,s*.029,1.127),(.084,.003,.009),'steel',False)
            box(p,(x,s*.049,.775),(.38,.028,.05),'porcelain',False)
            if i==0: box(p,(x-.583,s*.018,1.04),(.015,.007,.36),'marker',False)
            station=body(p,'station_%d_%d_%s'%(row,i,'s' if s<0 else 'n'),x,0,180 if s>0 else 0)
            # Each pedestal is solid but the knee space between it and the next leg is open.
            drawer=body(station,'pedestal_%d_%d_%d'%(row,i,s),-.456,-.393)
            box(drawer,(0,0,.035),(.352,.476,.07),'toe')
            box(drawer,(0,0,.34),(.398,.516,.564),'drawer')
            for z,h in [(.212,.29),(.429,.13),(.557,.118)]:
                box(drawer,(0,-.266,z),(.389,.018,h),'porcelain',False)
                box(drawer,(.105,-.278,z+h/2-.022),(.085,.009,.012),'trim',False)
            if (row,s,i) in MONITORS:
                m=body(station,'display_%d_%d_%d'%(row,i,s),.111,-.227,(-6,4,2,-4)[i])
                box(m,(0,0,.762),(.303,.174,.023),'ink')
                box(m,(0,.033,.873),(.057,.048,.202),'ink')
                box(m,(0,0,1.073),(.579,.035,.345),'onyx')
                lit = row==1 and s==-1 and i==1
                box(m,(0,-.019,1.077),(.558,.313,.004),'active' if lit else 'screen',False,
                    quat=(.7071068,.7071068,0,0))
                box(m,(.249,-.019,.912),(.01,.003,.003),'power',False)
                box(m,(0,.027,1.062),(.286,.028,.171),'ink',False)
                box(station,(.098,-.5,.761),(.394,.126,.022),'ink')
                shape(station,'ellipsoid',(.035,.05,.021),'onyx',False,pos=(.413,-.511,.768))


def chair(w,name,x,y,yaw,design):
    # Local +Y points towards the desk. Individual runners, legs and casters are obstacles.
    p=body(w,name,x,y,yaw)
    task=design=='task'; orange=design=='orange'
    frame='ink' if task else ('alum' if orange else ('charcoal' if design=='pale' else 'onyx'))
    seat='ink' if task else design
    box(p,(0,0,.439),(.452,.414,.060 if not orange else .035),seat,True,name+'_seat')
    if not orange: shape(p,'ellipsoid',(.233,.214,.033),seat,False,pos=(0,.008,.452))
    if task:
        rod(p,(0,0,.072),(0,0,.41),.027,'steel',True,'cylinder')
        rod(p,(0,0,.10),(0,0,.26),.041,'onyx',True,'cylinder')
        for a in np.arange(5)*2*math.pi/5:
            u,v=.273*math.cos(a),.273*math.sin(a)
            rod(p,(0,0,.132),(u,v,.072),.019,'ink')
            rod(p,(u,v,.038),(u,v,.068),.013,'onyx',False)
            rod(p,(u-.017,v,.032),(u+.017,v,.032),.032,'onyx',True,'cylinder')
        rod(p,(0,-.076,.397),(0,-.251,.566),.034,frame)
        rod(p,(0,-.251,.564),(0,-.279,.825),.022,frame)
        rod(p,(0,-.282,.817),(0,-.302,1.026),.022,frame)
        for s in (-1,1): rod(p,(0,-.28,.675),(s*.187,-.259,.797),.014,frame,False)
        rod(p,(-.101,-.288,1.024),(.101,-.288,1.024),.059,'ink')
        shape(p,'ellipsoid',(.14,.025,.048),'web',False,pos=(0,-.251,1.029))
    elif orange:
        for sx in (-1,1):
            for sy in (-1,1): rod(p,(sx*.214,sy*.208,.012),(sx*.176,sy*.151,.427),.012,'alum')
    else:
        for s in (-1,1):
            rod(p,(s*.219,-.222,.014),(s*.219,.18,.014),.014,frame)
            rod(p,(s*.219,.18,.014),(s*.219,.173,.435),.014,frame)
            rod(p,(s*.219,.173,.433),(s*.219,-.19,.447),.015,frame)
        rod(p,(-.219,-.222,.014),(.219,-.222,.014),.014,frame)
    back='cream' if orange else ('web' if task else 'fabric')
    high=.943 if task else .853
    box(p,(0,-.227,(.485+high)/2),(.424,.034,high-.485),back,True,quat=(.99789,.06495,0,0))
    if orange:
        for s in (-1,1): rod(p,(s*.168,-.178,.431),(s*.174,-.214,.557),.014,'cream')
        rod(p,(-.194,-.251,high),(.194,-.251,high),.018,'cream',False)
    else:
        for s in (-1,1):
            rod(p,(s*.207,-.193,.436),(s*.207,-.258,high),.016,frame)
            rod(p,(s*.224,-.047,.411),(s*.268,-.045,.627),.014,frame)
            rod(p,(s*.268,-.17,.632),(s*.268,.119,.632),.019,frame)
        rod(p,(-.207,-.258,high),(.207,-.258,high),.017,frame)
        for z in (.52,.55,.58): rod(p,(-.208,-.234,z),(.208,-.234,z),.009,frame,False)


def textures():
    TEX.mkdir(exist_ok=True)
    rng=np.random.default_rng(297)
    app=Image.new('RGB',(640,360),'#191c22'); ui=ImageDraw.Draw(app)
    ui.rectangle((0,0,139,359),fill='#232832'); ui.rectangle((0,0,639,16),fill='#452943')
    ui.rectangle((0,17,21,359),fill='#25212d')
    for j in range(12):
        v=25+j*21
        ui.ellipse((5,v,15,v+10),fill=('#7183cf','#c6839b','#a2b280','#a8c0cf')[j%4])
        ui.rectangle((35,v+2,73+(j*19)%58,v+5),fill='#757b88')
    ui.rectangle((317,152,449,160),fill='#b1b5bd')
    ui.rectangle((239,182,523,212),fill='#30313b'); ui.rectangle((253,195,338,198),fill='#9996a4')
    ui.rectangle((0,353,639,359),fill='#433557'); app.save(TEX/'active.png')
    def save(name,a): Image.fromarray(np.clip(a,0,255).astype('uint8')).save(TEX/(name+'.png'))
    # Composite stone flecks at several scales. Tile seams follow a 0.6 m square grid.
    h,w=1760,2040
    src=rng.normal(0,12,(h,w)).astype('float32')
    src+=rng.normal(0,9,(h//2,w//2)).repeat(2,0).repeat(2,1)
    src+=rng.choice([-32,0,25],(h,w),p=(.095,.83,.075))
    src[::120]-=54; src[:,::120]-=54
    src[1::120]-=19; src[:,1::120]-=19
    # Soft static contact shading, with the origin at the centre of the room.
    shade=Image.new('L',(w,h)); painter=ImageDraw.Draw(shade)
    def patch(x,y,dx,dy,tone):
        u,v=(x+X)*200,(Y-y)*200
        painter.rectangle((u-dx*100,v-dy*100,u+dx*100,v+dy*100),fill=tone)
    painter.rectangle((0,0,w-1,h-1),outline=72,width=13)
    for y in BANKS:
        patch(LEFT+N*PITCH/2,y,N*PITCH,WIDTH,62)
        for j in range(N):
            for s in (-1,1): patch(LEFT+(j+.5)*PITCH+s*.456,y+s*.393,.42,.54,121)
    for row,s,i,kind,offset,angle in SEATS:
        patch(LEFT+(i+.5)*PITCH-s*.105,BANKS[row]+s*offset,.47,.45,72)
    for x,y,dx,dy in [(-2.99,Y-.24,2,.5),(-1.36,Y-.24,.62,.5),(3.77,Y-.24,1.04,.5),
                      (X-.24,2.01,.5,2.98),(3.26,.24-Y,2.1,.5),(-.58,.29-Y,2.2,.59)]: patch(x,y,dx,dy,112)
    src-=.67*np.asarray(shade.filter(ImageFilter.GaussianBlur(37)))+.33*np.asarray(shade.filter(ImageFilter.GaussianBlur(9)))
    save('tile',src[:,:,None]+[163,165,161])
    grain=rng.normal(0,3,(384,384))+rng.normal(0,5,(384,1))
    save('oak',grain[:,:,None]+[207,151,100])
    i,j=np.indices((96,96)); mesh=(i%4==0).astype(float)*20+(j%4==0)*12
    for name,c in [('web',[39,44,45]),('fabric',[158,162,154])]: save(name,c+mesh[:,:,None])


def build():
    textures()
    root=ET.Element('mujoco',model='Office')
    node(root,'statistic',center=(0,0,.57),extent=10.4)
    v=node(root,'visual'); node(v,'global',azimuth=90,elevation=-65,offwidth=1920,offheight=1080)
    # Take depth at pixel centres. A multisampled OpenGL depth buffer can resolve
    # to an off-centre subpixel; enable MSAA only for illustrative RGB previews.
    node(v,'quality',shadowsize=4096,offsamples=0)
    node(v,'map',znear=.003,zfar=4,shadowscale=1.1,shadowclip=1.2)
    node(v,'headlight',ambient=(.53,.53,.53),diffuse=(.235,.235,.235),specular=(.09,.09,.09))
    assets(root); w=node(root,'worldbody')
    node(w,'light',pos=(-1,-1,3),dir=(.31,.21,-1),directional='true',castshadow='true',diffuse=(.339,.33,.319),specular=(.11,.11,.11))
    node(w,'light',pos=(1,2,3),dir=(-.39,-.55,-1),directional='true',castshadow='false',diffuse=(.123,.13,.15),specular=(.09,.09,.09))
    cam(w,'desks',(-2.82,-2.04,1.58),(-.95,1.72,.465),43)
    cam(w,'entrance_aisle',(-2.64,-3.69,1.47),(3.36,-1.168,.37),35.5)
    cam(w,'overhead',(0.,0.,15.30),(0.,0.,0.),43)
    cam(w,'wide',(-4.85,-4.11,2.72),(.24,.13,.76),60)
    cam(w,'go2_start',(-4.92,-3.95,.91),(-3.56,-3.22,.32),43)
    shell(w); storage(w)
    for i,y in enumerate(BANKS): desk(w,i,y)
    for j,(row,s,i,kind,offset,angle) in enumerate(SEATS):
        chair(w,'chair_%02d'%j,LEFT+(i+.5)*PITCH-s*.105,BANKS[row]+s*offset,angle+(180 if s>0 else 0),kind)
    chair(w,'guest_door',4.64,-3.43,-84,'orange')
    chair(w,'guest_east',4.65,-.33,-94,'pale')
    chair(w,'guest_east_2',4.65,.28,-88,'pale')
    # Python 3.8 in the existing training environment has no ET.indent.
    from xml.dom.minidom import parseString
    xml=parseString(ET.tostring(root)).toprettyxml(indent='  ')
    (ROOT/'office.xml').write_text(xml,encoding='utf-8')


if __name__=='__main__': build()
