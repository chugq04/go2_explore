"""Opt-in measured straight cruise envelope. No environment geometry is loaded."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .body_envelope import BodyEnvelope, Margins


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array,dtype='<f8').tobytes()).hexdigest()


class CruiseEnvelope(BodyEnvelope):
    """A separately fitted empirical superset, never a speed override of slow."""
    def __init__(self,profile='general_cruise'):
        root=Path(__file__).resolve().parents[1]
        files={'general_cruise':'cruise_tiles.json','general_fast':'fast_tiles.json'}
        record=json.loads(Path(__file__).with_name(files[profile]).read_text())
        self.profile=profile
        self.margins=Margins()
        if (record.get('profile')!=self.profile or record.get('validated') is not True
                or not record.get('holdout_aabbs') or record['margins']!=vars(self.margins)):
            raise ValueError('Missing or invalid independent cruise qualification')
        for name in ('locomotion.py','robot/go2.xml','robot/sensors.xml','locomotion_assets/go2_cts_150k.npz'):
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=record['source_sha256'][name]:
                raise ValueError('Cruise source changed; reprofile before use: '+name)
        legacy=BodyEnvelope('general_slow')
        self.raw=np.asarray(record['raw'],float).reshape(-1,2,3)
        if (not np.isfinite(self.raw).all() or (self.raw[:,0]>=self.raw[:,1]).any()
                or _digest(self.raw)!=record['raw_sha256']
                or _digest(legacy.raw)!=record['base_general_slow_raw_sha256']):
            raise ValueError('Invalid cruise geometry')
        radius=np.linalg.norm(np.maximum(abs(self.raw[:,0,:2]),abs(self.raw[:,1,:2])),axis=1)
        m=self.margins
        xy=m.tracking_xy+m.localization_xy+m.model_sampling_xy+2*radius*np.sin(m.yaw_radians/2)
        pad=np.column_stack((xy,xy,np.full(len(xy),m.vertical)))
        self.primitives=np.stack((self.raw[:,0]-pad,self.raw[:,1]+pad),axis=1)
        if _digest(self.primitives)!=record['expanded_sha256']:
            raise ValueError('Cruise uncertainty expansion differs from calibration')
        if profile=='general_fast':legacy=CruiseEnvelope()
        for lo,hi in legacy.primitives:
            if not np.any((self.primitives[:,0]<=lo+1e-12).all(1)&(self.primitives[:,1]>=hi-1e-12).all(1)):
                raise ValueError('Cruise envelope must preserve the complete expanded slow envelope')
        self.raw.setflags(write=False);self.primitives.setflags(write=False)
