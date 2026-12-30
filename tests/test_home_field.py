import math,unittest
import numpy as np
from scipy import ndimage as ndi
from exploration.home_field import HomeField,pivot_safe
from tests.test_corridor_sweeps import make
from exploration.sweep import choose_portal

class HomeFieldTests(unittest.TestCase):
    def test_wall_changes_detour_not_evidence(self):
        e=make();m=e.map;ob=e.grid['obstacle'];support=e.grid['supported']
        def estimate():return HomeField(e,ndi.distance_transform_edt(~ob)*m.resolution,support).estimate([2.,0.])
        direct=estimate();ob[98:102,45:115]=True
        self.assertGreater(estimate(),direct+1.);self.assertEqual(m.hits.sum(),0)
    def test_forward_endpoint_not_enough(self):
        e=make();e.valid=lambda p,q:abs(q[2]-p[2])<.4
        self.assertFalse(pivot_safe(e,(1.,0.,0.)))
        e.valid=lambda p,q:q[2]>=p[2]
        self.assertTrue(pivot_safe(e,(1.,0.,0.)))
    def test_wide_roof_full_crossing(self):
        e=make();e.map.hits[85:105,68:92,19]=3;e.grid=e.map.query_2d();e.cfg['global_home_field']=True
        e.pose=np.array([-3.,0.,0.]);e.history=[[1.,-3.,0.,0.]]
        result=choose_portal(e,np.full(e.map.shape[:2],3.))
        self.assertIsNotNone(result);path,_,info=result
        self.assertEqual(info['search_space'],'through_portal')
        self.assertTrue(all(e.valid(a,b) for a,b in zip(path,path[1:])))
        self.assertEqual(path[-1],info['portal']['exit'])
