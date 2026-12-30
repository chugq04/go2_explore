"""Exact reference equivalence and repeatable CPU timings; no reduced ray budget.

Run: OPENBLAS_NUM_THREADS=1 python -m unittest tests.test_voxel_perf -v
Benchmark: OPENBLAS_NUM_THREADS=1 python tests/test_voxel_perf.py --benchmark
The frozen reference is the unmodified pre-optimization module, not a mock map.
"""
from pathlib import Path
import sys, importlib.util, unittest, json, time
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from exploration.voxel import VoxelMap
REF=Path(__file__).parent/'performance_voxel/reference_voxel.py'
spec=importlib.util.spec_from_file_location('voxel_perf_reference',REF)
ref=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ref;spec.loader.exec_module(ref)


def assert_equal(test,a,b):
    for name in ('hits','free','raw_hit_history','free_scan_counts','support_hits','height_sum'):
        np.testing.assert_array_equal(getattr(a,name),getattr(b,name),err_msg=name)
    test.assertEqual(a.current_pose,b.current_pose);test.assertEqual(a.stamp,b.stamp)
    test.assertEqual(a.revision,b.revision);test.assertEqual(a._frame_stamps,b._frame_stamps)
    def plain(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,dict):return {str(k):plain(x) for k,x in v.items()}
        if isinstance(v,(tuple,list)):return [plain(x) for x in v]
        return v
    test.assertEqual(plain(a._hit_meta),plain(b._hit_meta))


class Equivalence(unittest.TestCase):
    def pair(self,batch=256,cleanup=True):
        kw=dict(origin=(-2,-2,-.2),resolution=.05,shape=(80,80,40),ray_batch=batch,
                outlier_cleanup=cleanup,max_range=2.)
        return VoxelMap(**kw),ref.VoxelMap(**kw)

    def test_random_boundary_range_same_stamp_and_floor(self):
        rng=np.random.default_rng(812)
        for batch in (1,7,64,256,10000):
            a,b=self.pair(batch)
            for frame,stamp in enumerate((None,0.,0.,.1,1.5)):
                p=rng.uniform([-3,-3,-.5],[3,3,2.2],(330,3))
                p[:35,2]=0.
                p[35:70]=np.round(p[35:70]/.05)*.05
                p[70:74]=[[np.nan,0,0],[np.inf,0,0],[0,0,.5],[0,0,.5001]]
                p=np.r_[p,p[100:150],p[100:150]+1e-12]
                sensor=np.array([frame*.01,0,.5])
                self.assertEqual(a.update(p,sensor,base_pose=(0,0,0),stamp=stamp),
                                 b.update(p,sensor,base_pose=(0,0,0),stamp=stamp))
                assert_equal(self,a,b)

    def test_real_mid360_full_and_stride_three(self):
        from run_office import load,lidar,mid360_pattern
        m,d=load()
        for stride in (1,3):
            a,b=self.pair(256)
            for i in range(3):
                _,p=lidar(m,d,mid360_pattern(i*.1)[0][::stride])
                sensor=d.site('lidar').xpos.copy();p=p@d.site('lidar').xmat.reshape(3,3).T+sensor
                self.assertEqual(a.update(p,sensor,stamp=i*.1),b.update(p,sensor,stamp=i*.1))
                assert_equal(self,a,b)

    def test_outlier_counterevidence_and_saturation(self):
        a,b=self.pair(7)
        # Exact low-object ray intersects then subsequently traverses the hit
        # centroid from spatially distinct origins; all metadata must coincide.
        scans=[]
        for i in range(4):scans.append((np.array([[1.,0.,.08],[.4,0,0.]]),np.array([-.5-i*.04,0,.08]),i*.1))
        scans.append((np.array([[.4,0,.08],[.4,0,0.]]),np.array([-.5,0,.08]),.5))
        for i in range(5):scans.append((np.array([[1.,0.,.08],[.4,0,0.]]),np.array([-.6-i*.04,0,.08]),2.+i*.1))
        for p,s,t in scans:
            a.update(p,s,stamp=t);b.update(p,s,stamp=t);assert_equal(self,a,b)
        a.free.fill(255);b.free.fill(255);a.free_scan_counts.fill(65535);b.free_scan_counts.fill(65535)
        p,s,t=scans[-1];a.update(p,s,stamp=4.);b.update(p,s,stamp=4.);assert_equal(self,a,b)


def benchmark():
    from run_office import load,lidar,mid360_pattern
    m,d=load();s=d.site('lidar').xpos.copy()
    clouds=[]
    for i in range(8):
        _,p=lidar(m,d,mid360_pattern(i*.1)[0][::3]);clouds.append(p@d.site('lidar').xmat.reshape(3,3).T+s)
    result={}
    for label,typ in [('reference',ref.VoxelMap),('optimized',VoxelMap)]:
        runs=[]
        for repeat in range(3):
            v=typ((-10,-10,-.2),.05,(400,400,54),outlier_cleanup=True)
            for i,p in enumerate(clouds):
                t=time.perf_counter();v.update(p,s,stamp=i*.1);elapsed=time.perf_counter()-t
                if i:runs.append(elapsed*1000)
        result[label]={'median_ms':float(np.median(runs)),'p95_ms':float(np.percentile(runs,95)),
                       'samples':runs,'input_rays':[len(c) for c in clouds]}
    result['speedup']=result['reference']['median_ms']/result['optimized']['median_ms']
    out=ROOT/'tests/performance_voxel';out.mkdir(exist_ok=True)
    (out/'benchmark.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    if '--benchmark' in sys.argv:benchmark()
    else:unittest.main()
