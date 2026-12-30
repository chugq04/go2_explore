"""True MuJoCo first-hit pinhole tests; no renderer, ROS, or external assets."""
from pathlib import Path
import sys,time,unittest,socket
import numpy as np
import mujoco as mj
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mapping.camera_sensor import CameraSensor,camera_intrinsics,sampled_rays,base_optical_transform,encode_frame,decode_frame
from mapping.packets import unpack


def scene(obstacle='',robot='',camera=''):
    xml='''<mujoco><worldbody><body name="base_link"><camera name="realsense" resolution="640 480" sensorsize="6.4 4.8" focalpixel="600 600" principalpixel="0 0" %s/>%s</body>%s</worldbody></mujoco>'''%(camera,robot,obstacle)
    m=mj.MjModel.from_xml_string(xml);d=mj.MjData(m);mj.mj_forward(m,d);return m,d


class CameraTests(unittest.TestCase):
    def test_optical_minus_z_first_surface(self):
        m,d=scene('<geom type="box" pos="0 0 -2" size="2 2 .1"/>')
        sensor=CameraSensor(m,d,columns=1,rows=1);T,p=sensor.sample()
        np.testing.assert_allclose(p,[[0,0,1.9]],atol=1e-6)
        np.testing.assert_allclose(T[:3,:3],np.diag([1,-1,-1]))
        self.assertEqual(p.dtype,np.dtype('<f4'))

    def test_pixel_right_and_down_signs(self):
        m,d=scene('<geom type="box" pos="0 0 -2" size="3 3 .1"/>')
        T,p=CameraSensor(m,d,columns=3,rows=3).sample()
        self.assertLess(p[0,0],0);self.assertLess(p[0,1],0)
        self.assertGreater(p[-1,0],0);self.assertGreater(p[-1,1],0)
        world=p@T[:3,:3].T
        self.assertGreater(world[0,1],0);self.assertLess(world[-1,1],0)
        np.testing.assert_allclose(world[:,2],-1.9,atol=1e-6)

    def test_robot_first_hit_does_not_see_wall_behind(self):
        m,d=scene('<geom type="box" pos="0 0 -2" size="2 2 .1"/>',
                  '<body name="robot_occluder"><geom group="3" type="box" pos="0 0 -1" size=".2 .2 .1"/></body>')
        _,p=CameraSensor(m,d,columns=1,rows=1).sample()
        self.assertEqual(p.shape,(0,3))

    def test_camera_inside_robot_solid_does_not_see_outside(self):
        m,d=scene('<geom type="box" pos="0 0 -2" size="2 2 .1"/>',
                  '<geom type="box" size=".1 .1 .1" group="2"/>')
        self.assertEqual(CameraSensor(m,d,columns=1,rows=1).sample()[1].shape,(0,3))

    def test_positive_robot_lens_hit_is_not_nudged_away(self):
        m,d=scene('<geom type="box" pos="0 0 -2" size="2 2 .1"/>',
                  '<geom type="box" pos="0 0 -.01" size=".1 .1 .005" group="2"/>')
        self.assertEqual(CameraSensor(m,d,columns=1,rows=1).sample()[1].shape,(0,3))

    def test_near_hit_is_not_skipped_to_find_far_wall(self):
        m,d=scene('<geom type="box" pos="0 0 -.1" size=".1 .1 .01"/><geom type="box" pos="0 0 -2" size="2 2 .1"/>')
        self.assertEqual(CameraSensor(m,d,columns=1,rows=1).sample()[1].shape,(0,3))

    def test_far_and_no_hit_produce_no_endpoint(self):
        for geometry in ('','<geom type="box" pos="0 0 -6" size="2 2 .1"/>'):
            m,d=scene(geometry)
            self.assertEqual(CameraSensor(m,d,columns=1,rows=1).sample()[1].shape,(0,3))

    def test_first_hit_wins(self):
        m,d=scene('<geom type="box" pos="0 0 -2" size="2 2 .1"/><geom type="box" pos="0 0 -3" size="2 2 .1"/>')
        self.assertAlmostEqual(float(CameraSensor(m,d,columns=1,rows=1).sample()[1][0,2]),1.9,places=5)

    def test_dynamic_rig_transform_is_not_world_pose(self):
        m,d=scene(camera='pos=".1 .2 .3"')
        T=base_optical_transform(m,d)
        m.body_pos[m.body('base_link').id]=[3,4,5]
        m.body_quat[m.body('base_link').id]=[np.cos(.3),0,np.sin(.3),0]
        mj.mj_forward(m,d)
        np.testing.assert_allclose(base_optical_transform(m,d),T,atol=1e-14)

    def test_rate_current_stamp_and_packet_layout(self):
        m,d=scene('<geom type="box" pos="0 0 -2" size="2 2 .1"/>')
        class Sink:
            def __init__(self):self.bytes=bytearray()
            def sendall(self,b):self.bytes.extend(b)
        sink=Sink();s=CameraSensor(m,d,sink,columns=1,rows=1,hz=5)
        for i in range(501):d.time=i*.002;s.tick()
        messages=list(unpack(sink.bytes));self.assertEqual(len(messages),6)
        self.assertEqual([ns for _,ns,_ in messages],list(range(0,1000000001,200000000)))
        for kind,stamp,payload in messages:
            self.assertEqual(kind,b'K');self.assertEqual(len(payload),64+12)
            T,p=decode_frame(payload);self.assertEqual(T.shape,(4,4));self.assertEqual(p.shape,(1,3))

    def test_compiled_offcenter_intrinsics_match_existing_calibration(self):
        from run_office import load,RIG
        m,d=load();K,res=camera_intrinsics(m)
        self.assertEqual(res,(640,480));np.testing.assert_allclose(K,RIG['K'],atol=1e-4)
        rays,_,_=sampled_rays(m,columns=80,rows=60)
        self.assertEqual(rays.shape,(4800,3));self.assertTrue((rays[:,2]>0).all())
        np.testing.assert_allclose(np.linalg.norm(rays,axis=1),1.)
        T,p=CameraSensor(m,d,columns=80,rows=60).sample()
        self.assertGreater(len(p),0);self.assertTrue((p[:,2]>0).all())
        self.assertTrue((np.linalg.norm(p,axis=1)>=.2-1e-6).all())
        self.assertTrue((np.linalg.norm(p,axis=1)<=5+1e-6).all())
        print('OFFICE_CAMERA',len(p),'endpoints / 4800 rays')

    def test_bad_packet_and_parameters_rejected(self):
        for payload in (b'',bytes(65),bytes(68)):
            with self.assertRaises(ValueError):decode_frame(payload)
        m,d=scene()
        for kw in ({'hz':0},{'columns':0},{'rows':-1},{'min_range':5.,'max_range':.2}):
            with self.assertRaises(ValueError):CameraSensor(m,d,**kw)


if __name__=='__main__':unittest.main()
