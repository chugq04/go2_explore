"""Pure camera dashboard checks; optional synthetic Tk screenshot under Xvfb.

    env -u LD_LIBRARY_PATH -u PYTHONPATH /usr/bin/python3 -m unittest tests.test_camera_panel
    xvfb-run -a /usr/bin/python3 tests/test_camera_panel.py --screenshot /tmp/camera_panel_fixture.png
The fixture is synthetic, not evidence of an actual robot/camera run.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from exploration.camera_panel import parse_message,depth_raster,render_dashboard,CameraPanel


def fixture():
    K=np.array([[603.46,0,321.04],[0,602.95,248.51],[0,0,1.]])
    u,v=np.meshgrid(np.linspace(4,635,80),np.linspace(4,475,60))
    z=2.4+.7*np.sin(u/150)*np.cos(v/180)
    p=np.column_stack(((u.ravel()-K[0,2])*z.ravel()/K[0,0],(v.ravel()-K[1,2])*z.ravel()/K[1,1],z.ravel()))
    t=np.linspace(0,math.pi*1.65,140);path=np.column_stack((3*np.cos(t),2*np.sin(t)))
    x,y=np.meshgrid(np.linspace(-4,4,75),np.linspace(-3,3,55));edge=(abs(x)>3.8)|(abs(y)>2.8)|((abs(y)<.5)&(abs(x)<2.))
    a=dict(points=p.tolist(),confirmed=(u.ravel()<390).tolist(),K=K.tolist(),resolution=[640,480],stamp=124.8,speed=.25,distance_home=2.37,phase='RETURNING_HOME',confirmed_cells=8217,trajectory=path.tolist(),pose=[float(path[-1,0]),float(path[-1,1]),.63],home=[3.,0.],surfaces=np.column_stack((x[edge],y[edge])).tolist(),world_points=np.column_stack((p[:,2]+path[-1,0],-p[:,0]+path[-1,1],-p[:,1]+.45)).tolist(),reason='Synthetic fixture only — first-hit depth is not RGB; return route continuously safety-checked')
    return a


class PanelTests(unittest.TestCase):
    def test_fixture_roundtrip_and_render(self):
        a=parse_message(json.dumps(fixture()));im=render_dashboard(a)
        self.assertEqual(im.size,(1140,730));self.assertEqual(im.mode,'RGB')
        self.assertGreater(np.unique(np.asarray(im).reshape(-1,3),axis=0).shape[0],200)
    def test_boundary_stage_changes_overlay_not_camera_evidence(self):
        a=parse_message(fixture());a['boundary']=dict(bounds=[-5,5,-4,4],trusted=False)
        before=a['confirmed'].copy();image=render_dashboard(a)
        a['boundary']['trusted']=True;other=render_dashboard(a)
        self.assertNotEqual(image.tobytes(),other.tobytes())
        np.testing.assert_array_equal(before,a['confirmed'])

    def test_principal_point_projection(self):
        a=fixture();a.update(points=[[0,0,2]],confirmed=[True]);a=parse_message(a)
        im,n=depth_raster(a);self.assertEqual(n,1)
        self.assertNotEqual(im.getpixel((321,249)),(9,17,29))
        self.assertEqual(im.getpixel((0,0)),(9,17,29))
    def test_nearer_sample_wins_occlusion(self):
        a=fixture();a.update(points=[[0,0,2],[0,0,4]],confirmed=[False,True]);a=parse_message(a)
        image,count=depth_raster(a)
        b=fixture();b.update(points=[[0,0,2]],confirmed=[False]);b=parse_message(b)
        expected,_=depth_raster(b)
        np.testing.assert_array_equal(image,expected);self.assertEqual(count,1)
    def test_invalid_and_behind_samples_are_not_projected(self):
        a=fixture();a.update(points=[[0,0,-2],[float('nan'),0,2],[100,0,2]],confirmed=[False]*3)
        image,count=depth_raster(parse_message(a));self.assertEqual(count,0)
    def test_confirmation_alignment_is_validated(self):
        a=fixture();a['confirmed']=[True]
        with self.assertRaises(ValueError):parse_message(a)
    def test_intrinsics_and_pose_rejected(self):
        a=fixture();a['K'][0][0]=0
        with self.assertRaises(ValueError):parse_message(a)
        a=fixture();a['pose']=[0,float('inf'),0]
        with self.assertRaises(ValueError):parse_message(a)
    def test_waiting_and_stale_render(self):
        self.assertEqual(render_dashboard().size,(1140,730))
        self.assertEqual(render_dashboard(parse_message(fixture()),920,610,age=5).size,(920,610))
    def test_idle_panel_does_not_repaint_unchanged_frames(self):
        from unittest.mock import Mock
        panel=object.__new__(CameraPanel)
        panel.root=Mock();panel.root.winfo_width.return_value=1140;panel.root.winfo_height.return_value=730
        panel.node=None;panel.ImageTk=Mock();panel.latest=None;panel.received=None;panel.error=None;panel.closed=False
        panel._render_key=None;panel._message_serial=0;panel.label=Mock()
        panel.refresh();panel.refresh();panel.refresh()
        self.assertEqual(panel.ImageTk.PhotoImage.call_count,1)
        panel._message_serial+=1;panel.refresh()
        self.assertEqual(panel.ImageTk.PhotoImage.call_count,2)

    def test_read_only_module_has_no_simulator_or_publisher(self):
        source=(ROOT/'exploration/camera_panel.py').read_text()
        self.assertNotIn('create_publisher(',source);self.assertNotIn('import mujoco',source)
        self.assertNotIn('create_client(',source);self.assertNotIn('set_parameters(',source)


def screenshot(path):
    import tkinter as tk
    from PIL import ImageGrab
    root=tk.Tk();panel=CameraPanel(root)
    class Message:data=json.dumps(fixture())
    panel.receive(Message());root.update();panel.refresh();root.update()
    root.after(300,lambda:None);root.update()
    im=ImageGrab.grab(bbox=(root.winfo_rootx(),root.winfo_rooty(),root.winfo_rootx()+root.winfo_width(),root.winfo_rooty()+root.winfo_height()))
    im.save(path);panel.close();print('Synthetic Tk screenshot:',path,im.size)


def ros_smoke(path):
    """Synthetic publisher verifies the actual independent ROS/Tk process only."""
    import os,subprocess,time
    import rclpy
    from std_msgs.msg import String
    from PIL import ImageGrab
    rclpy.init();node=rclpy.create_node('camera_panel_synthetic_fixture')
    pub=node.create_publisher(String,'/exploration/camera_view',1)
    process=subprocess.Popen([sys.executable,'-m','exploration.camera_panel'],cwd=str(ROOT))
    deadline=time.monotonic()+12;sent=0
    try:
        while time.monotonic()<deadline:
            if process.poll() is not None:raise AssertionError('Independent camera panel exited early')
            rclpy.spin_once(node,timeout_sec=.1)
            if pub.get_subscription_count():
                pub.publish(String(data=json.dumps(fixture())));sent+=1
            if sent>=8:break
        assert sent>=8, 'No read-only ROS subscriber connected'
        ImageGrab.grab().save(path)
        # This signal targets only the panel subprocess. Publisher stays alive.
        process.terminate();assert process.wait(timeout=5) in (0,-15)
        pub.publish(String(data=json.dumps(fixture())))
        print('Independent ROS/Tk subscriber PASS:',sent,'frames; screenshot',path)
    finally:
        if process.poll() is None:process.kill();process.wait(timeout=5)
        node.destroy_node();rclpy.shutdown()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--screenshot');p.add_argument('--ros-smoke');args,remaining=p.parse_known_args()
    if args.ros_smoke:ros_smoke(args.ros_smoke)
    elif args.screenshot:screenshot(args.screenshot)
    else:unittest.main(argv=[sys.argv[0]]+remaining)
