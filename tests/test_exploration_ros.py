"""ROS integration edge cases without starting drivers, MuJoCo or hardware.

Use system Python after sourcing /opt/ros/humble and lio_ws/install/local_setup.bash.
"""
import json
from pathlib import Path
import socket
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import rclpy
from scipy.spatial.transform import Rotation
from nav_msgs.msg import Odometry
from mapping.bridge import stamp,xyz_message,RIG,quaternion
from mapping.packets import IMU
from exploration.ros import ExplorationMapping


def main():
    rclpy.init(args=[])
    folder=ROOT/'tests/ros_results';folder.mkdir(exist_ok=True)
    config=json.loads((ROOT/'exploration/config.json').read_text())
    config.update(async_selection=False,coverage_period_s=0.)
    a,b=socket.socketpair();node=ExplorationMapping(a,folder,config)
    try:
        # With no synchronized cloud ever received, raw IMU traffic cannot keep the run alive forever.
        node.packet(b'I',1500000000,IMU.pack(0,0,0,0,0,9.81))
        node.packet(b'I',7700000000,IMU.pack(0,0,0,0,0,9.81))
        assert node.terminal and node.bridge_fault=='no_synchronized_geometry'
        assert json.loads((folder/'exploration.json').read_text())['run_state']=='ABORTED'
    finally:node.destroy_node();a.close();b.close()
    a,b=socket.socketpair();node=ExplorationMapping(a,folder,config)
    try:
        node.level=np.eye(4)
        # A cloud arriving before its exact odometry must be queued, then processed once.
        cloud=xyz_message(np.array([[1.,0,0.],[1.,.1,0.],[1.,-.1,0.]]),stamp(5000000000))
        cloud.header.frame_id='camera_init'
        node.scan(cloud)
        assert len(node.pending)==1 and node.explorer is None
        odom=Odometry();odom.header.stamp=cloud.header.stamp;odom.header.frame_id='camera_init'
        T=np.array(RIG['T_base_from_body']);T[2,3]+=.2883725
        p=odom.pose.pose.position;p.x,p.y,p.z=T[:3,3].tolist()
        odom.pose.pose.orientation=quaternion(T[:3,:3])
        node.odom(odom)
        assert len(node.pending)==0 and node.explorer is not None and node.last_good_scan==5.
        count=node.explorer.map.revision
        node.scan(cloud)
        assert node.explorer.map.revision==count,'Duplicate scan counted as another frame'
        # Ongoing IMU without new geometry must abort even if no further scan callback happens.
        node.packet(b'I',6200000000,IMU.pack(0,0,0,0,0,9.81))
        assert node.terminal and node.bridge_fault=='estimated_geometry_timeout'
        report=json.loads((folder/'exploration.json').read_text())
        assert report['run_state']=='ABORTED' and report['coverage']['state']=='ABORTED'
        print('ROS failsafe and out-of-order synchronization checks PASS')
    finally:node.destroy_node();a.close();b.close();rclpy.shutdown()


if __name__=='__main__':main()
