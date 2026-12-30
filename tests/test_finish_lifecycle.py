"""ROS lifecycle regression: GUI finish holds; explicit batch finish exits; T retries.

Use system Python with /opt/ros/humble and lio_ws/install sourced. No drivers,
MuJoCo, GUI or robot connections are started by this test.
"""
from pathlib import Path
import json,socket,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from mapping.bridge import RIG,stamp,xyz_message,quaternion
from mapping.packets import unpack
from exploration.ros import ExplorationMapping


def initialize(node):
    node.level=np.eye(4)
    msg=Odometry();msg.header.stamp=stamp(5000000000);msg.header.frame_id='camera_init'
    T=np.asarray(RIG['T_base_from_body']).copy();T[2,3]+=.2883725
    p=msg.pose.pose.position;p.x,p.y,p.z=T[:3,3].tolist()
    msg.pose.pose.orientation=quaternion(T[:3,:3]);node.odom(msg)
    cloud=xyz_message(np.array([[1.,0.,0.],[1.,.1,0.]]),msg.header.stamp)
    cloud.header.frame_id='camera_init';node.scan(cloud)
    e=node.explorer
    e.result=e.coverage.check(e.task(),e.evidence.confirmed,np.zeros(e.map.shape[:2],bool),
                              now=6.,timed_out=True)
    return e


def main():
    rclpy.init(args=[])
    config=json.loads((ROOT/'exploration/config.json').read_text())
    config.update(async_selection=False,coverage_period_s=0.)
    folder=ROOT/'tests/finish_lifecycle_results';folder.mkdir(exist_ok=True)
    try:
        for exits in (False,True):
            a,b=socket.socketpair();node=ExplorationMapping(a,folder,config,exit_on_finish=exits)
            try:
                e=initialize(node);revision=e.map.revision;observations=e.evidence.count.copy()
                node.finish_attempt(6000000000)
                stream=bytearray(b.recv(65536));packets=list(unpack(stream));kinds=[p[0] for p in packets]
                assert node.terminal and len(node.finished_attempts)==1
                if exits:
                    assert b'X' in kinds and b'H' not in kinds
                else:
                    assert b'H' in kinds and b'X' not in kinds
                    assert node.manual and e.manual
                    notice=json.loads(next(p[2] for p in packets if p[0]==b'H'))
                    assert notice['state']=='PARTIAL_UNRESOLVED'
                    node.packet(b'A',7000000000,b'\x01')
                    assert not node.terminal and not node.manual and not e.manual
                    assert node.attempt_number==2 and e.result is None and e.began==7.
                    assert e.map.revision==revision
                    np.testing.assert_array_equal(observations,e.evidence.count)
                    assert node.finished_attempts[0]['coverage']['state']=='PARTIAL_UNRESOLVED'
            finally:node.destroy_node();a.close();b.close()
    finally:rclpy.shutdown()
    print('Finish hold / explicit exit / T retry lifecycle checks PASS')


if __name__=='__main__':main()
