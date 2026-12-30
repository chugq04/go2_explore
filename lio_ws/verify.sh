#!/bin/bash
# Offline ABI, package discovery and CDR tests. Never creates a ROS node or runs a driver.
set -e
ws="$(dirname "$(realpath -- "${BASH_SOURCE[0]}")")"
exec /usr/bin/env -i PATH=/usr/bin:/bin LANG=C.UTF-8 HOME="$ws/.home" TMPDIR="$ws/.tmp" \
    PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 /bin/bash --noprofile --norc -ec '
  cd "$1"
  source /opt/ros/humble/setup.bash
  source install/local_setup.bash
  exec /usr/bin/python3 -
' lio-check "$ws" <<'PY'
from pathlib import Path
import os
import subprocess
from ament_index_python.packages import get_package_prefix
from rclpy.serialization import serialize_message, deserialize_message
from livox_ros_driver2.msg import CustomPoint, CustomMsg
from fast_lio.msg import Pose6D

root = Path.cwd()
for pkg in ('livox_ros_driver2', 'fast_lio'):
    prefix = Path(get_package_prefix(pkg))
    assert prefix == root/'install'/pkg, prefix
    print(pkg, prefix)

assert not (root/'install/livox_ros_driver2/lib/livox_ros_driver2').exists(), 'Unexpected driver executable directory'
for name in ('CustomMsg', 'CustomPoint'):
    source = root/f'src/livox_ros_driver2/msg/{name}.msg'
    installed = root/f'install/livox_ros_driver2/share/livox_ros_driver2/msg/{name}.msg'
    assert source.read_bytes() == installed.read_bytes(), installed

frame = CustomMsg(timebase=3_000_000_000, point_num=2, lidar_id=0, rsvd=[0,0,0], points=[
    CustomPoint(offset_time=0, x=1.0, y=2.0, z=3.0, reflectivity=10, tag=0, line=0),
    CustomPoint(offset_time=99_900_000, x=2.0, y=1.0, z=0.5, reflectivity=20, tag=16, line=3)])
frame.header.frame_id = 'livox_frame'
frame.header.stamp.sec = 3
for data in (frame, frame.points[1], Pose6D()):
    encoded = serialize_message(data)
    decoded = deserialize_message(encoded, type(data))
    assert serialize_message(decoded) == encoded
    print(type(data).__name__, len(encoded), 'bytes CDR round-trip OK')

binary = root/'install/fast_lio/lib/fast_lio/fastlio_mapping'
assert os.access(binary, os.X_OK), binary
with binary.open('rb') as stream:
    header = stream.read(20)
assert header[:6] == b'\x7fELF\x02\x01' and int.from_bytes(header[18:20], 'little') == 62, 'Expected x86-64 ELF'
links = subprocess.check_output(['/usr/bin/ldd', '-r', str(binary)], text=True, stderr=subprocess.STDOUT)
for failure in ('not found', 'undefined symbol', 'liblivox_lidar_sdk', 'liblivox_sdk'):
    assert failure not in links, [line for line in links.splitlines() if failure in line]
print('fastlio_mapping x86-64 ELF, ldd -r OK, no Livox hardware SDK dependency')
PY
