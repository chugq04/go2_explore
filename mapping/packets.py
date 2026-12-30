"""Local-only stream between the MuJoCo Python and the ROS Humble Python."""
import struct
import numpy as np

# Message kind, simulation time (ns), payload size. Connected socket only, no network listener.
HEADER = struct.Struct('<cQI')
IMU = struct.Struct('<6d')
VELOCITY = struct.Struct('<3d')
CONTACT = struct.Struct('<?')  # contact-monitor observation only; no environment positions
# ROS 2 XCDR1 layout of livox_ros_driver2/msg/CustomMsg & CustomPoint, little endian.
LIVOX_HEADER = struct.Struct('<4siII12sQIB3xI')
POINT = np.dtype([('offset_ns', '<u4'), ('xyz', '<f4', 3), ('reflectivity', 'u1'),
                  ('tag', 'u1'), ('line', 'u1'), ('pad', 'u1')])


def send(sock, kind, stamp, payload=b''):
    sock.sendall(HEADER.pack(kind, stamp, len(payload)) + payload)


def custom_msg(stamp_ns, points):
    """Avoid constructing ~17,000 Python ROS objects per frame. Tested against rosidl."""
    sec, nsec = divmod(stamp_ns, 10**9)
    frame = b'livox_frame\0'
    head = LIVOX_HEADER.pack(b'\0\1\0\0', sec, nsec, len(frame), frame, stamp_ns,
                              len(points), 0, len(points))
    return head + points.tobytes()[:-1]  # no alignment padding after the last line ID


def unpack(stream):
    """Consume complete packets from a mutable buffer, leaving any partial tail."""
    pos = 0
    while len(stream)-pos >= HEADER.size:
        kind, stamp, size = HEADER.unpack_from(stream, pos)
        start = pos + HEADER.size
        if size > 1024*1024:
            raise ValueError('Invalid simulation message length')
        if len(stream) < start+size:
            break
        pos = start+size
        yield kind, stamp, bytes(stream[start:pos])
    del stream[:pos]
