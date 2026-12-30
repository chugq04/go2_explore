# ROS 2 Humble · FAST-LIO2 + Livox 消息

本地 x86_64 工作区，只有 `fast_lio` 和**仅含消息定义**的 `livox_ros_driver2`。不包含 Livox SDK、雷达驱动、实机启动脚本、参数或 RViz。不要和另一份同名 Livox 包混合加载。

从项目根目录执行以下命令，无需实机工程、外接盘或网络：

```bash
bash lio_ws/build.sh
bash lio_ws/verify.sh
```

依赖 Ubuntu 22.04、`/opt/ros/humble`、系统 Python 3.10（含开发头、NumPy）、colcon、ament、ROSIDL、rclcpp/rclpy、标准消息、tf2_ros、pcl_conversions、PCL、Eigen、CMake、G++ 和 OpenMP。脚本在独立进程中使用干净 PATH 和工作区内的 HOME、TMPDIR，不安装全局依赖。`verify.sh` 只验证包发现、消息 CDR 往返、ELF 架构与动态库，不运行节点。换路径后应从源码重新构建，不要复用别处的 `build/`、`install/`。

集成侧请在无 Conda 的 **Bash 子进程**中加载环境（不是 MuJoCo 的 Python 进程）：

```bash
export PATH=/usr/bin:/bin PYTHONNOUSERSITE=1
unset LD_LIBRARY_PATH PYTHONHOME PYTHONPATH AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH
source /opt/ros/humble/setup.bash
source lio_ws/install/local_setup.bash
ros2 pkg executables fast_lio
ros2 interface show livox_ros_driver2/msg/CustomMsg
```

- 程序 `install/fast_lio/lib/fast_lio/fastlio_mapping`，节点 `laser_mapping`。`--ros-args --params-file` 需要标准 ROS 2 节点名与 `ros__parameters` 包装；不能原样传入实机 launch 读取的裸 YAML。点分参数名见 [源码](src/fast_lio/src/laserMapping.cpp#L772-L848)。务必显式提供 `mapping.extrinsic_T`、`mapping.extrinsic_R`，分别为长度 3 与 9（行优先）的浮点数组，变换为雷达系到其 IMU 系。原始算法对空数组没有保护。
- `preprocess.lidar_type=1` 订阅 `/livox/lidar`（[CustomMsg](src/livox_ros_driver2/msg/CustomMsg.msg)，[CustomPoint](src/livox_ros_driver2/msg/CustomPoint.msg)），`/livox/imu` 为 `sensor_msgs/msg/Imu`，均为 SensorDataQoS。`header.stamp` 是扫描起点，`timebase` 为对应纳秒；`point_num` 等于点数，`offset_time` 按非降序填写相对纳秒，`line < preprocess.scan_line`，`tag & 0x30` 为 0 或 0x10。IMU 必须覆盖扫描末时刻。
- `/Odometry` 与 TF 为 `camera_init → body`，`body` 是雷达 IMU。`/cloud_registered_body` 为 `body` 系，`/cloud_registered`、`/Laser_map`、`/path` 为 `camera_init` 系，后两者每 10 次有效更新发布一次；`/cloud_effected` 的发送调用在原代码中已注释。`/map_save` 为 `std_srvs/srv/Trigger`，未指定 `map_file_path` 时写入 `build/fast_lio/runtime/PCD/map.pcd`。

来源：用户 `go2_explore/catkin_ws/src/FAST_LIO` 的 C++、头文件和消息原样保留，基于其 `ros2` 入口调整本地源码/运行目录、依赖和安装项；上游 ROS 包清单写 BSD，同时随附 [GPL v2 许可原文](src/fast_lio/LICENSE)，各源文件版权声明保留。`go2_explore/lidar/ws_livox/src/livox_ros_driver2` 仅复制两个消息和 [原许可](src/livox_ros_driver2/LICENSE.txt)，另写精简 ament 构建入口。
