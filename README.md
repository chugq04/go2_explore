# Go2 办公室导航场景 · MuJoCo

## 自主视觉覆盖探索实验

**[七阶段验收标准与当前进度](docs/ACCEPTANCE.md)**　目前在第一阶段验收。已加入 [固定场景回归检查](tests/check_stage1.py)，单独检查局部导航和保护返航。完整任务仍需相机全覆盖及正常返航停稳。

开发分支 `feature/local-navigation` 在原有相机任务上新增行人跟踪、局部制动和路径修复。基线为 `go2-v0.1-adaptive`。详见 [实验记录、已知失败及回退](docs/ITERATIONS.md)、[行人对照图](docs/encounters.png) 与 [MuJoCo 试验摘要](docs/local-trials.json)。这些试验尚未达到视觉全覆盖。下方的键盘模式介绍仅适用于手动建图。

```bash
bash start_camera_coverage.sh --fast --camera-route adaptive --local-navigation --lateral-observation --stride 1
```

新版用 `--lateral-observation` 显式启用左右纯侧移观察。去掉该选项可单独比较局部导航，再去掉 `--local-navigation` 可运行原有控制策略。带行人代理的演示可加 `--sim-traffic cross`。全采样有较大计算开销。首次运行自动构建 ROS 2 工作区，请使用空闲域。仿真达到保护预算时会尝试返航，`PARTIAL_UNRESOLVED` 表示覆盖仍未达标。持续占道试验中曾出现无法绕行或返航的情况，局部模块仅在仿真中验证。

正式验收使用 MuJoCo 图形闭环、RViz、相机面板和步幅 1。上面的交互命令在终态保持窗口，退出后才有最终物理报告。要自动保存可复核的回执，请在干净的工作区选用空闲仿真域，按[固定回归协议](docs/ACCEPTANCE.md#固定回归复核)执行。例如下面这条命令运行一次办公室静态试验，终态后自动退出。

```bash
OFFICE_DOMAIN_ID=209 bash tests/run_local_trial.sh office none 240 local 1 gui lateral
```

[最新研发版本 `go2-v0.14-paired-return`](docs/ITERATIONS.md#通道复访与局部样条) 在普通前进路线受阻时加入三次 B 样条反弹候选，在已标定圆弧上增加动态前瞻检查。返航搜索与执行共用横向余量并可尝试偏置入口。最新一次办公室仿真有 4 次实际转弯，3 次完成交接，1 次因扫掠区域变化中止。最长局部驻留 37.5 s，最终距起点 1.170 m，视觉覆盖和返航均未通过。该场没有触发反弹绕行。见[实测转弯](docs/v14-turns.png)、[驻留](docs/v14-dwell.png)与[第一阶段复核](docs/stage1-6aa66f1.txt)。

![样条版与两次返航升级的轨迹、驻留位置和地面缺格](docs/v14-runs.png)

[v0.10 实验记录](docs/ITERATIONS.md#v010-补扫后的转向与回程)保留六场完整图形仿真和两次中断。研发标签 `go2-v0.10-rejoin` 的最新控制提交 `8ae14b4` 仍有折返，保护返航失败。复现标签 `go2-v0.10-office-trial` 对应 `87f8bb5`，一次办公室试验的最长驻留 23.9 s，左右各侧移一次，保护返航误差 0.125 m 并停稳。该次仍有 6.90 m 反向重走，未达到视觉全覆盖。不能把不同控制提交合并为同版本复测。

下图红圈标出每次探索中连续驻留最久的位置，黄色短线标出实际横移。另有[后三场轨迹](docs/v10-latest.png)、[探索期与全程驻留](docs/v10-dwell.png)及 [v0.9 实验记录](docs/ITERATIONS.md#v09-起步与侧向观察)。

![前三场办公室图形闭环轨迹、驻留位置与相机地面缺口](docs/v10-early.png)

## 原办公室场景与手动建图

下方历史记录中的 `previews/` 及部分 `tests/*_results/` 仅在原工作区保存。旧版雷达覆盖指标与当前相机首交点验收分开记录。

按两张办公室截图近似建模。房间尺寸和遮挡区布局是推测值，不是测绘结果。工位旁只留两把椅子，位于北排长桌南侧的第 2、4 个工位，中间空出一个工位，对面不放椅子。门口和东墙边的三把等候椅、两排长桌、绿色隔板、桌下抽屉柜、显示器、墙柜和边桌不变。家具为固定障碍物，门为关闭状态，玻璃按不透明固体处理。

![参考机位、机器人及传感器](previews/overview.jpg)

## 键盘行走 + FAST-LIO2 + RViz2

在本机**带桌面的终端**进入工程根目录启动。无需另外启动雷达、ROS 驱动或实机控制程序。

```bash
cd /mnt/newdisk/go2_exp
bash start_mapping.sh
```

等左侧窗口出现 `READY`（约 4 秒仿真时间），点击 **Go2 | MuJoCo keyboard drive** 窗口，按住按键行走，松开刹停。首次初始化期间不要按方向键。右侧 RViz2 仅用于观察，切换焦点会清零行走命令。

| 按键 | 操作 |
|---|---|
| W / S 或 ↑ / ↓ | 前进 0.30 m/s / 后退 0.25 m/s |
| A / D | 左右平移 0.18 m/s |
| Q / E 或 ← / → | 左转 / 右转 0.45 rad/s |
| 空格 | 按住时覆盖所有速度命令，松开方向键后保持站立 |
| 1 / 2 / 3，滚轮 | 跟随 / 俯视 / D435i 机载视角；前两种可缩放 |
| P | 保存两份 PCD，等终端确认成功后再退出 |
| Esc 或终端 Ctrl+C | 关闭本次仿真、建图和 RViz2 |

![MuJoCo 与 RViz2 实际运行画面](previews/keyboard_rviz.png)

**第一次建议**：先按 W 沿起点正前方的过道走几米，再短按 Q 转头观察工位。此模式只做手动行走和建图，**没有自动避障**；行走时机身会上升，勿按站姿净空钻桌下。快要撞到椅子时先松键。跌倒后重新运行命令开始新地图。

- [启动脚本](start_mapping.sh) 使用独立本机 ROS 2 域 91（`ROS_LOCALHOST_ONLY=1`），不启动硬件驱动、不发实机运动指令。可用 `OFFICE_DOMAIN_ID=92 bash start_mapping.sh` 切换到其他未使用的域。避免与实机节点共用 DDS 域。
- [步态控制](locomotion.py) 使用[已有的 Go2 CTS 策略](locomotion_assets/README.md)做 50 Hz NumPy 推理和 500 Hz 关节力矩控制，初始静立，停步制动约 0.5 秒，不通过改写自由关节移动机器人。
- [仿真程序](mapping/drive.py) 按 2 ms 物理时刻在运动中采样，丢弃起始 1.5 s 过渡段。以仿真时间发布 500 Hz `/livox/imu`、10 Hz `/livox/lidar`（CustomMsg，时间偏移量化至物理步）以及 `/clock`。默认保留每 3 条射线中的 1 条；`--stride 1` 使用整帧，`--stride 5` 降低 CPU 负担。速度取决于硬件。相机用于观察，不参与 FAST-LIO2，不发布相机流。
- [ROS 桥](mapping/bridge.py) 不向建图算法提供真值位姿、静态地图或轨迹。实际 [FAST-LIO2](lio_ws/README.md) 估计 `/Odometry` 并发布 `/cloud_registered`、`/Laser_map`、`/path`。原始 `camera_init` 随雷达倾斜，桥接程序用静止加速度把它摆正到 `world`；XY 原点在初始 IMU 下方，Z 用名义站姿高度补偿，不是办公室 MJCF 的绝对世界原点。
- [RViz2 配置](mapping/office.rviz) 中彩色点为 `/office/map`（约 1 Hz 的累计地图），浅色点为 `/office/scan`，黄色线为估计轨迹，红色箭头为估计的机身位置与朝向。显示副本隐藏 2.35 m 以上的天花板；可选中 `Full raw Laser_map` 查看包含天花板的原始点云。滚轮缩放，左键旋转，中键平移。
- 每次启动输出到 `mapping_output/<时间戳>/`，P 键调用 `/map_save` 生成 `fastlio.pcd`（完整、原始 `camera_init` 系）和 `world.pcd`（最近一次 RViz 显示的水平 XYZ 地图，可能比原始 PCD 早约 1 秒）。同一次会话再次保存会更新这两个文件。调试查看同目录 `fastlio.log`、`rviz.log`。初始化时短暂一条 `No point, skip this scan!` 属正常，持续出现则检查 `READY` 及日志。

```bash
bash start_mapping.sh --drive-only          # 仅键盘 + MuJoCo，无需 ROS
bash start_mapping.sh --no-rviz             # 保留 FAST-LIO2，不打开 RViz
bash start_mapping.sh --demo                # 自动前进、转弯、保存，随后退出
bash start_mapping.sh --headless --unpaced  # 无窗口端到端自检，生成 result.json 与 PCD
```

本机已构建 ROS 2 Humble 工作区。若解压新包，请在解压目录执行脚本，首次自动用 `colcon` 从随包源码构建，仅需本地依赖。要求 Ubuntu 22.04、ROS 2 Humble（包括 RViz2）、系统 Python 3.10 的 NumPy、SciPy、PyYAML 和[构建依赖](lio_ws/README.md)。MuJoCo 与 ROS 分属两个 Python 进程；脚本默认选 `$HOME/miniconda3/envs/unitree-rl/bin/python`，可用 `SIM_PY=/绝对路径/bin/python bash start_mapping.sh` 指定已安装 [requirements.txt](requirements.txt) 的其他环境。如果只看到黑屏或无法初始化 GLFW，请在有图形桌面的终端运行；无显示器用 `--headless`。

## 保留的静态预览与离线采样

已在本机 `unitree-rl`（Python 3.8.20、MuJoCo 3.2.3）测试。项目已包含 MJCF、网格和贴图。下面的 `run_office.py` 是原有站立预览，非键盘行走入口。

```bash
cd /mnt/newdisk/go2_exp
conda activate unitree-rl
python run_office.py
```

若解压到另一台机器，请先进入解压后的项目目录，在 Python 3.10 或 3.11 环境中运行 `python -m pip install -r requirements.txt`。桌面 GUI 使用 GLFW，离屏示例使用 EGL，不要对整个会话强制设置 `MUJOCO_GL=egl`。

- `1` 工位、`2` 入口（对应两张截图）、`3` 全景、`4` 俯视、`5` Go2、`6` 机载相机、`0` 自由视角。可以用 `python run_office.py --camera go2_start` 直接打开机器人机位。
- [scene.xml](scene.xml) 包含办公室和 Go2。[office.xml](office.xml) 可单独加载，或在自己的主场景中使用 `<include file="office.xml"/>`。请保留相对路径、贴图目录，避免重复地面和光源。
- [run_office.py](run_office.py) 默认用力矩 PD 维持站姿，不含步态策略或自主导航控制器。直接用通用 viewer 打开机器人模型不会自动执行 PD，机器人可能趴下。接入自己的步态策略时，保留 `load()` 的关键帧初始化，替换 `stand()`，不要叠加两套控制。

## 坐标与通道

世界原点在地面中心，+X 沿桌长指向入口端，+Y 对应俯视图上方，+Z 向上，长度单位 m。内墙 `x=±5.1, y=±4.4`，层高 3.10。两排桌子中心线 `y=±1.72`，桌面各 5.76 × 1.40、高 0.75，共 16 个工位。Go2 `home` 基座 `(-3.72, -3.32, 0.2883725)`，朝 +X。脚底贴地；加载 PD 后高度会略降。

桌面、桌腿、桌下柜、椅面、支撑、脚轮和扶手均有独立几何，不用整排实心盒替代桌下空间。地板为一个平整碰撞体，砖缝是纹理。环境主体 group 0，非碰撞装饰 group 1，机器人外观和有碰撞的传感器外壳 group 2，机器人简化碰撞体 group 3，天花板 group 4。天花板在外部视图隐藏，在传感器查询中开启。自定义机器人若使用不同的组号，需同步修改 `WORLD` 过滤掩码。

![导航路线与点云](previews/navigation.png)

- [地图配置](navigation/office.yaml) + [PGM](navigation/office.pgm)：0.025 m/格，原点 `(-5.25,-4.55,0)`。基于 0–0.54 m 高度内碰撞几何的保守轴对齐包围盒投影，不是 SLAM 重建，不包含机器人或膨胀半径。桌面本身高于投影范围，规划器还需按机器人足迹设置膨胀。若不希望机器人钻桌下，应额外标记禁止区。
- [外圈](navigation/loop.csv) 和 [穿行](navigation/cross.csv) 为世界坐标系参考折线，非控制指令。穿行路线从东南角 `(3.44,-3.32)` 开始。世界坐标下站姿碰撞体的水平包络半径约 0.402 m，验证使用 0.41 m。检查直线间隔 ≤5 cm、转向间隔 ≤5°，共 649 + 344 个静态位姿，均仅足底接地。两条路线中心线至最近障碍包围盒分别约 0.509 m 和 0.544 m。**这是静态验证，不是实走数据**；有摆腿、偏航、定位误差时需要另留余量。

## Livox MID-360 与 Intel RealSense D435i

本版本使用 `go2_explore` 实机工程的安装测量与相机联合标定，不再使用初版通用参数。可直接离线运行。传感器总成在 [robot/sensors.xml](robot/sensors.xml)，完整矩阵及相机内参在 [robot/calibration.json](robot/calibration.json)。实机 `base` 对应仿真 `base_link`（前、左、上），**FAST-LIO 的 `body` 是雷达内置 IMU，并非 Go2 机身**。

| 坐标原点 | 相对机身 XYZ，单位 m | 姿态/说明 |
|---|---|---|
| 安装底面中心 `lidar_mount` | (0.161070, 0, 0.138340) | ROS pitch +30°，顶部向前倾 |
| 雷达 `livox_frame`，site `lidar` | (0.184570, 0, 0.179043) | 底面沿局部 +Z 上移 47 mm，前向射线朝下 30° |
| MID-360 IMU `body`，site `mid360_imu` | (0.172036, 0.023290, 0.135334) | 轴与雷达平行；`T_body_from_lidar` 平移为 (−0.011, −0.02329, 0.04412) |
| D435i `camera_color_optical_frame`，camera `realsense` | (0.211301, 0.039500, 0.109212) | 使用完整旋转矩阵，光轴接近水平；右、下、前 |

`T_A_from_B` 把 B 系点变换到 A 系。安装外参来自 `calibration/robot_mount.yaml`，与 `navigation/robot.yaml` 及 `catkin_ws/src/FAST_LIO/config/mid360.yaml` 交叉核对。RGB 内外参来自 `calibration/camera_lidar.yaml`（独立标定板留出组 RMSE 1.565 px，约 7.30 mm；不是仿真误差）。外壳、支架形状和惯量仍为近似值，雷达含支架 0.30 kg、相机含支架 0.08 kg。

**深度的含义：** 实机 `config/hardware.env` 默认彩色 640×480 @ 30 Hz、`GO2_ENABLE_DEPTH=false`。可核实的是 RGB 标定，不是原生红外深度相机标定。这里额外仿真与彩色像素对齐的理想深度 `aligned_depth_to_color`，不将 RGB 内参当成原生深度内参。`fx=603.466492, fy=602.951477, cx=317.957397, cy=248.509796`，记录的 plumb_bob 畸变系数均为 0。MJCF 的 `principalpixel` 是从画幅中心换算的偏移量，不可直接填入 `cx,cy`。

```bash
# 在同一 home 状态导出一帧数据；无窗口，有 NVIDIA/EGL 时使用
MUJOCO_GL=egl python run_office.py --sample
# 生成 6 张原始渲染机位图
MUJOCO_GL=egl python run_office.py --preview
```

[样本数据](samples/sensors.npz) 包含 `time`、`rgb`、`depth_m`、`K`、`D`、`ranges_m`、`lidar_xyz`、`line`、`offset_ns`、`fastlio_range_mask`、`T_world_base`、`T_world_body`、`T_world_lidar`、`T_world_optical`。4×4 矩阵将局部点变换到世界坐标。另存 [RGB](samples/rgb.png) 和 [16 位深度图](samples/depth_mm.png)（毫米，0 为无效）。[伪彩色深度](previews/depth.png) 仅用于查看。

- 雷达采用 10 Hz 的 MID-360 实测扫描方向模板（[扫描库](robot/mid360.npz)）。源自 `calibration/fast_calib/raw/scene04/scene04_0.db3` 的 `/livox/lidar`，跳过首个不完整包，取 20 帧，按仿真时间每 0.1 s 选一帧、每 2 s 循环。保留激光通道 ID 0–3、相对纳秒时间和有效回波方向（角度量化 0.0001 rad）。**不是四根等仰角扫描线**。无效零点没有可恢复的方向，因而剔除；每帧约 1.7 万条射线，长度不同，首帧 N=17,428。扫描库不含原始距离、原始图像或绝对时间。每次调用都在当前仿真场景执行 `mj_ray`，得到 N 个距离和 N×3 的雷达局部点；排除机器人自身，范围 0.1–50 m，未命中为 NaN。`fastlio_range_mask` 仅按 FAST-LIO 0.5 m 盲区做距离过滤；未做 LIO 配准、抽点、体素滤波或导航的 12 m 裁剪。
- 颜色和深度按同一针孔投影，深度为光轴 Z（0.1–10 m），不是斜距；关闭深度 MSAA。未仿真双目匹配失效、透明材质、回波强度、噪声或运动畸变。`offset_ns` 仅是扫描模板的时序信息，示例在同一状态采样，不是运动中的逐点位姿。
- 两种成像数据由下面的 Python 函数生成，不会自动发布 ROS 话题。30 Hz / 10 Hz 是目标设备频率，不代表 Python 按墙钟定时发布。连续采集请按仿真时间触发、复用 renderer，并在 `mj_step` 后调用 `mj_forward`。雷达 IMU 有独立的 `d.sensor('mid360_gyro').data` (rad/s) 和 `d.sensor('mid360_accel').data` (m/s²)，不会替代 Go2 自身的 `imu` site。

```python
import mujoco as mj
from run_office import load, lidar, rgbd

m, d = load()
with mj.Renderer(m, height=480, width=640, max_geom=5000) as renderer:
    ranges_m, xyz_lidar = lidar(m, d)
    rgb, depth_m, K = rgbd(m, d, renderer)
```

如实机工程的标定更新，可选用 [导入工具](import_sensors.py) 只读打开原工程，重新生成本项目的传感器 XML、标定 JSON 和方向库。工具面向当前的 ROS 2 SQLite3 / CDR 录制格式和零畸变彩色标定；若硬件或启动频率有变，应重新核对模板与频率。

```bash
python import_sensors.py /media/chudy/thinkplus/1/go2_explore
MUJOCO_GL=egl python check_office.py --render
MUJOCO_GL=egl python run_office.py --sample --preview
```

## 全局返航与桌下试验（仅仿真）

快速模式使用观测地图的全局返航距离场排序，在短探测点要求有转身空间。返航用带入射方向的稀疏可见图，逐边复核。自动模式按 H 返航；RETURN FAILED 待命时按 H 可以重新尝试。参见[用户现场地图回放](tests/return_replay_results/README.md)和[含失败的闭环数据](tests/return_replay_results/closed_loop.json)。160秒预算仅验证了一个成功闭环，不是所有情况下都能回家。

`bash start_underdesk_demo.sh` 单独运行[南桌固定入口实走](tests/narrow_servo_results/README.md)，不是从出生点自主选路。主探索允许已验证的整段宽通道，不启用实验窄模式：当前[三张地图的严格检查](tests/narrow_map_results/README.md)没有可放行的窄穿桌边。

## 快速相机探索（仅仿真）

`bash start_camera_coverage.sh --fast` 使用 [快速配置](exploration/office_camera_fast.json)。不开参数保留0.25 m/s基线。自动长直道最高0.50 m/s，0.80 m前瞻及左右各45 mm额外偏置检查；距目标不足1.05 m降到0.25，不足0.48 m或净空不足降至0.15或停车。纯转向不混行。参考[标定](tests/fast_results/README.md)和[含失败案例的闭环对照](tests/fast_results/route_trials.json)。最终96秒探索预算样本返航61秒、误差10.47 cm，路程26.40 m，未优于原23.66 m；这是速度实验而非全覆盖或最短路径证明。

### 用实时观测选路，带窗口验证

```bash
bash start_camera_coverage.sh --fast --camera-route adaptive
```

[自适应选路](exploration/adaptive_route.py)按机身朝向采样 24 个方向。根据雷达实测支撑、三维障碍、相机未确认表面、已走轨迹和返程代价选出下一段。出路较少时，起步可先转身观察。预览时比较后继视野的额外收益，未来路线只用于评分，下一段仍需新地图复核。常规直行可合并，低速圆弧需要完整扫掠和出口验证。任何普通直行都不能分段进入低顶区域。已验证的完整穿越仍由独立的通道检查器处理，窄模式未接入。

该入口打开 MuJoCo、RViz2 和相机面板。手动按 H 可请求保护返航。探索预算 240 秒，未通过相机全覆盖认证时，即使自动回到家也只报告 `PARTIAL_UNRESOLVED`。边界估计仍假定轴对齐的矩形单房间。省略 `--camera-route` 保留原快速基线。需要旧版对照时可指定 `glide` 或 [rows](exploration/row_route.py)，后者依赖平行桌排及起点相对位置。

[跨布局试验和复现方法](tests/camera_audit_results/adaptive/README.md)包含带物理回执的运行、独立离线相机参考集和失败记录。[上一版窗口试验](tests/camera_audit_results/window/README.md)保留了手动示范与旧策略对照。

## 起步估计房间边界与相机路线选择

启动相机探索后，上墙检测使用 2.20–2.48 m 高度的实际雷达回波。右图黄色 CANDIDATE 表示四边已有初步证据，绿色 CONFIRMED 表示观测跨度和稳定性通过检查。该矩形是轴对齐、无全高内隔墙的单房间估计，不是墙内精确可通行面积。边界可随新观测外扩；未观测处不因此变为自由或相机已覆盖。运行报告 `boundary_events` 保存首次候选、确认和调整时间。

实验配置 [office_camera_lookahead.json](exploration/office_camera_lookahead.json) 在96秒测试中出现返航超时，因此默认关闭。`camera_lookahead` 控制相机候选前瞻：对候选直段的预测首交点按表面格去重，对未确认格进行六邻接分组，估计再走一段的边际收益。下一段仅用于评分，不授权运动。返航先尝试直线，再按路程、转角和净空筛选平行绕行通道，仍逐段验证三维机身。有限前瞻不是全局最短证明；当前转向仍与直行分离。

## 相机视野面板与自动返航

```bash
bash start_camera_coverage.sh
```

此入口加载 [相机配置](exploration/office_camera_coverage.json)，同时启动 MuJoCo、RViz 与只读相机面板。左图是模拟首交点深度（不是RGB）；右图是当前回波、累计确认表面俯视投影、近似水平视锥、轨迹和 HOME。CMD SPEED 是已施加的速度指令，不是里程计实测速率。完整覆盖率没有独立分母时不显示百分数。

### 视觉任务判定

普通和快速相机配置使用独立的[相机任务判定](exploration/camera_objective.py)。快速配置启用[连通缺口补扫](exploration/gap_views.py)，在有真实地面支撑的区域分别查找开阔和低顶缺口。相机面板在探索中用红色标记已建立但尚未确认的地面目标，绿色是各高度的累计表面投影。没有红色也不能单独证明完成。

- 采集使用 D435i 标定视锥、80×60 首交射线、5 Hz、0.2–5 m。10 cm 目标格必须有至少 3 个不同相机时间戳。地面与非地面分票。雷达提出目标、检查未知空间并负责导航，不能给相机加票。
- 采用已有单层平地、0–2.5 m 几何检查范围。要求边界可信、测量覆盖所有任务几何单元、非空地面和非地面目标全部确认、相机持续有效，稳定 5 秒才触发 `camera_coverage_complete`。这是离散任务的在线判定。独立参考仅用于离线评估，在线 `fraction` 仍为 null。当前办公室尚未通过这一判定。
- 探索上限 240 仿真秒，`--duration` 可以进一步缩短。连续 22 秒未新增 30 个确认格、没有执行中视点且未检出地面缺口时，允许保护性返航。按 H 也能提前返航。上述情况保持 `PARTIAL_UNRESOLVED`。绕圈、经过起点和雷达任务终态不触发成功。
- 返航另限 180 秒，目标为起始 FAST-LIO 位置，不要求恢复原航向。按原 12 cm 规划容差搜索，正向直达受阻时可尝试斜向接近。进入 15 cm 后至少停稳 0.6 秒，核对速度、零命令和接触。只有正常视觉完成、返航复核通过、停稳并收到无碰撞无跌倒的物理报告后，运行才为 `MISSION_COMPLETE`。保护性返航也可 `home_reached=true`。GUI 保持窗口时，最终物理报告在退出时写入。手动接管取消返航，Esc 直接退出。

每秒追加 `mission.jsonl`，每 45 仿真秒更新 `camera_checkpoint.npz` 以便中断诊断。检查 `exploration.json` 的 `coverage`、`camera_at_return`、`return_home`、`latest_camera_targets` 和 `run_state`。相机证据与目标掩码分别在返航触发时和最终保存。详见[实验记录与复现](tests/camera_audit_results/README.md)和[相机覆盖契约](tests/CAMERA_COVERAGE_CONTRACT.md)。

## 历史雷达视野入口：前向走廊巡航（不再默认前后往复）

最新控制将前向约束放进guidance/A*和跟踪器，预取从当前已承诺路径的**终点**规划，不再从旧位置挑一个随后落到机身后方的目标。新旧路径带版本号，接管/阻挡后旧结果作废；确认占据冲突只停车，不再屏蔽源命中执行未经逐帧检查的后退。

开阔长直道请求**0.25m/s**，接近障碍、低顶和转弯请求0.15m/s，纯转向≤0.20rad/s。不是把旧包络速度上限硬改：新的[独立巡航标定](tests/cruise_results/README.md)保留旧包络和全部余量，273盒、独立验证2,571,250个完整AABB通过；实际均速约0.255m/s。停车检查覆盖1.20/1.12秒，真实占据、未知和支撑仍逐扫描检查。包络宽0.602m，**不能穿0.514m窄缝**。

更快版600s完整GUI覆盖复测已通过独立验收：外表面99.944%、自由空间99.996%、地面重复观测99.915%，0异常接触/跌倒、0自动倒车。0.25m/s指令累计104.7s；末段仍有162.7s选点等待，在线自动结束与全局最短尚未解决。详见[本轮完整数据](tests/CRUISE_FORWARD_RESULTS.md)，不能把有限参考通过率当作任意布局保证。桌下窄模式仍独立试验未启用；要穿越必须同时满足新模式姿态/包络和在线感知，不能仅因看起来能过就忽略桌腿。

## 历史覆盖验收：在线收敛仍待完善

**旧版900s完整GUI试验曾过离线验收：外表面99.96%、参考自由空间100%、地面重复观测99.98%，0异常接触/跌倒。在线仍以预算结束的PARTIAL收尾，尚未实现可靠自主判断扫完。** 之前GUI试验曾失败（外表面93.16%、地面93.19%），失败记录保留，不能保证任意运行/布局均通过。 在原办公室、0～2.5m高度和10cm观测尺度下，已有一次完整自主闭环通过独立离线验收：**外表面99.47%、真自由空间99.99%、地面重复观测99.71%，异常接触/跌倒0**。使用真实MID扫描与FAST-LIO2；参考真值只用于结束后独立评价，没有给规划器画固定路线。

```bash
bash start_view_coverage.sh
```

当前复测默认900秒仿真预算，不再先原地360°，边走边扫描（历史全景版本的通过样本与新版分开记录）；键盘接管、T重试、P保存、Esc退出与窗口保留不变。完整方法、失败实验、重现和局限见[视野覆盖验收报告](tests/VIEW_COVERAGE_RESULTS.md)。

**这不是连续绝对100%或看穿实体柜子。在线自动完成仍未认证**：在线literal volume账本保留柜内UNKNOWN，该通过运行最终因保守地图冲突停车，仍为PARTIAL；独立评价另记OFFLINE_SIMULATION_VIEW_COVERAGE_VALIDATED，二者不混淆。退出仿真后可以独立复核：

```bash
python tests/verify_view_coverage.py mapping_output/<本次时间目录>
# 已随工程保留的验收样本：
python tests/verify_view_coverage.py tests/view_coverage_results/20261226_000943_631186
```

## 原自主探索入口与研究基线

“走一段后无安全视点并自动退出”的修复和实测对比见 [PLANNER_FIX_RESULTS](tests/PLANNER_FIX_RESULTS.md)。修复版已在同场景60s预算下持续选点推进，最大估计位移7.916m，无异常接触；不是简单缩小安全包络。交互运行正常结束/部分完成后保持窗口和地图，T重试；`--exit-on-finish`或headless/demo才自动退出。

路径/控制与覆盖复测见[ROUTE_COVERAGE_RESULTS](tests/ROUTE_COVERAGE_RESULTS.md)。它记录旧版原地转圈/782目标问题、新版预取与0°启动A/B，以及桌下安全边界；当前不声称全局最短。

卡顿优化见[性能实测](tests/PERFORMANCE_RESULTS.md)：体素更新约2.1×加速、几何精确缓存、独立进程重规划。独立双窗口测试中，同样约20.2s仿真由约41.4s墙钟降至20.3s（接近实时），主tick最慢由3.58s降至56ms；真实GPU渲染FPS需以当前显示环境为准。旧运行进程不会自动加载新代码，必须退出后重启。默认`async_selection=true`，覆盖报告2Hz但实时碰撞检查仍逐扫描执行。

自主探索实现及严格限制见 [exploration/README.md](exploration/README.md)。它使用 FAST-LIO2 估计位姿和点云，支持三维净空、桌下候选区域、朝向相关扫掠检查、观测证据和部分完成状态；不会使用办公室 XML 真值规划，也不会把桌子语义直接当作整块禁入。当前默认严格模式可能在MID-360近场未知体积处停住，这是保守正确行为。实验模式的邻域插值只为研究启动，不能用于实机安全判定。

```bash
# 先离线确认当前出生点声明的局部起步净空（改变场景或起点后必须重验）
MUJOCO_GL=egl python tests/test_start_prior_clearance.py
# 仅给定固定起点小区域，之外保持严格观测；不使用全局自由空间插值
bash start_exploration.sh --headless --unpaced --duration 24 \
  --exploration-config exploration/office_start_prior.json
```

新增[实测分模式多层包络](tests/body_envelope_results/README.md)和[固定起点先验](exploration/start_region.py)：先验不是机器人自行观测结果，不跟随机器人，不计覆盖。旧`office_assumptions.json`仍可用于研究全局邻域插值的影响，但不建议把其推断当作安全或观测证据。

旧入口的严格整柱自由体积97%与新版视野验收不是同一个目标，前者仍未作为整房成功演示。每份报告明确区分固定任务、特定Manhattan假设下的上墙范围推断和临时观测范围；未达标、未决或超时仍输出`PARTIAL_UNRESOLVED`。除了[固定路线物理穿桌](tests/underdesk_results/README.md)，也新增了[严格未知+多视点观测+固定起点先验的门控穿桌基线](tests/underdesk_start_prior_results/README.md)：在oracle定位和独立预扫条件下整机走过桌北边，不能冒称从零在线自行取得补扫位并完成FAST-LIO全闭环穿桌。

## 改布局与复验

[build_office.py](build_office.py) 顶部控制桌子、座位、显示器和房间尺寸，`storage()` 放置柜子，`build()` 设置相机。更新尺寸时也要检查其余家具位置、地面纹理尺寸、地图边界、起点与路线。生成操作覆盖环境 XML 及贴图，不改机器人。

```bash
python build_office.py
python check_office.py                      # 无需渲染：加载、点云、接触、5 秒站立
MUJOCO_GL=egl python check_office.py --render --export-map
```

[check_office.py](check_office.py) 的测试基于当前场景。带 `--render` 时对照光轴深度和独立射线，并按标定矩阵重投影雷达点；带 `--export-map` 时输出地图与路径坐标。交付时的[传感器对照图](previews/sensors.jpg)与[投影图](previews/projection.jpg)中，首帧共 2,134 个雷达点投进相机画面，2,047 个点与对应像素的光轴深度相差小于 3 cm。投影图只显示通过此深度筛选的点；由于雷达与相机视点不同，物体边缘可能存在遮挡。该指标检查仿真几何一致性，不代表实机测距误差。说明拼图和投影图为交付快照，不随重建自动更新。

## 机器人来源

使用本机 `My_unitree_go2_gym/resources/robots/go2/go2` 的 MJCF 和 16 个 OBJ 副本。保留 `base_link`、原关节、阻尼、足端和 12 个力矩执行器（FL、FR、RL、RR，每腿 hip/thigh/calf），调整初始位置与站立帧、移除原关键帧非零力矩，添加两个传感器总成。对应 [MuJoCo Menagerie Unitree Go2](https://github.com/google-deepmind/mujoco_menagerie/tree/6da8b971844845de6ab27315aacc3a3fea4ddb8e/unitree_go2)，原机器人资源许可见 [robot/LICENSE](robot/LICENSE)。
