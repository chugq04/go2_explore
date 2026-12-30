# 无安全补扫视点问题：调试进行中

## 用户现场

`mapping_output/20261225_211358_299648/exploration.json`：约44.5s自动停止，最大估计位移1.8603m、可靠覆盖13.45%，原因`unresolved_without_safe_viewpoint`。保存二维地图仍有52个候选位置；当前包络被低位占据体素[246,199,5]（world约2.1529,-.0447,.075）侵入。旧现场缺3Dhit/free时间证据，不能凭PCD直接认定该点是ghost。

## 已修改

- `search.py`：精确起始朝向的Hybrid A*，不先强转到45°全局网格；父节点不可变，返回边均实际验证。计算预算受`astar_wall_time_s`（默认.30s）限制，预算耗尽不是不可达。
- `planner.py`：无效端点不消耗A*预算，分页检查而非只看top10；增加当前朝向视点；收益按真实执行时间计价，避免低速机器人无谓180°补扫；目标超时依路径长度和转角时间计算。
- 当前位姿冲突单独`current_pose_map_conflict`，不宣称候选耗尽、不将所有目标拉黑；搜索预算未完成单独hold。失败清理旧follower路径。
- 纯转向原语不追赶厘米级旧XY位置，位移超过.25m要求重规划；前后方向取已规划原语，角速度有滞环避免频繁步态切换。
- 体素新增真实distinct-frame命中/自由历史和稀疏元数据，保留raw_hit_history。可选清理只限单positive且此前>=3帧真实free、低位孤立点、真实同列floor、>=1s后>=4帧实际光线近距离穿过且延伸、传感器基线>=.1m，绝不按age或二维投影清空。confirmed>=2或结构>=3格保护。
- 只对单hit、完全在前向tracking-halo外层的冲突，显式停稳/零命令/无接触后可尝试沿历史路径后退.15~.35m；仅重置tracking，不动定位/模型/yaw/竖向预算，不前进闯障碍，不删hit，unknown和支撑仍检查，终点恢复full包络。
- 新`conflict_NNN_map.npz`保存完整3D证据、最近30真实扫描、轨迹与候选统计，允许之后真实复现，而非猜测。
- 交互运行完成/部分完成HOLD，不关闭窗口；T显式新attempt保留观测与旧结果。`--exit-on-finish`或headless/demo仍自动退出。异常保护保留。GUI关闭后的pending ROS reply不再丢掉最终physics E包。

## 已验证

- 113项单元/回归通过（此后新增改动仍需再全跑）。
- ROS lifecycle测试hold/exit/T retry通过，几何超时与乱序消息测试通过。
- `tests/test_finish_hold_desktop.py`独立Xvfb实际打开MuJoCo/RViz：连续两次partial均不关窗口，第一次结束后W手动可走、T能重试，最后只有Esc退出，结果`tests/finish_hold_results/result.json`。
- `tests/inspect_autonomy_desktop.py`已实际打开/查看自动行走与RViz，最近成功现场`mapping_output/20261225_215835_023513`（16s预算），无异常接触；截图`tests/planner_visual_results/autonomous.png`。

## 当前尚在运行的关键验收

job `bash-9775d67935e34bee`，domain115，现场`mapping_output/20261225_220008_442072`：最新代码（含按执行时间计价和每搜索.30s计算预算），60s探索预算，需收取job_output，检查是否越过原1.86m停滞并持续越过44.5s。早期日志20.8s已正常前进，未再出现current冲突。不得在收取最终接触/跌倒评估前宣称成功。

旧试验job `bash-d5b3cfcb64814eec` / `bash-a2aa8597785d4dc5`已被kill（分别发现转向漂移追踪/无计算预算），不当作最终结果。用户要求自己打开检查再优化；需要继续实际看新长程运动，必要时调整，不能只把退出改成hold就称修复完成。
