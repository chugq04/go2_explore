# CPU阻塞卡顿：测量、优化与边界

## 根因

用户现场正在运行旧进程，`mapping.bridge`长期占用约98%单核；GPU有负载但自主规划、体素更新、CPU射线不会自动迁移到GPU。主要卡顿是ROS回调同步执行候选搜索、长时间没有给仿真新命令，原背压机制冻结物理时间。不是简单的显卡没用。

## 保持语义的计算优化

- [voxel精确对照](performance_voxel/README.md)：真实原办公室MID360/3，5cm/400×400×54，旧update中位75.603ms/p9578.298ms，新35.895ms/p9536.647ms，2.106×。没有减少ray或改变batch计数；hits/free/raw_hit_history/free_scan_counts/support/height与全部metadata逐元素/递归相等。
- [包络查询精确对照](performance_queries/README.md)：预计算不变参数、XY SAT批量计算、exact-pose几何缓存、严格自重叠几何缓存。缓存不量化yaw/phase，不缓存碰撞判定；map occupancy每次实时读。重复clear查询1.060ms→.035ms，重复15cm段8.522ms→.377ms。随机完整cells数组顺序、first blocker和recovery reduced-copy均对照旧参考相同。
- [async_select.py](../exploration/async_select.py)：spawn独立进程（不fork ROS/DDS线程）对实际观测快照选点，只有一个inflight请求。结果只携带路径和统计，主进程每帧仍按最新地图、实际位姿检查当前状态与完整停车horizon；旧快照不能直接授权速度。起点偏移超过.25m/heading.30rad则弃用重算；碰撞或unknown仍停。
- 覆盖面积/盲区几何降为2Hz报告评估，而不是每10Hz扫描都跑大unknown EDT；空间分辨率、阈值不变。进入STABILIZING后每帧检查最新证据，fault/timeout立即检查，不能通过缓存跳过完成稳定性要求。

## 有MuJoCo + RViz窗口的调度A/B

`tests/test_performance_desktop.py`在同一独立1920×1080 Xvfb桌面依次运行。两组都已使用优化过的体素/几何，不冒充与最早未优化版严格全量A/B；对比的是串行10Hz覆盖调度和异步2Hz覆盖调度。相同ray数、5cm空间分辨率、包络/碰撞/UNKNOWN规则和18s探索预算，均无非正常接触/跌倒，均partial（非整房覆盖成功）。

原始数据：[desktop_comparison.json](performance_results/desktop_comparison.json)。

| 指标 | 串行调度 | 新异步调度 |
|---|---:|---:|
| 模拟器墙钟时间 | 41.411s | **20.338s** |
| 对应仿真时间 | 20.280s | 20.200s |
| real-time factor | 0.490× | **0.993×** |
| 控制/规划tick中位 | 29.260ms | **9.465ms** |
| tick最慢一次 | 3578.221ms | **56.265ms** |
| tick p95 | 37.642ms | **30.573ms** |
| observe中位 | 48.217ms | 47.337ms |
| 渲染p95 | 41.623ms | 38.850ms |

后台本轮候选搜索仍可需0.58s或更久，但不会阻塞主ROS控制回调。等待新候选时停车采集/显示仍继续，不把“等待搜索”说成不可达。Xvfb软件渲染测试不是用户物理GPU显示器的FPS保证；这里real-time factor衡量物理时间推进，不是画面60FPS。

## 键盘接管

`tests/test_performance_takeover.py`在后台候选正计算时用XTest向**独立测试桌面**注入W，GLFW确认接管stdout端到端约 **11.84ms**，simulator real-time factor **0.997×**，无异常接触/跌倒。原始：[takeover_latency.json](performance_results/takeover_latency.json)。此数字只测键盘事件接受，不代表关节执行或实机网络延迟。

## 用户现场复盘：为什么会原地转圈/走后停

`mapping_output/20261226_194651_818149`记录了用户描述的旧行为：`initial_panorama.actual_radians=6.2449`，约先原地转一整圈；随后产生782个短目标，worker常见9秒级等待，最终长期`candidate_search_budget_pending`，只到约63.3%在线literal view账本。它是旧配置/旧调度行为，不应与新入口混用；旧进程不会热加载。

新入口把初始全景改成0弧度，移动中采集MID扫描；prefetch在当前目标剩0.75m时提前选下一目标，并在最新地图重连/逐边复核，减少到点再停。短A/B `mapping_output/20261226_200546_130387`在122.5s内无原地全景， goals=11、最大位移约6.99m、实时因子1.017；同条件旧短 run `200008_183804` goals=12但配置早一版。历史600s现场`20261226_200837_013748`已收完，地面重复观测未达97%，未作为全覆盖通过。本段为旧策略性能记录；最新方向一致/提速控制见[CRUISE_FORWARD_RESULTS](CRUISE_FORWARD_RESULTS.md)，旧A/B不替代新包络和新GUI验收。

## 覆盖优先的路径/控制改动（最新）

- `office_view_coverage.json`不再默认原地360°全景（`initial_scan_radians=0`）：MID-360在连续移动中持续产生完整转速扫描，避免启动先转约半分钟。需要专门做静态全景时可在副本配置中显式设回正值。
- 活动目标距离小于0.75m时提前异步计算下一目标；worker结果只保存，不抢占当前路径。当前目标到达后，从最新位姿重新连接到预取目标并逐边做最新地图/全机身扫掠验证；旧快照不能直接控制。这样规划等待尽量与当前行走重叠，而不是到点后才停住。
- 已观测且有真实支撑/上方回波的走廊会有轻微路径偏好，可能包含桌下通道；这只是传感器证据分类，不读取桌子真值，也不把上方回波变成可通行许可。路线仍需严格未知、支撑、general_slow包络和每边扫掠检查。
- 若当前位姿原地转向被低位占据格挡，不再在0.3s短搜索失败后马上重复短probe；停滞时可一次使用30s/5000扩展的深SE(2)搜索，从真实当前朝向找“先直走再转”的路线，记录实际终点和终点误差，不宣称精确到达一个被障碍拒绝的目标。此前离线在线地图回放找到33条边全部通过的路线：先沿当前heading前进约0.20m，再转向绕到北侧；没有削安全余量。
- 混合弧线和general→low切换仍不启用：现有状态集RAW包含证书不通过，物理虽稳定不能替代几何包络认证。要丝滑但不安全地混合转弯，不能作为覆盖优化。

## 无窗口吞吐

现场`mapping_output/20261225_223745_272595`，18s预算、20.42s仿真在11.436s墙钟完成（1.786×）；observe中位45.35ms/p9563.07ms，tick中位9.30ms/p9528.94ms，无异常接触/跌倒。不是GPU规划加速；主要是CPU精确优化与多进程调度。

## 运行

旧进程不会热更新，必须按Esc或原终端Ctrl+C退出后重新启动：

```bash
cd /mnt/newdisk/go2_exp
bash start_exploration.sh --exploration-config exploration/office_start_prior.json
```

默认已设`async_selection=true`和`coverage_period_s=.5`。保留`async_selection=false, coverage_period_s=0`可做同步参考诊断，但不建议交互使用。不要同时运行多套旧探索占满CPU；已有实机DDS隔离仍保留。没有为了性能关闭碰撞检查、降低margin、减少默认ray或把未知当自由。

当原场景机器人/家具/起点或硬件变化时，性能和导航路径可能变化。本轮验证是有限时长交互性能，不等于整房97%覆盖或实机实时安全证明。
