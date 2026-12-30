# 三维净空与覆盖判据：研究版实现（仅 MuJoCo）

## 覆盖优先：传感器视野验收

使用[office_view_coverage.json](office_view_coverage.json)与根目录[start_view_coverage.sh](../start_view_coverage.sh)。新的视野账本不要求柜体内部同时是free地面，分别保留measured free/return、可证closed-shell material与unknown。物理观测尺度10cm，导航5cm严格未知不变；默认前向移动扫描、不再固定360°，未访问的已验证安全视点和地面端点缺口可触发补扫，不把预测或访问次数当观测。

原场景一次600s自主闭环通过独立离线验收：外表面99.47%、真自由空间99.99%、地面重复端点99.71%，无异常接触/跌倒。详见[完整报告与局限](../tests/VIEW_COVERAGE_RESULTS.md)。**在线raw-volume仍PARTIAL、在线自动完成尚未认证；离线验收单独标记，不重写在线状态。** 柜内不可见材料与天花不在“已经看见”的声明中，没有证明连续绝对100%或全局最短/零停顿。

[observable_coverage.py](observable_coverage.py)与[view_audit.py](view_audit.py)是有完整证据契约的条件离散视点证书；预算不够、unknown/unsupported未决均不签名，当前尚未作为生产自动完成的已认证入口。

## 无安全视点与自动退出修复

[最终实测对比](../tests/PLANNER_FIX_RESULTS.md)：原现场约44.5s、最大估计位移1.86m时因无视点结束；修复后同配置在显式60s预算内推进到最大估计位移7.916m，62.43s结束，无非正常接触或跌倒。预算结束是partial，不是整房覆盖完成。普通GUI现在保持窗口，不会因此自动退出。

最新修复不是放松全局包络或允许未知通行。当前位姿地图冲突、搜索预算不足、采样目标暂时无解分别报告，不再一律解释成“没有安全补扫视点”。[诊断报告](../tests/candidate_diagnostics_results/README.md)记录原现场仍有52个候选位置，但当前包络被一个低位占据格阻挡，旧逻辑导致所有路径在起点失败。

- 精确起始朝向的Hybrid A*不再强制先转到全局45°网格；每条实际返回边仍做三维扫掠检查。计算预算受限时返回`SEARCH_INCOMPLETE`，不是不可达证明。
- 端点检查与A*次数分开计数、分页重试；不是前10个不合法端点就放弃。候选收益按可执行时间计价，纯转向不追赶轻微漂移前的位置，长转向不会被固定18秒超时提前取消。
- 当前姿态地图冲突不会清障或给所有目标拉黑。冲突记录包含完整3D证据、单次命中历史与最近扫描，RViz可订阅`/exploration/conflicts`查看。
- 孤立低位单次命中只在已有真实自由证据、多帧精确光线穿越反证、时间/位置基线、同列真实地面等门槛全部成立后允许撤销；结构、多帧确认占据、未知不因此删除。默认直接构造VoxelMap仍关闭此功能，Explorer显式启用且保留raw_hit_history。
- 只限严格单hit、完全位于前方tracking-halo的冲突，可在显式停稳/零命令/无接触后尝试沿已走历史低速倒退重观测；不向前穿障、不转向、定位/模型/yaw/竖向余量不减、已确认/侧后方/机身冲突拒绝，原始地图不改写。
- **普通GUI运行达到覆盖终态或部分完成后停车待命，不自动关闭窗口**。可手动补扫，按`T`显式重试（保留地图、存档前一次结果，重新计本次时限）。`--exit-on-finish`、`--headless`或`--demo`才自动退出；真正异常保护仍中止。

## 推荐前向巡航：方向一致与已测提速

最新修复、提速证据和桌下失败边界集中在[CRUISE_FORWARD_RESULTS](../tests/CRUISE_FORWARD_RESULTS.md)。不要将旧的0.15m/s反向路径策略或历史900秒覆盖率当作本次0.25m/s版本的验收。

当前`office_view_coverage.json`选用[独立巡航包络](cruise.py)，不是旧general_slow提速覆盖：开阔纯前进0.25m/s，近障碍/转弯0.15m/s，纯旋转≤0.20rad/s；包络从旧0.573m扩大到0.602m，独立RAW验证通过，原定位/模型/跟踪/航向余量不减。混合arc不启用。

搜索/guide/起点连接/跟踪器均前向；新预取从当前路线终点规划，实际当前位姿的未知自重叠授权不会跟随预测位置。epoch令旧预取在manual/blocked后失效，路径交接先检查最新地图，不能因prefetch得到一条旧反向路线就倒回去。推荐控制遇confirmed occupied保持安全停，不屏蔽hit撤退。安全局限、历史失败和新GUI状态见[运动报告](../tests/ROUTE_COVERAGE_RESULTS.md)。

## 历史路径与控制优化（覆盖优先）

覆盖优先运行的路径/控制复测见[ROUTE_COVERAGE_RESULTS](../tests/ROUTE_COVERAGE_RESULTS.md)。旧配置会先原地转约360°，随后因单目标串行规划产生大量等待；新配置默认不做静态全景、提前规划下一目标，并在当前地图上重验证预取路径，A/B短测显示零/次阈值控制从92.8%降到5.4%、有效运动约94.5%。这不是全局最短证明。

在线观测到的上方回波/地面支撑走廊会有偏好，可涵盖桌下候选，但不读取桌子真值；general_slow完整包络和未知检查仍逐边执行。若当前位姿与新确认occupied重叠，推荐前向配置保持停车，不会删障碍或硬闯。

## 卡顿优化与性能

[详细测量与复现](../tests/PERFORMANCE_RESULTS.md)：默认重规划通过[spawn独立进程](async_select.py)运行，只接收实际观测快照，不fork ROS线程。主进程逐扫描按**当前地图**做当前位姿和停车horizon安全检查；后台结果不直接授权速度，过期起点被丢弃。地图、包络精确优化不降低ray数、分辨率、margin或未知规则。覆盖报告评估2Hz，接近完成STABILIZING时恢复逐帧复核，fault/timeout即时检查。

独立MuJoCo+RViz双窗口对比：约20.2s仿真从串行41.4s墙钟改善到异步20.3s；tick最大阻塞3.58s→56ms，键盘接受测试约11.8ms。Xvfb测试不是物理GPU屏幕FPS保证。`exploration.json`新增performance及candidate_worker耗时，physics_evaluation.performance记录仿真/墙钟比。旧进程需要退出并重启才生效。

## 当前验收边界——先读这一节

本目录实现了**可执行、可复测的首版**，不是已经验证可一键完成整个办公室的产品：

1. 三维射线占据/自由证据、真实地面端点支撑、朝向相关矩形及实测多层并集包络、路径扫掠检查已实现；桌面不再被压成整块实心桌子。
2. 观测证据、重要盲区、连续稳定窗、未知边界拒绝完成、`PARTIAL_UNRESOLVED` / `ABORTED` 已实现并有单元测试。
3. 在线链路只读取 FAST-LIO2 的点云与估计位姿，控制现有12关节CTS步态，支持键盘接管；不从场景 XML/家具真值生成路径。
4. 默认严格模式会因起点传感器近场盲区**保持站立并部分完成**。这是保留未知的结果，不是演示全覆盖成功。
5. 实验配置额外使用邻域插值和水平连续地面假设，可以产生短程自主运动，但未证明这些假设对所有家具/坑洞有效，不可用于实机安全控制。
6. 原办公室穿桌实走已经单独验证；它是固定测试路线的物理实验，**不是在线探索器自主发现并走通该路线**。当前0.80×0.50m保守包络及体素量化可能拒绝这个仅0.514m宽的通道，不能为让测试通过而缩小全局包络。
7. 可选增加了上部墙体的Manhattan矩形范围推断，但它仅在明确的轴对齐单层房间、无高大内隔断等假设下有效，不是通用语义房间识别。实体体积重建、探索后返航与整房间97%尚未验收；默认仍不信任未知范围。

实现借鉴 [SCAN-Planner](https://github.com/wuyi2121/SCAN-Planner) 的三维净空与朝向相关整机碰撞思想，但使用的是矩形/标定多层包络 + 八朝向 SE(2) 格点搜索，不是上游双圆柱膨胀 + B样条优化器，未集成或宣称复现原论文全部算法。

## 后续改进：分模式包络与固定起点先验

- [body_envelope.py](body_envelope.py) / [EnvelopeVoxelMap](envelope_map.py)采用原34个机器人接触基本体、实际步态状态的解析外包并集，不再把高处侧向空隙和所有矩形角部都视作机身。模型含每侧跟踪15mm、定位10mm、采样/模型5mm、1°航向及30mm竖向余量。低速直行与一般慢速动作分开；一般模式不能进入0.514m窄通道，低速模式也禁止转向/侧移。详见[包含证书](../tests/body_envelope_results/README.md)，仅为经验状态集及误差预算验证，不是任意状态保证。
- 新模式会约束键盘及自动指令到模型的验收速度，旋转、侧移与前后行走不混合；原矩形入口的键盘行为不变。改变机器人、传感器几何或控制器后，生产入口的[源哈希校验](body_envelope_manifest.json)会拒绝复用旧模型，需重新标定。
- [已知起点区域](start_region.py)是**明确提供、固定在世界坐标中的局部先验**，不跟随机器人，不写入实际地图，不计覆盖；不是雷达“没有看到障碍就算空”。[office_start_prior.json](office_start_prior.json)给当前出生点声明半径0.8m、高0.7m的平坦净空区域，保持全局自由插值为0、支撑邻域0.12m。[离线场景验收](../tests/test_start_prior_clearance.py)独立检查该声明，不能把该测试当作在线家具地图输入。改变出生点或家具后必须重新确认，不能盲用此先验。
- 实测该固定先验配合多层模型，能从起点走出超过2m，并未把整个办公室的未知空间当成自由。后续区域仍依赖实际观测，遇未确认空间仍停。
- [boundary.py](boundary.py)只使用2.20–2.48m上部占据证据提取四条轴对齐外墙；要求四边跨度/票数、稳定时间和观察者平移基线。历史受支持的外边界不因更强的内凹窗面而缩小，新的向外扩展会重置确认。启用此方法代表接受Manhattan/家具低于该高度带等条件，不适用于任意高隔断或非矩形房间。
- [box_union.py](box_union.py)对严格UNKNOWN自重叠做分区包含证明，只豁免未来包络与未知体素相交的部分确实被当前已授权包络包含的情形，不靠非凸并集的角点采样。此证明不把未知改成free。

在**已确认起点小区域**的当前原场景中，可以复测无需全局自由插值的版本：

```bash
MUJOCO_GL=egl python tests/test_start_prior_clearance.py
bash start_exploration.sh --headless --unpaced --duration 28 \
  --exploration-config exploration/office_start_prior.json
```

[近场诊断](../tests/nearfield_results/README.md)也验证了当前近水平D435i：即使加入完整理想RGB对齐深度，未来5cm新增扫掠部分仍未补齐；不能以为接入相机就解决了安全启动。原生IR标定和真实深度空洞也未由该理想诊断覆盖。

### 条件性桌下门控成功基线

[新测试](../tests/test_underdesk_start_prior.py)与[完整报告](../tests/underdesk_start_prior_results/README.md)验证了：2.5cm体素、全部low模型余量、严格UNKNOWN、固定小起点先验，加两端独立多位置真实射线预扫后，实际CTS逐5cm授权，整机穿过桌北边，进度2.404m、最小顶部96.767mm、无非正常接触。先验临时叠加后恢复raw证据，不计覆盖；仅入口20帧仍会拒绝。这是oracle定位/独立预扫的感知与运动基线，不是“在线探索器从零自行取得补扫位并用FAST-LIO穿桌”的成功记录，也没有继续走到原固定y=-.50目标。

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 python tests/test_underdesk_start_prior.py
```

## 运行

在工程根目录、带图形桌面的终端：

```bash
bash start_exploration.sh
```

默认加载 [config.json](config.json)，保留未知高度空间。等待 `READY`；严格模式自动前进被拒绝属于当前预期。可以手动收集数据，或进行短程实验：

```bash
# 显式启用平坦静态办公室研究假设，非实机配置
bash start_exploration.sh --exploration-config exploration/office_assumptions.json

# 无窗口复验，按仿真时间限制时长；不是达到该时长就完成覆盖
bash start_exploration.sh --headless --unpaced --duration 16 \
  --exploration-config exploration/office_assumptions.json
```

- `T` 切换自动/手动；方向键/WASD/QE 任一行走键或空格会接管到手动，松开后保持手动，需再次按 `T` 才恢复自动。
- `1/2/3` 跟随/俯视/D435i，`P`保存地图，`Esc`退出。**手动接管保留原键盘功能，不等于自动安全检查对手动指令进行过滤。** 请勿撞家具。
- ROS仍隔离在本机独立域，入口为 [start_exploration.sh](../start_exploration.sh) → [mapping.bridge](../mapping/bridge.py) → [ros.py](ros.py)。只发布模拟数据，无实机SDK调用。
- 自动控制采用仿真流背压：ROS规划较慢时，物理时间暂缓，而不是继续应用过期速度。这是仿真同步，不是实机实时性证明。自动速度超过0.45s仿真时间未刷新会置零；估计几何超过1s未更新、位姿跳变/高度姿态异常则中止。

## 文件与算法

| 模块 | 功能 |
|---|---|
| [voxel.py](voxel.py) | 默认5cm、20×20×2.7m固定三维体素窗口；射线止于回波，不清除历史占据；地面端点支持 |
| [search.py](search.py) | 八朝向A*，前进、倒退、原地转向原语；整段扫掠验证及局部预测速度检查 |
| [planner.py](planner.py) | 候选观察位、受遮挡的真实倾斜MID-360方向子采样收益、短安全前缀推进、失败目标冷却 |
| [coverage.py](coverage.py) | 观测帧/多视角证据、可靠覆盖率与未知连通区面积/可容纳圆约束、稳定/部分完成/中止 |
| [ros.py](ros.py) | 同时间戳点云/估计位姿配对，显示与控制接口、结果保存、失效监控 |
| [config.json](config.json) | 严格未知策略：不向外推自由体素；支撑邻域0.12m |
| [office_assumptions.json](office_assumptions.json) | **实验用**自由证据邻域及0.5m支撑外推，必须了解下述假设 |

只支持当前水平办公室。地面使用重力摆正后的 `z=0`，尚未接入通用斜坡/台阶地面估计。机器人包络为相对地面 `.06–.65m`、机身XY半长`.40m`、半宽`.25m`，不支持主动蹲伏。名义4个脚点附近有地面证据才能前进，但这不是完整落脚点规划；低矮绊脚物、负障碍、动态障碍及定位漂移仍有限制。持久占据不自动清除，能保留细腿，也会保留SLAM误差产生的ghost。

当前位姿的未知自举仅是“当前保守包络已处于无碰撞状态”的模型假设，**不是对矩形每个角落的实测自由证据**，不会写入地图或提升覆盖；已知占据始终优先拒绝。它也不会自动证明未来位置安全。

### 规划假设与实际覆盖严格分离

实验模式对`free`证据构造临时规划副本做±0.15m立方邻域最大滤波，实际是 L∞ 范围（对角最大约0.26m），**不是无条件安全的插值**。它可能把墙侧或高处射线附近的未知体素推断为空；实际已占据体素仍阻挡，但未知障碍不能因此被排除。0.5m支撑邻域可能跨越没有回波的地面缺口，不能用来证明无坑。此配置只用于平坦静态仿真研究，默认不启用。

临时副本绝不写回实际`hits/free/support`，不参与覆盖计数。覆盖格需历史碰撞高度列已真实观测为空，并在**当前帧有实际地面端点**，才能累计一次可靠观测；不能把累计地图每收到一帧就重新当作看过。一般需要3个不同时间帧；有上方结构的区域另需0.4m空间基线。只在原地旋转不满足平移基线。

收益评估使用真实安装外参和扫描库子采样，在三维体素中遇首个占据或未知即截断，计首次未知投影带来的潜在收益，不把桌后整片未知面积直接算成可见。它是离散近似，不保证预测收益等于执行后获得的覆盖。

### 覆盖完成与任务范围

成功是**合取条件**：可信范围、可靠覆盖≥97%、未知连通区≤0.15m²、剩余未知容纳圆直径<0.30m、无有意义安全可达补扫视点，并稳定5s。超时只会部分完成；故障中止；返航不属于当前实现。

`task_bounds=[xmin,xmax,ymin,ymax]` 是可以由用户提供的任务边界，坐标必须是本次FAST-LIO重力摆正的`world`系，不是原MJCF世界坐标。范围必须完整落在体素窗口，超出会明确报错，不静默裁掉分母。只有确实信任此任务范围时才能设置`boundary_trusted=true`，不能为得到完成结果而启用。

默认`task_bounds=null, boundary_trusted=false`：用已观测地面的范围输出**临时范围内的诊断比例**，不是整房间覆盖率。范围只扩不缩，无法通过删除难达未知提高结果。没有自动将“桌子投影”排除；当前 `solid` 全零，尚未由传感器确认实体体积。因此统计更保守，不能把长时间不收敛直接解释成房间没有探索完或失败目标可删除。

## 输出与可视化

每次运行仍写入 `mapping_output/<时间戳>/`：

- `exploration.json`：覆盖状态、分母性质、拒绝原因、假设、目标、估计路程、接管事件、物理接触评估。
- `exploration_map.npz`：实际支撑、可靠观测、障碍/上方结构、任务mask和估计轨迹。未存为可靠观测的推断格不会变白。
- `world.pcd / fastlio.pcd`：FAST-LIO地图，与原入口相同。

RViz新增 `/exploration/path`、`/exploration/goal`、可选 `/exploration/observations`；后者灰色未知，深色障碍，浅色为真实观测诊断，不是静态真值地图。`/exploration/status` 为JSON状态。检测物理碰撞/跌倒来自仿真验收旁路，只会停机/记失败，不为规划提供物体位置或绕行提示。

## 复测

```bash
PY=$HOME/miniconda3/envs/unitree-rl/bin/python
OPENBLAS_NUM_THREADS=1 "$PY" -m unittest \
  exploration.test_voxel exploration.test_coverage \
  exploration.test_search exploration.test_planner -v

# 真实关节、原场景穿桌再倒退；这是物理固定路线验证，非自主探索
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 "$PY" tests/test_underdesk_mujoco.py

# 真正使用FAST-LIO估计的端到端检查（严格 / 实验）
"$PY" tests/test_exploration_integration.py
"$PY" tests/test_exploration_integration.py --experimental
```

[原桌下实走报告](../tests/underdesk_results/README.md)及[轨迹与净空JSON](../tests/underdesk_results/report.json)区分了物理可行性和在线可证明性。所有实现、依赖源码与测试都在本工程，未修改原实机工程。当前不建议启用整房间无人值守自主探索；后续重点是近场感知/初始化、完整三维实体与边界提取、动态误差预算，以及经实走标定的分模式包络，而不是降低未知和完成阈值。
