# 修复：走一段后误报无安全补扫视点并退出

## 原现场与根因

原现场 `mapping_output/20261225_211358_299648/exploration.json`：约44.5s停止，最大估计位移1.8603m，可靠覆盖13.446%，`unresolved_without_safe_viewpoint`。原现场仍有52个候选位置，当前包络被[246,199,5]低位占据格阻挡；所有路径在start就失败。原3D时间证据未保存，不能凭稀疏显示PCD断言ghost。

修复的具体问题：

1. 当前地图/包络冲突与候选耗尽不再混淆，不据此给所有目标黑名单。
2. 端点预算与A*预算分开，分页查看剩余候选，不因前10个无效端点就认定无解。
3. 保留实际起始朝向的Hybrid A*，不强制初始原地对齐45°格点；路径父节点不可变，所有实际边都做扫掠验证。
4. 无目标时清掉旧follower路径，避免状态说无目标却执行旧路径。
5. 纯转向不追赶轻微漂移前的XY，偏移超过.25m才停机重规划；前/后方向取规划原语，转向有滞环；路径时限根据距离/角度计算。
6. 信息收益按执行时间计价，避免把低速机器人180°旋转当成极小代价。单次搜索墙钟预算默认.30s，预算不足明确pending，不是假不可达。
7. 单次低位孤立占据的撤销必须有>=3帧旧free、真实地面、多后续独立光线精确穿越/延伸、空间基线、时间等反证；confirmed或结构拒绝此路。原始命中保留。不按年龄或二维投影删占据，UNKNOWN仍拒绝。
8. 前向tracking-halo的低速历史倒退恢复有独立14项约束测试；不减loc/model/yaw/vertical预算，不前闯，不删hit。**本次最终60s运行没有触发该恢复，所以不能说其已在真实现场执行验证。**
9. 普通GUI探索完成/部分完成改为HOLD，不关窗。WASD可接管，T显式重试并保留地图/前次结果。headless/demo/--exit-on-finish仍退出，真实异常保护保留。

## 闭环对比（非真值规划）

修复后现场 `mapping_output/20261225_220008_442072`，同一个原办公室、同一套Go2/传感器/CTS与`office_start_prior.json`，只显式将本次探索预算设为60s。

| 指标 | 原现场 | 修复版 |
|---|---:|---:|
| 实际停止时刻（仿真） | 约44.5s | 62.43s |
| 最大FAST-LIO估计位移 | 1.8603m | **7.9164m** |
| 可靠覆盖（本次统计域） | 13.446% | **28.667%** |
| 原时刻之后非零前进命令样本 | 无 | **161个0.1s样本** |
| 退出原因 | 无安全视点判据 | **显式60s预算耗尽** |
| 非正常接触/跌倒 | 未见 | **0 / 0** |
| 物理步 | — | **31,215** |

修复版在45.8s、50s、60.5s仍为EXPLORING并产生新目标、前进命令，没有`unresolved_without_safe_viewpoint`。最终为`PARTIAL_UNRESOLVED`是因为测试预算耗尽，不是已经完成整房覆盖，也不是放宽覆盖目标。

最终选择统计：75个候选位置、300个位置朝向组合，21个gain-pass端点全部检查，2次A*达到计算预算，其余因已知障碍/未知拒绝，然后采用经过同一三维扫掠检查的短观测前缀。该状态标记`SELECTED_PROBE`，不宣称全局路径搜索已穷举。

仍保留：全局free插值0m、真实地面支持邻域.12m、严格未知、标定general0.5732m包络、起点固定声明先验（不是观测且不计覆盖）。没有读取家具真值规划，没有缩小包络让它通过。

## 实际图形界面检查

- `tests/test_finish_hold_desktop.py`在独立Xvfb真实打开MuJoCo/RViz，第一次partial后窗口仍开，W可手动前进，T开启第二次attempt，第二次partial后仍开，最后Esc才退出。`tests/finish_hold_results/result.json`记录两次终态及contact/fall为空。
- `tests/inspect_autonomy_desktop.py`只让机器人自动运动、没有人工方向键，打开并检查MuJoCo/RViz实际画面；成功现场`mapping_output/20261225_215835_023513`。`tests/planner_visual_results/result.json`与截图保存输出。截图只是有限时间的可视检查，不替代60s接触审计。
- 生命周期/ROS失效边界测试验证HOLD不发X，显式batch结束发X，T重试不清观测、记录前次结果，几何超时与初始无几何仍ABORT。

## 复现

```bash
cd /mnt/newdisk/go2_exp
bash start_exploration.sh --exploration-config exploration/office_start_prior.json
# 想做自动退出的对比试验：
OFFICE_DOMAIN_ID=115 bash start_exploration.sh --headless --unpaced --duration 60 \
  --exploration-config exploration/office_start_prior.json
```

交互结束显示HOLD后，按T是重新尝试，不代表前次partial变成完成；真正撞击、跌倒、定位异常不会被这个HOLD逻辑掩盖。

未证明的内容：任意随机起点/随机家具下无停滞、整房97%、自动安全穿桌与返航、实机安全。若再次停下，新版本报告包含selection counts/current_conflict/evidence及conflict_NNN完整3D快照，能区分具体根因，而不是只看到“无视点”。
