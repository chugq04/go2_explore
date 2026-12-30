# 覆盖优先闭环优化：进行中，不是全覆盖验收报告

## 用户当前优先级

用户明确“首要目标应该是实现全覆盖”。当前持久目标 goal-a5dffa98-38b9-4733-aa64-6f6ac87e073a revision2，仍active；允许自行运行/诊断/调整。覆盖和安全优先，必要停车转身允许，最短/丝滑次级。不能以truth规划、降低阈值、把unknown剔除来假完成。

## 已证实旧指标不匹配（非常重要）

见 tests/coverage_feasibility_results/README.md/report.json。

- 旧ground+全碰撞高度free列，solid全0且分母含柜体等，不可能97：保守实体整格下界5.96/89.76m²，所以C<=93.36%。
- 独立137个无静态接触oracle感知位置×3真实MID帧（不是已走路线）共411scan：truefree ray99.32%、旧指标74.48%。新10cm view-bin(.06~1.30m) raw94.69%，剩余5.9525m³中98.2%在物体内部；纯实体完整view-bin证明raw上界96.706%<97。
- 不能靠扩大height稀释柜内unknown。生产新view任务0~2.5m包括真实ground return，依然另外约束重要unknown，不声称天花覆盖。

## 当前代码

- exploration/view_coverage.py：新的view ledger，fine .05m >=3真实distinct scan vote才coarse .10m OR；free/return/inferred/unknown分别统计。closed material仅fine closed occupied shell +26连通外部、无closing、腔体内部有任何free都拒；active confirmed surface自身free/hit并存允许（自然量化），不减UNKNOWN分母、不写导航free。ViewCoverage是literalview-volume账本，不该将柜内不可见unknown误称真实漏看。
- exploration/observable_coverage.py：独立严格的OBSERVABLE_VIEW_COMPLETE条件状态机；不改unknown账本、不宣称WHOLE_VOLUME_COMPLETE。必须有完整固定pose lattice审查、无unknown/unsupported未决、所有safe reachable poses评分完毕、无收益/portal/重要blind、证据hash新鲜、5s稳定。**生产尚未接入此终态，仅模块+22tests。不能只调用状态机假称覆盖完成。**
- exploration/view_audit.py：从在线地图枚举固定网格/8yaw，3D每pose/edge真实验证、查全部reachable view，预算耗尽明确partial；tests/test_view_audit.py 4tests。saved-only CLI tests/audit_view_run.py。25s试旧run：11808poses全部枚举(3612safe/7253occupied/881unknown/62unsupported)，graph未完成1223reachable、scored0，因为耗尽预算；不能签证书。
- 新配置 exploration/office_view_coverage.json：general .5732m，strict5cm map，free interpolation0，fixedstart .8/.7；初始真实估计yaw累计360°安全panorama（~33s，先看再走），grid guidance，new3D信息收益，240/420/600s测试时CLI override。
- planner新视点gain现在是**optimistic NBV预测**，unknown可有潜在后续信息，KNOWN occupied仍遮挡，不写任何actual coverage/free，也不授权运动；修复了第一fine unknown已落入seen coarse-bin时错误零收益而遗漏更远unknown。旧collision-column模式保持firstunknown。tests/test_view_gain.py3cases。
- exploration/guidance.py：在线support+occupied2D guide只提供路线，先尝试有转身余地的大circle，再小circle；每次转向和平移都全3D扫掠验证。现在有verified farthest shortcut，去掉floor support格子锯齿造成的多余停/转，budget不足绝不返回未验证路径。test_guidance3cases。
- search.py follower：到平移端点附近进入heading-settle不再因小漂移追赶旧XY/绕180°；arrival radius按segment length .035~.12m，raw安全horizon仍在。测试近端点角度修正漂移和短段不会原地arrived。
- exploration/global_views.py：新bounded multi-target SE2搜索，可在view真实进展停滞且重新选点时在独立worker触发，预算内返回真正已验证reachable节点中的较高信息视点，避免反复对10个不可达高gain端点A*。不声称global exhausted或最优；self.cfg global_reachable_views=true，stall15s，workerbudget6s。3tests。
- async_select.py 增加_global_search_request分派、snapshot _physical_pose / _prefetch_anchor字段（prefetch**尚未启用**，不要假称已实现连续预规划）。
- ros.py report/finish/abort改用active_result（view配置用viewresult，legacy不变）；new view_evidence.npz保存3D计数/active hit/ground/cellmasks以便复现，source_hashes_at_launch保留版本证据。

## 实际运行与数据

1. mapping_output/20261225_231234_848182：80s预算，初始panorama+旧A*；rawview约63%，无异常接触/跌倒。
2. mapping_output/20261225_231749_443000：240s预算，guided route、旧endpoint；rawview88.7%，121250物理步，无异常接触/跌倒，最大位移~7.1m。初次评价(.06~1.3) reference external surface82.19%、truefree92.10%、ground83.93%；这些不是fullcoverage。
3. mapping_output/20261225_232314_490464：420s预算，endpoint-settle修复，旧guide未shortcut、旧firstunknown gain。rawview92.09%，211250steps，无异常接触/跌倒；末physical(3.209,1.113)，只走到东侧中上部。初次(.06~1.3) refsurface87.77%、free96.74%、ground86.11%，仍明显未达标。
4. mapping_output/20261225_233518_924981：420s预算，大circle/verified shortcuts版，**worker启动时仍旧firstunknown gain，不是最新optimistic/global版本**。rawview94.42%，末physical(-.346,2.708)已进北侧。最终有current conflict_002，physics E仍无异常接触/跌倒（需读JSON确认精确最新fields）。完整3D冲突/扫描快照可用于诊断。不要把94.4报成用户已全覆盖。
5. 正在运行最新：job `bash-f27c82a98a954893`，domain127，600s预算，最新optimistic gain+global multi-target（入口已启动，等job_output拿精确日志路径）。结束后必须读取report、物理接触/跌倒与view_evidence做独立评价；必要时再优化。不要重复同run。

## 当前后台工作

- `bash-f27c82a98a954893`：最新600s自主闭环，仍需收结果。
- `bash-2fc1658456cd418e`：依次用v2 evaluator重算上述3个已完成run的全部声明height .0~2.5，而非初版.06~1.3；结果将覆写各run view_evaluation.json并标evaluation_version='v2_matching_declared_height_band'。必须收job_output。
- child smooth-control：已发新scope tests/test_profile_switch.py / tests/profile_switch_results/。检查一般turn/side→零hold1s→low straight±.15模式切换是否仍被low RAW包含；不改production模型。之前17个arc/diagonal实测都稳定不跌倒但**12/12混合arc越出现有general raw，不能用旧margin顶替**，所以暂未支持丝滑arc。原test_smooth_control+141MB raw samples是离线，可排除打包raw。
- child route-analysis 已failed，但tests/route_metrics.py/route_metrics_results已存在并有数据；可直接使用CLI分析。
- coverage-design已完成，45view+observable tests通过，生产view模块曾与Lead创建冲突，但明确采用其版本，之后Lead修surface barrier并已测；不再编辑生产。

## 独立验收工具

`tests/evaluate_view_run.py RUN`：只用于独立offline评估，从真实oracle扫描reference masks对比surface return bins、actual truefree、actualground。初始已知位姿仅作为eval对齐，不供规划；surface tolerance .075m、free/ground1 finevoxel .05m对齐容差必须报告。v2已匹配production完整declaredheight .0~2.5。不依赖人工画死路线。不能只看一个平均fraction，须处理remaining重要truefree盲区（当前仍>.3m）。

## 测试/尚需

最近新增72/75/88项组合回归均过，async resource_tracker偶有1 semaphore退出warning尚需复核（不应忽略稳定性）。还没全量全安全tests最后一遍，也没在新coverage模式打开RViz GUI；此前性能模式确已GUI过，不能冒称本轮新覆盖完整可视验收。下一轮优先收最新600s + v2独立eval，分析remaining盲区地图/轨迹，解决区域未覆盖原因，再补新GUI与完整证据。

## 23:50后最新验证（接续请优先读）

- v2完整0~2.5m参考重新评价已完成：231749 run refsurface84.512%/truefree95.150%/groundfine83.931%；232314 run refsurface89.661%/truefree98.092%/groundfine86.108%；**233518 run refsurface98.9399%、truefree99.9255%、最大未观测truefree球上界.2366m(<.30)、groundfine96.4455%**，无碰撞/跌倒。这个最后run已在有限reference/0.1m观测尺度上接近主要视野验收，但地面重复观测/在线自动完成证书/新模式GUI还需继续，不能mark goal complete。
- `evaluate_view_run.py`又新增地面declared .1m coarse view bin命中率，同时保留fine ground96.45%，没有偷覆盖旧字段；需再运行最新233518看看这些ground缺口是否仅fine采样格间隙。reference137poses不提供planner，surface容差.075m/free/ground1voxel .05m明确报告。
- 慢速分模式switch child smooth-control仍在独立测试8case，scope不改prod。
- 最新600s job `bash-f27c82a98a954893` 实际日志路径 **mapping_output/20261225_234752_824910**，domain127。最近收取到sim194.9s，viewraw85.39%，仍探索；状态包含global reachable search fallback，开始往东侧北移。初始panorama33s，goal多次因view选点pending等数秒；currentconflict001已捕获但非接触并继续。尚需收最终E/report和独立eval，别重复发起同run。
- latest source已经有optimistic NBV未知可潜在贡献、known occupied仍遮挡，只有snapshot里更新的真正观测计覆盖，test_view_gain3通过。这个版本不能把unknown gain当作已覆盖/自由。
- 新`global_views.py` bounded multi-target reachable SE2 worker已接入`_global_search_request`，global stall15s/wall6s；收益进展以观测体积>=.03m³才重置stall。3tests过，绝不声称全局穷尽。
- 更新后88项subset regression通过；完整所有安全回归仍待最终一遍。

## 午夜前后后续结果（最后读）

- `bash-f27c82a98a954893` 已收完：234752_824910 最新optimistic/global版本600s结束，rawview95.48%，无碰撞/跌倒，301250steps；但~354s起在东北角只反复candidate pending到600s，**不如best firstunknown版**。独立v2：surface96.356%、truefree99.8618%、groundfine94.766%、ground10cm95.959%，最大漏看truefree球上界.3366m，尚未达标。已明确不能发布此回归版为成功。
- 新GUI `bash-6d51f7cff6c94a1a` 已成功收取：真实MuJoCo+RViz独立display，65s budget，new coverage panorama>6rad、随后自主移动1.08m，无人工motion/真值waypoint、无碰撞/跌倒。数据tests/view_coverage_desktop_results/result.json，截图view_12s/36s/60s.png。**尚未read_image检查截图，请后续补看**。
- best233518地面coarse评价已再算：fine96.4455%，声明.1m bin96.992834%（8257/8513），差一个bin才到97，不能四舍五入假称过。surface98.9399%、free99.9255%、free最大球.2366仍是最好实际结果。
- 因optimistic/global长程回归，当前office_view_coverage.json改回`view_gain_model=first_unknown`、global_reachable_views=false，保留guided safe shortcuts；新增ground_view_gain_weight=.10单独奖励真实floor repeat evidence不足（只能预测，不写ground/coverage），`audit_unvisited_view_poses=true`在信息预测无路后去已完整3D验证且实际轨迹未访问的安全位置，predicted_information_m3=0，不冒充新增覆盖。目的是补西北/地面而不是东北角原地刷expectedgain。
- 新`exploration/test_pose_audit.py`3tests、新ground reward test；第一次全量189tests失败发现history[::5]丢掉短历史visited目标，已修为所有历史点确切比对。失败job bash-e49149e9ab4949dd已收；没有启动那次run。
- 当前新全量189tests+600s trial正在job **bash-8d1347713eb0411c**（domain129，尚未收入口日志路径）。只启动这一套，不要重复。完成后查stdout/sourcehash/evaluation，继续修遗漏。所有目前其它Lead background jobs已收完。
- `smooth-control` 后续general expanded包含诊断曾failed未完成；8case raw switch报告完整保存在tests/profile_switch_results/，原general/low冻结生产未改，**不能直接允许profile切换或mixed arcs**。诊断union low258盒宽.49279只离线，不是实际动态/体素授权。

## 00:09继续状态

- 新地面/未访问视点run `bash-8d1347713eb0411c` 已收完，实际log **mapping_output/20261226_000408_090008**：在206.7sim秒提前partial（无异常接触/跌倒），原因`view_unresolved_no_useful_safe_candidate`，不是600秒超时。定位到**实际仍在执行已验证目标末端转身，但接近目标后预测gain归零，coverage把它计成35秒无可用候选**。终态follower index5/phase tracking/lastturn targetyaw0，actualyaw1.283，goal距离仅.056m，goal launched160.9s，正常timeout还未到；属于状态机假失败。
- Lead已修planner：view模式只要有仍在执行的已验证approach/terminal turn且无故障，则coverage hold=`executing_verified_view_approach`，不累计“无候选”partial；不是取消安全检查或时间预算。新增test_active_view_approach_is_not_no_candidate_when_gain_becomes_zero覆盖1~40s零预测gain但活动path不会假partial。
- **190项全量回归已通过**。
- 当前唯一Lead运行job **bash-0a3bb23c934e40a5**，domain130，新600s trial，精确log **mapping_output/20261226_000943_631186**。已收到t8.2s初始panorama，需等最终report后独立evaluate，不要重复启动。`bash-e49149e9ab4949dd`（测试失败未启动）与`bash-8d134...`（部分完成已收）不是当前运行。
- 已read_image真正查看tests/view_coverage_desktop_results/view_60s.png：MuJoCo AUTO、robot .15m/s，RViz正常点云/估计路径，非全覆盖截图。GUI这轮已实际检查完成但不替代长程验收。
- child smooth-control又失败于expanded诊断续作，原8case结果存在，后续严格raw/expanded包含补充未交付。不要默认为完成，不授权自动切low/arc。

## 01:40 authoritative continuation state

- Goal首要**可靠视野全覆盖**仍active，get_goal显示activation disarmed（自动态round0）；不要擅自markcomplete。只有直接人类continue才resume，此处后台notice可继续工作但complete工具可能要等goal_round。新完整GUI两轮均未过，不能挑唯一headless成功宣称全部objective达到。
- 成功样本000943完整独立acceptance已正式固化：surface99.46696/free99.99086/groundfine99.7131/ground10cm99.7181；maxfreeblindball.1366m / component.009875m³；0异常接触/跌倒，301250steps。`tests/verify_view_coverage.py RUN` 是严格独立offline判断，**不修改online PARTIAL**，6tests防rounding/average/noaudit/manual/truth/nan/NumPyjson通过。`view_acceptance.json`已经validated，compact复制到tests/view_coverage_results/20261226_000943_631186/含3.1MB证据可复现。run ground etc参数在`tests/coverage_repeatability.json`汇总。
- GUI repeat1 `mapping_output/20261226_003104_641178`，600s，最终surface93.164/free99.6898/groundfine93.1899/view94.7022%，blindball.3830，未通过；卡在safe站立但旋转clip占据处，候选搜索仅.3s。完整stdout job bash-b6bd0742e42d4b68已收exit1是**独立验收拒绝不是仿真异常**，物理0contact/fall。
- 使用restore(saved online only)精确回放、子agent start-route-replay仅tests，原goalyaw30s Hybrid A*1532exp/21.86s找到33条edge全部原e.valid验证，实际终点距请求.0952m，不能声称exactgoal。goalNone782exp/11.64s也通。路径先forward.2再转，不是一定先退。数据tests/start_connector_results/与mapping_output/.../production_deep_replay.json。当前程序已集成stall后deep_search30s/5000exp .1m、actualendpoint记录，保留预算不足pending、原unknown/margin不变。
- GUI repeat2 `mapping_output/20261226_011013_846952`600s，deep recovery+大范围起点connectors+preferturnclearance，surface98.5839/free99.9463/groundfine96.4304/view96.9224，blindball.319445/component.0685仍**未过**。job bash-c203425d48734bb0已收exit1同因验收拒绝，0contact/fall，不能当过。耗费多次30sdeep使时间内漏扫floor。README/VIEW_COVERAGE_RESULTS明确追加失败表，不掩盖。
- 当前唯一运行Lead job **bash-21326e3eb9bd4a1e**，domain133，**900s完整GUI** labelled balanced_recovery，精确log **mapping_output/20261226_013126_268270**。最新收集到sim333.4s rawview91.93%，仍在移动，不要重复发。job结束会先存tests/view_coverage_desktop_results/duration_900/balanced_recovery/result.json，再verify_view_coverage.py自动判断，exit1可能仅coverage未通过，需完整收取。当前代码快有效probe先于deep、probe最多3次(实际观测增长≥.03m³才reset)，guide_connector_budget .5s，不再每个起点多秒connectors吞掉整条回调；必要陷困才deep。**不要改controller/scene以求过**。
- 当前declared view config defaults900而不是原600；start_view_coverage.sh新入口落地，用原start_mapping --explore指定profile。不是已稳定交付，README标题明确singlepass/repeatabilityWIP。新tests/VIEW_COVERAGE_RESULTS.md如需改请先read，包含groundmetric/容差/partial状态/不同score单位说明。
- New guidance.py加入route_with_start_connectors当前heading纯前后±.15,.3,.45,.6,.9,1.2候选，所有prefix+route转弯平移全严格3D valid，anchors不授权unknown；tests连接小fixture与unknownprefix拒绝2项+deepactualendpoint1项。verified guide tiny-angle旋转也会check，消除以前.001rad未测边。patrol候选改为整个已观测task的所有eligiblepositions，不限3.5m，维护_patrol_cursor分页，避免永远重复同20失败点；history用全部点检查visited，不仅每5个。
- 上次完整回归**201项通过** +1mustreverse fixture，生产pycompile/shellparse通过。尚待最终GUI收完后再全跑+ROS lifecycle。shared onlineoldCOLLISION模式仍需兼容，不要破坏legacy tests。
- 子agent envelope-interval-review仅tests已完成：原profile_data确有完整AABB；新multiYfit证470560low/1320560generalAABB全含，allmargins unchanged，rawvol low减52.21%/general25.40%，expanded low20.67/general6.46%；关键z.075完整5cm中线low7→0 occupancy但general7→7，因此**不能说解决当前general ghost**。tests/envelope_interval_results/有README/JSON/intervalsNPZ/critical_section.png。生产未改，low/general mode switch/arc仍rawfail不准直接启用。旧child expanded-transition续作failed没有结果。
- 所有别的Lead backgroundjobs已collected，唯一bash-21326...仍running。子agent batch不需再等待，均inactivefinished。
- 新独立评价图与missedref mask：`tests/render_view_evaluation.py RUN`（只offline不进planner）产生图，已保存000943并复制tests版。**尚未read_image看view_evaluation.png**，之前仅轨迹图/GUIview60s真看过。surfaceprojection用任意3D层miss即红不掩盖，有少量0.4m²窄侧面遗漏，不能称everypoint。
- package_project.py计划包含新viewmodules/tests/evidence、新start_view_coverage.sh与新参考1.6MB；排除141MB smoothraw和53MBprofile_data，并排除过程COVERAGE_PRIORITY_NOTES.md/PLANNER_FIX_NOTES.md。还**没有重建zip**（旧26.41MiB性能版），不要发布WIP全coveragefinal或重复文件present。

当前go2_office_exploration.zip仍是上轮性能版26.41MiB，**尚未重新打包这些WIP新覆盖功能**。不要现在发布未达标全覆盖工程。
