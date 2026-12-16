# Meta-AMS 单车实车初试 · 2026-12-16

本批次包含 **一次单车 clean 试跑**（`ground_008`）和 **一次单独的动捕时序测试**。策略与 guard 记录来自同一次试跑。guard 在 18:11:22.899（UTC+8）首次记录操作员停车请求 `operator_estop`，最终 `single_vehicle_completed=false`。[结束记录](runs/ground_guard_008/result.json) 未说明触发停车的具体原因。

![运行段轨迹、估计车速与命令速度、横向跟踪误差](analysis/ground_008.png)

## 试跑记录

运行窗口取 [guard 采样](runs/ground_guard_008/samples.csv) 中的 `ARMED/running` 行，从 18:10:47.261 至 18:11:22.877（UTC+8）。图中叉号标出该窗口末帧，橙色虚线给出完整参考路径。停车请求后的位姿另保存在原日志中。

| 项目 | 日志值或复算值 | 统计口径 |
| --- | ---: | --- |
| 运行段 | 35.616 s | 首末运行行的单调时钟差 |
| guard 更新 | 49.39 Hz | 1,760 行，1,053 个不同的源时间戳 |
| 策略候选更新 | 29.78 Hz | 整份策略日志中 1,507 条候选，另有 51 条等待记录 |
| 策略候选速度 | 约 0.480 m/s | 领车策略输出经动作后处理后的速度 |
| guard 速度命令峰值 | 0.150 m/s | 1,760 条运行行均记录 `limited=True` |
| guard 角速度命令绝对峰值 | 0.06033 rad/s | `angular_z` 与 `steering_sign × v × tan(δ) / 0.32` 逐行一致 |
| 运行段最大空间进度 | 69.73% | 按变道段纵向坐标计算，不能解释为试验成功率 |
| 横向误差 | RMSE 0.02592 m，最大绝对值 0.05686 m | 模型坐标系中的 `y − y_ref(x)` |
| 航向误差 | RMSE 0.02365 rad，最大绝对值 0.10009 rad | 航向差折回 [−π, π] |

更新频率按相应序列的间隔数除以首末单调时间差计算。误差按运行段的 guard 记录逐行等权计算，同一动捕帧可能在多个控制周期被使用。速度曲线中的 `vx_body` 是依据动捕得到的车体系速度估计，`speed` 是 guard 发出的命令。日志没有给出轮速或舵角传感器的独立测量值。

参考路径由[会话模型参数](runs/ground_guard_008/session.json)给定。变道段从模型 x = −7.75 m 开始，长度 6 m，横向从 −0.065 m 过渡到 −1.160 m。空间进度为 `clip((x + 7.75) / 6, 0, 1)`。计入停车后的位姿，全记录最大进度为 70.35%。单车完成判据要求进度至少 99%，横向误差不超过 0.12 m、航向误差不超过 0.12 rad，连续保持 2 s。本次记录未达到进度阈值。

## 实际配置与版本

- [现场记录公开版](wheeltec05.docx) 记载了 Jetson TX2、ROS1 Melodic、Ackermann 底盘和 VRPN 动捕设置。四张嵌入表已转为 Word 表格，现场网络地址、登录标识等做了脱敏。原始 Word 保留在采集方本机。
- [策略会话](runs/ground_policy_008/session.json) 的 `execute=false` 表示策略只计算候选，实际输出由[车侧 guard 会话](runs/ground_guard_008/session.json)负责，后者记录 `execute=true`。两者启动入口均为 `run_node.py`，使用 ROS1，`attack=off`。本批资料未记录 Windows rosbridge 客户端联调。
- 两份会话的配置均与 [tx2_car.json](config/tx2_car.json) 逐字段一致，采用四元数姿态、`world` 坐标系、`/vrpn_client_node/wheeltec05/pose` 动捕话题。轴距 0.32 m，车长 0.45 m，车宽 0.36 m。底盘 `/wheeltec_05/cmd_vel` 使用速度和角速度。该配置保留原现场确认标志，供复核本次运行使用。
- [single_car_clean.json](config/single_car_clean.json) 与原部署提交中的模板逐字节相同。其 0.30 m 轴距、转角接口和 Position.Z 航向编码均未用于本次会话。
- 两端使用固定领车 actor[0]，11 维观测、2 维动作。会话中的模型元数据和权重 SHA-256 与[原部署目录中的模型](../../real_robot_clean_20261116/models/meta_ams_s0_leader/)一致。核对基线为 [ed59c4b](https://github.com/hs997/densact/commit/ed59c4bde1d5d8eaf9f76cb256b9f5f7e012f045)。运行指纹覆盖配置和模型元数据，无法据此确认车载脚本版本。本批次没有车载源码快照。
- 本批次仅有单车、无攻击、人工停车记录，不能据此估计多次试验的成功率或五车协同和抗攻击性能。

## 独立动捕时序测试

[原始时序](runs/mocap_delay_20261216_171452/pose_intervals.csv)和[测试摘要](runs/mocap_delay_20261216_171452/summary.json)记录了 9.97965 s 内的 875 条消息，875 个不同时间戳，平均 87.578 Hz。接收间隔中位数 0.109 ms，P90 为 40.617 ms，最大值 178.891 ms，超过 60 ms 的间隔共 30 个。

模拟 50 Hz 轮询时，499 次轮询中有 251 次取得新时间戳，折合 25.151 Hz。该估计和试跑时实测的策略候选更新率分别来自两次采集。现场记录注明 `use_server_time=false`，时间戳取自 VRPN 客户端的本地 ROS 发布时间。`local_age` 中位数 0.913 ms 只描述本地发布到回调的时间差，未覆盖相机采集和网络传输全程。

## 复核

两份配置和八份运行文件按原字节保留。每份试跑日志含 `session.json`、`samples.csv`、`result.json`。可从[策略逐帧数据](runs/ground_policy_008/samples.csv)、[策略结束记录](runs/ground_policy_008/result.json)和[机器可读摘要](analysis/metrics.json)继续分析。整个归档的文件校验值见 [SHA256SUMS](SHA256SUMS)，清单不包含自身。

在本目录执行以下命令可检查归档并复算指标。复算只需 Python 3 标准库，不读取 ROS、不加载策略权重。

```bash
sha256sum -c SHA256SUMS
python3 -B analysis/summarize.py
```

[绘图脚本](analysis/plot_run.py)需要 Matplotlib，运行后会重新生成 `analysis/ground_008.png`。不同绘图库和字体版本可能改变渲染结果，请在重新绘图前先校验归档。
