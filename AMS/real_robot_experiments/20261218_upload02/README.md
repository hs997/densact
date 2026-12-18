# Meta-AMS 单车 clean 初步实车记录 · 2026-12-18

**012、013、017 三次同心圆试跑均进入终点捕获区，均未达到严格横向误差阈值。** 以下按 guard 首次进入 `STOPPED` 的事件统计。日志中的零命令只能说明控制器输出，实际停车距离没有独立测量记录。

| 试跑与逐次记录 | 开始时间（UTC+8） | 运行段（s） | 终点保持（s） | 首停横向误差（m） | 首停航向误差（rad） | guard 判定 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| [012](notes/circle_012.md) | 23:11:22.047 | 50.233 | 0.505 | 0.13740 | 0.07876 | 仅捕获区通过 |
| [013](notes/circle_013.md) | 23:13:15.744 | 50.179 | 0.510 | 0.13909 | 0.07870 | 仅捕获区通过 |
| [017](notes/circle_017.md) | 23:19:07.538 | 50.321 | 0.514 | 0.14059 | 0.07755 | 仅捕获区通过 |

## 读取顺序

1. [逐次汇总 CSV](experiment_summary.csv) 每行对应一对 policy 和 guard 日志。点击上表编号可查看各次原始数据链接、时间戳、CSV 行号及误差统计。
2. [改动总结](real_robot_clean_20261218/改动总结.md) 第 4、5、7、18 节介绍路径、控制分工、停车逻辑及已知限制。[本批配置](real_robot_clean_20261218/config/tx2_circle.json) 和 [模型元数据](real_robot_clean_20261218/models/meta_ams_s0_leader/metadata.json) 可与六份会话记录逐一核对。
3. 依次对照 [路径](real_robot_clean_20261218/path.py)、[控制与终点判据](real_robot_clean_20261218/core.py#L456)、[ROS 节点](real_robot_clean_20261218/run_node.py)、[单终端启动器](real_robot_clean_20261218/run_single_car.py#L283) 与 [runs 原始日志](real_robot_clean_20261218/runs)。本批只做存档和离线复核，阅读数据无需启动 ROS 或连接底盘。

## 试跑条件及统计口径

- 车辆为 wheeltec05，ROS1，攻击关闭。配置采用 0.32 m 轴距，车长 0.45 m、车宽 0.36 m。动捕话题为 `/vrpn_client_node/wheeltec05/pose`，底盘话题为 `/wheeltec_05/cmd_vel`，指令模式为 `speed_yaw_rate`。这些值来自本批配置，跨场地使用前需要重新确认。
- 领车 actor 根据 11 维观测产生候选控制量，guard 结合路径前馈、策略修正和限幅输出速度和角速度。本批结果反映这套组合的表现。六份会话的配置、模型元数据和运行标识相符。权重 SHA-256 见汇总表，与仓库 2026-11-16 部署版领车权重一致。会话未存执行源码散列，无法逐字节确认运行时源码与随附快照一致。
- 轨迹从半径 1 m 的引导圈过渡至半径 2 m 的外圈，沿外圈再行进半圈。原始 `path_progress` 在引导段为 0，过渡段从 0 增至 1，外圈段从 1 增至 2。汇总表的两个 `max_progress_*_0to1` 字段将各段统计范围的最大进度除以 2，仅表示阶段进度，不能当作弧长比例或完成率。
- 运行段取 guard 中 `mode=ARMED` 且 `reason=running` 的样本。起始时刻取首条运行样本的 `wall_time`，时长按 `monotonic_time` 首末差计算。RMSE 按样本等权计算，峰值取绝对值最大值。保持段从首次 `FINISH_CAPTURE` 到首次 `STOPPED`，含两端。
- 本批圆形路径要求进度达到 2.0，连续保持 0.5 s，绝对航向误差不超过 0.12 rad。严格完成要求绝对横向误差不超过 0.12 m，捕获区允许至 0.15 m。三个保持段均全程超过 0.12 m，所以严格条件的 `longest_joint_dwell_s` 均为 0。捕获通过和严格完成都会置 `single_vehicle_completed=true`。
- 三组首停原因 `stop_reason_observed` 均为 `single_vehicle_endpoint_capture`。退出时的 `final_guard_reason=operator_estop` 发生得更晚。012 的动捕异常也出现在首次停车之后。仅凭结束记录无法判定现场人工干预或实际停车过程。

## 资料范围

- [本批快照](real_robot_clean_20261218) 收录所选目录的 262 个文件。运行日志只含 012、013、017 三对。改动总结第 12 节中另述的 005–009 未随附对应实车日志。[validation](real_robot_clean_20261218/validation) 中的九组同心圆回环使用模拟输入，历史验证和回环均未计入上表。
- 改动总结提到自动录制 rosbag。随附启动器记录 `rosbag=False`，目录内未见 bag 文件。原始动捕帧、选帧记录、录像、现场干预说明、独立停车反馈和时钟同步证明均未随附。汇总中的 `NA` 表示无记录或无法核实。
- 公开副本对用户主目录、局域网地址、SSH 环境信息和部分 ROS 日志路径做了脱敏。部署代码、配置、模型、采样 CSV 和结果 JSON 保持原始字节内容。原始文件在本地保留。
- 随附旧版 `manifest_sha256.json` 原样保留，其 28 项中有 5 项在归档前已与当前文件不符，分别为 `README_zh.txt`、`core.py`、`run_node.py`、`tests/ros1_loopback.py`、`tests/test_core.py`。请使用本批根目录的 [SHA256SUMS](SHA256SUMS) 校验公开副本，清单涵盖自身以外的全部文件。

在 Linux 的本批目录中执行以下只读校验。通过后再对照上表和逐次记录。

```sh
sha256sum -c SHA256SUMS
```
