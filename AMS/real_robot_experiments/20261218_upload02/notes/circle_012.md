# circle_012 · 同心圆单车 clean 试跑

[策略会话](../real_robot_clean_20261218/runs/circle_policy_012/session.json) · [候选数据](../real_robot_clean_20261218/runs/circle_policy_012/samples.csv) · [策略结束记录](../real_robot_clean_20261218/runs/circle_policy_012/result.json)

[Guard 会话](../real_robot_clean_20261218/runs/circle_guard_012/session.json) · [控制数据](../real_robot_clean_20261218/runs/circle_guard_012/samples.csv) · [Guard 结束记录](../real_robot_clean_20261218/runs/circle_guard_012/result.json)

| 复核项目 | 记录 |
| --- | --- |
| 首个运行样本（UTC+8） | 2026-12-18T23:11:22.047+08:00 |
| 运行时长 | 50.233 s，共 2447 个运行样本 |
| 运行段横向 / 航向 RMSE | 0.14024 m / 0.03657 rad |
| 运行段最大绝对横向 / 航向误差 | 0.17048 m / 0.07220 rad |
| 整份策略日志 | 3206 个候选，共 3319 行 |
| 原始进度最大值 | 运行段 1.997804，全记录 2.000000 |
| 开始终点保持（UTC+8） | 2026-12-18T23:12:12.300+08:00，guard CSV 第 3299 行 |
| 首次 STOPPED（UTC+8） | 2026-12-18T23:12:12.804+08:00，guard CSV 第 3323 行 |
| 保持段到首次停车 | 0.504730 s，含首停行共 25 行 |
| 保持段绝对横向误差范围 | 0.135794 至 0.138141 m |
| 保持段最大绝对航向误差 | 0.078762 rad |
| 首停时横向 / 航向误差 | 0.137396 m / 0.078762 rad |

首次停车原因记录为 `single_vehicle_endpoint_capture`，完成标志为真。保持段的横向误差始终超过 0.12 m，严格判据未通过。保持段至首次停车行的速度、角速度命令均为零。最终原因记录为 `operator_estop`。首次停车约 30.53 s 后，guard 另记一次动捕时间戳或间隔异常。停车后坐标有变化，现有记录无法判定原因。

本记录由日志复算生成。原始动捕帧、现场人工干预说明、视频、独立停车反馈及 rosbag 均未随本批资料提供。时钟同步与实际停车距离待核实。详细口径和共用配置见[批次说明](../README.md)。
