# circle_017 · 同心圆单车 clean 试跑

[策略会话](../real_robot_clean_20261218/runs/circle_policy_017/session.json) · [候选数据](../real_robot_clean_20261218/runs/circle_policy_017/samples.csv) · [策略结束记录](../real_robot_clean_20261218/runs/circle_policy_017/result.json)

[Guard 会话](../real_robot_clean_20261218/runs/circle_guard_017/session.json) · [控制数据](../real_robot_clean_20261218/runs/circle_guard_017/samples.csv) · [Guard 结束记录](../real_robot_clean_20261218/runs/circle_guard_017/result.json)

| 复核项目 | 记录 |
| --- | --- |
| 首个运行样本（UTC+8） | 2026-12-18T23:19:07.538+08:00 |
| 运行时长 | 50.321 s，共 2454 个运行样本 |
| 运行段横向 / 航向 RMSE | 0.13914 m / 0.03661 rad |
| 运行段最大绝对横向 / 航向误差 | 0.16953 m / 0.07647 rad |
| 整份策略日志 | 1627 个候选，共 1685 行 |
| 原始进度最大值 | 运行段 1.994928，全记录 2.000000 |
| 开始终点保持（UTC+8） | 2026-12-18T23:19:57.879+08:00，guard CSV 第 2668 行 |
| 首次 STOPPED（UTC+8） | 2026-12-18T23:19:58.393+08:00，guard CSV 第 2693 行 |
| 保持段到首次停车 | 0.513802 s，含首停行共 26 行 |
| 保持段绝对横向误差范围 | 0.137033 至 0.140651 m |
| 保持段最大绝对航向误差 | 0.077549 rad |
| 首停时横向 / 航向误差 | 0.140592 m / 0.077549 rad |

首次停车原因记录为 `single_vehicle_endpoint_capture`，完成标志为真。保持段的横向误差始终超过 0.12 m，严格判据未通过。保持段至首次停车行的速度、角速度命令均为零。最终原因记录为 `operator_estop`。

本记录由日志复算生成。原始动捕帧、现场人工干预说明、视频、独立停车反馈及 rosbag 均未随本批资料提供。时钟同步与实际停车距离待核实。详细口径和共用配置见[批次说明](../README.md)。
