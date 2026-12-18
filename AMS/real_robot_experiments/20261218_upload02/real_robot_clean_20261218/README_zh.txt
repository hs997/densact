Meta-AMS：单车 clean 实车接入（2026-11-16，ROS1 / 转角rad / 暂定轴距0.30m）

用途与当前边界
==============
这是使用既有 Meta-AMS s0 最终模型的在线闭环接口，第一阶段只部署领车 actor。
输入为实时动捕，输出为独立 guard 监督后的速度与转角/角速度。不是 CSV 指令回放。
已做 CPU 源码一致性、故障注入单测和独立本机 ROS1 回环测试；没有连接实车。
ROS2 适配器已写入，尚未在 ROS2 环境联调。TX2 性能和实车效果尚未验证。
本目录不会启动训练、更新网络或加载训练时的 Teacher/AMS 双 Q。
配置 attack 必须为 off；攻击注入留待 clean 接入验证后单独实现。
用户本轮指定 ROS1、转角按rad、轴距先用0.30m。当前命令默认 --ros 1，配置已选 speed_steering_angle。
“rad吧”和“先按30cm”作为接入假设记录，protocol_confirmed/geometry_confirmed仍等待现场核验。
本次更新的验证记录在 validation/ros1_rad_030m_r2/：26项核心测试通过，隔离ROS1通信确认Angular.Z=delta。
validation/ 下原有报告保留为初版历史证据，其中0.25m/yaw_rate测试参数不是本次接入配置。

圆道实车验证模式（config/tx2_circle.json）
==========================================
本模式保留原 actor.npz 权重，不训练、不仿真、不改11维观测顺序和动作裁剪范围。
tx2_car.json 保持为原直线路径回退配置；圆道测试显式使用 tx2_circle.json。
当前 TX2 的 tx2_car.json 与 tx2_circle.json 均采用实测轴距0.32m、
steering_sign=+1 和 speed_yaw_rate 输出；上面 single_car_clean.json 的0.30m/
speed_steering_angle 是早期未确认模板及历史验证口径，不用于本次圆道实车。
运行配置新增 path 段，路径几何进而进入 runtime_identity；policy 与 guard 必须使用
同一份配置和同一模型，否则候选消息会在 guard 处被拒绝。

模型坐标系与几何：
  动捕圆心 O=(0,0)；方案A的后轴中心起点在动捕 (1.0,0.0)，车头 +Y、逆时针。
  origin_world_xy=[1.0,0.0]，origin_model_xy=[0.0,-1.0]，
  path_heading_world_rad=pi/2，body_to_marker_xy_m=[0.15,0.0]。
  因此方案A下刚体 marker 的动捕位置必须是 (1.0,0.15)；读到 (1.0,0.0) 表示摆车
  或 marker 偏移不符合方案A，禁止启动执行模式。
  模型坐标中：圆心(0,0)，起点(0,-1)，起点航向0；R1=1m，R2=2m。
  引导段为 R=1 完整一圈（2pi rad，弧长约6.283m）；随后229deg按五次平滑函数 S(u)
  把后轴中心半径从1m变到2m；之后沿 R=2 外圆再跑半圈（pi rad，弧长约6.283m），
  到达外圈半圈终点后 guard 进入终点捕获阶段并下发零速度，稳定0.5s后锁存停车。

新起点必须重新标定朝向偏置，不能沿用直线场地的 marker_to_body_yaw_rad。
先在方案A处读取 marker 的动捕 yaw（quaternion 或约定的 yaw 字段），记为 psi_marker，
则 marker_to_body_yaw_rad = wrap(pi/2 - psi_marker)。初次部署时 tx2_circle.json
transform_confirmed=false；只有确认 shadow 输出为模型起点(0,-1)、yaw约0、
marker 动捕位置约(1,0.15)后，才可把标定值写入并把 transform_confirmed 改为 true。
不要把旧直线场地的0.0708478136直接复制到圆道配置。

圆道路径与 actor 闭环：
  观测11维保持 [0,0,0,0, vx_body, vy_body, yaw_rate,
  clip(signed_cross_track_error,-2,2), sin(yaw-heading_ref), 0, 0]。
  signed_cross_track_error 相对路径法向定义，车辆位于路径左侧为正。
  actor 输出先裁剪±0.4：v_x_actor=1.2*a_v（±0.48m/s），
  delta_actor=0.32*a_delta（±0.128rad）。policy 只发布这两个残差，继续受
  candidate 的模型动作范围检查；圆道关闭原直线 centerline shield。
  guard 使用同一路径计算：
    speed_factor = sqrt(r^2 + (dr/dtheta)^2) / 2.0
    v_total = clip(v_x_actor * speed_factor * 1.0416667, 0, 0.55)
    delta_ff = atan(0.32 * curvature_ref)
    delta_total = clip(delta_ff + delta_actor, -0.50, +0.50)
  然后继续执行原 guard 的速度/转角/角速度、加速度、转角速率、命令超时、
  动捕超时、故障锁存和显式 arm 检查。R=1/R=2 时 delta_ff 分别约为
  0.3097/0.1587rad，speed_factor 为0.5/1.0，饱和 actor 速度映射约0.25/0.50m/s。

圆道 geofence 为以模型(0,0)为圆心、半径3.0m的圆，guard 对车体四角逐点检查。
圆道路径 progress 在引导段为0，变道段为0..1，外圈半圈段为1..2。
到达 progress>=2.0 后 guard 进入 FINISH_CAPTURE 并下发零速度。终点捕获区为
|signed_cross_track_error|<=0.15m 且 |heading_error|<=0.12rad，finish_dwell_s=0.5s；
稳定保持后若误差仍满足原精度标准<=0.12m，则 reason=single_vehicle_complete；
若只在较宽捕获区内稳定，则 reason=single_vehicle_endpoint_capture（completed=true，
但明确表示严格精度未通过）；离开捕获区则 reason=endpoint_capture_failed。
圆道配置的 mocap.timeout_s=0.20s、max_source_age_s=0.20s、
max_sample_gap_s=0.20s，safety.command_timeout_s=0.25s，control.max_run_s=70s。
这样VRPN瞬时丢帧或长间隔先由guard按mocap_timeout处理，不会在120ms时
被误判成policy_timeout；只有动捕仍新鲜但policy确实停止发布候选时才触发
policy_timeout。
单帧动捕速度/角速度超过mocap.max_speed_mps或max_yaw_rate_rps时，PoseTracker
会丢弃该异常帧并继续返回上一已接受位姿，不写入污染后的历史，guard不会立即
锁存；若异常持续到上一帧超过mocap.timeout_s，仍会按mocap_timeout安全停车。
丢弃时节点以限频方式打印MOCAP_REJECTED；隔离ROS1回环会注入一帧0.5m跳变并
确认guard继续保持ARMED运行。

每次运行前先执行离线检查：
  python3 tests/test_core.py
  python3 tests/test_circle.py
隔离 ROS1 回环（不接底盘）：
  python3 tests/ros1_loopback.py --config config/tx2_circle.json \
      --output /tmp/ams_circle_loopback_001
车轮悬空时的底盘角度和方向检查（禁止地面运动）：
  先将 config/tx2_circle.json 的 transform_confirmed 按现场标定结果设置，
  再执行：
  python3 tests/bench_chassis_direction_test.py \
      --config config/tx2_circle.json --confirm-suspended \
      --steer-angle 0.31 --steer-angle 0.50 --require-ackermann-command
该脚本要求硬件 command_mode=speed_yaw_rate、实测轴距和 ROS 参数
/wheeltec_05/cmd2ackermann/wheelbase 与配置一致。它直接发布 /wheeltec_05/cmd_vel，
绕过 policy 和 guard；订阅的 /wheeltec_05/ackermann_cmd 是 cmd2ackermann 发往
wheeltec_robot_node 的中间指令，不是实际前轮角度。--require-ackermann-command
只能确认中间指令达到0.31和0.50rad；实际前轮是否到位及正转角是否左转仍须现场
目视确认，脚本中的 physical_wheel_angle_verified 固定记录为 false。

guard 悬空验证需另行用 tx2_circle.json 启动 policy 与 guard --execute，并保持
车轮可靠悬空。显式 arm 后检查 guard_status/samples.csv 中的 R=1 前馈约0.3097rad、
speed_factor=0.5、组合后的 speed/steering 与受限标志；执行 stop 和模拟急停确认
立即下发零指令并锁存；再暂停 policy 或停止动捕，确认约120ms/200ms后分别以
policy_timeout/mocap_timeout 锁存停车。此过程不替代前轮物理角度目视确认。

地面单车验收时，policy 与 guard 都使用 tx2_circle.json：
  python3 run_node.py policy --ros 1 --config config/tx2_circle.json \
      --model models/meta_ams_s0_leader --log-dir runs/circle_policy_001
  python3 run_node.py guard --ros 1 --config config/tx2_circle.json \
      --model models/meta_ams_s0_leader --log-dir runs/circle_guard_001 --execute
等待 MOCAP_READY 后显式调用 /ams/car05/arm，运行中不要人工停车，让 guard 完成
R=1 一圈引导、229deg过渡和外圈半圈，并在外圈半圈终点自动停车。
另开 stop_keyboard.py 或随时调用 stop 服务。
正常结果应为 mode=STOPPED、reason=single_vehicle_complete、completed=true，
或 reason=single_vehicle_endpoint_capture、completed=true（仅终点捕获通过）。
两种情况都不应有 mocap_timeout、policy_timeout、tracking_error、heading_error 或
vehicle_footprint_outside_geofence。

单终端启动方式（不启动 stop_keyboard 和 rosbag）：
  python3 run_single_car.py
默认使用 config/tx2_circle.json 和 models/meta_ams_s0_leader，自动选择下一个未占用的
运行后缀并同时启动 policy 与 guard --execute，例如
runs/circle_policy_001 与 runs/circle_guard_001。guard 初始仍为 DISARMED。
等待终端同时出现两个节点的 MOCAP_READY 后，在同一终端输入 a 回车显式 arm；
输入 s 回车立即调用 /ams/car05/stop，输入 q 回车退出并停止两个节点。
脚本不会自动 arm，也不会启动 stop_keyboard 或 rosbag。可用 --dry-run 只打印
自动生成的完整命令和日志目录；可用 --config、--model、--run-prefix 覆盖默认值。
脚本还订阅 guard_status：状态变化时立即打印 mode/reason，ARMED 运行期间约每秒
打印一次 progress/误差/速度/转角；进入 STOPPED 时打印一行 [status][STOP] 和
reason 的可读含义（例如 single_vehicle_complete、policy_timeout、mocap_timeout）。
这些状态输出只用于终端显示，不改变 guard/policy samples.csv 的原有32列格式；
samples.csv 在运行和STOPPED锁存期间继续按原格式写入。

圆道 samples.csv 和 guard_status 在原字段之外增加：
  path_type, path_progress, cross_track_error_m, heading_error_rad,
  curvature_ref, delta_ff, delta_actor, delta_total,
  v_actor_x, speed_factor, v_total
guard 行的 speed/steering 是经过安全限幅后的最终输出，policy 行的 speed/steering
是只发布给 guard 的 actor 残差。delta_total/v_total 是路径前馈与 actor 残差合并后
的目标，limited 表明 guard 的安全限幅是否实际介入。
actor.npz 的 SHA256 仍为 d91a533d3294a834954d54062bbd4eb91bbcbb61d1bc8b11b72468bc8a24747e，
模型 metadata 和直线 tx2_car.json 均未修改。

一、旧 MATLAB 通信与现在的动作含义
================================
来源：
https://raw.githubusercontent.com/hs997/densact/dddbe56bdcbb55688deec7657a3d234a8490440e/AMS/Proposed_methodROS0724.m
本包 reference/ 下保留原文件及 SHA256。
旧程序订阅 /mocap_position_05，消息 geometry_msgs/PoseStamped。
Position.X、Position.Y 是位置，Position.Z 被当作 yaw 使用；不能按标准 Pose 的高度理解。
新接口默认兼容 xy_yaw_position_z；若改成标准四元数，明确设置 encoding=quaternion。
旧程序发布 /wheeltec_05/cmd_vel：Linear.X=vc，Angular.Z=wc。
旧控制律中的 2.2、0.7 增益不用于本网络；d=0.25 的注释为非完整约束模型转换参数，
不能据此认定实车轴距就是 0.25m。旧 limiter 限值也不是本次实车标定结果。

当前 actor 使用 11 维观测，确定性取高斯均值，输出 [a_v, a_delta]。
原 clean 领车后处理：clip ±0.4 → 原 centerline shield → 再 clip ±0.4。
反归一化为 v=1.2*a_v [m/s]，delta=0.32*a_delta [rad]，相应上界为 0.48m/s、0.128rad。
这不是网络直接输出 [m/s, rad/s]。内部 candidate 的 Angular.Z 永远表示 delta，
该私有 TwistStamped 只用于 policy→guard，不能直接转发给通用 Twist 驱动。

物理底盘输出由 hardware.command_mode 明确选择：
  speed_steering_angle：Linear.X=v；Angular.Z=delta，要求底盘这个自定义话题确实接受转角。
  speed_yaw_rate：Linear.X=v；Angular.Z=v*tan(delta)/L，L 为实测轴距。
steering_sign 用于已标定的转向正负号。delta 为等效前轮转角，不能当作舵机 PWM 或未经标定的舵机轴角。
前轮左右 Ackermann 几何和舵机标定由现有底层实现；本程序不发后轮转角指令。
当前默认 speed_steering_angle、L=0.30m：底盘 Angular.Z 直接发送经过监督后的delta [rad]，不转换为yaw_rate。
L在该模式下用于估算转弯角速度并限幅；不改变网络权重，也不自动补偿与仿真轴距的差异。
现场确认项仍为false，因此配置原样只能做shadow，不能启动实车输出。

二、结构及文件
==============
实时动捕 → 坐标/朝向校准 → 速度估计 → 11D 观测 → 固定 actor → 原领车后处理
                                                               ↓ 私有候选话题
动捕真值 ─────────────────────────────→ 独立 guard → STM32 底盘
键盘 S / stop 服务 ───────────────────→ 锁定停车

core.py：坐标转换、观测、NumPy actor、原领车后处理、guard 状态机。
run_node.py policy：只发布候选动作，永远不创建底盘命令发布器。
run_node.py guard：默认 shadow；仅 --execute 才创建底盘发布器，仍需显式 arm。
ros_io.py：ROS1/ROS2 消息和服务适配。
stop_keyboard.py：S 或空格发软件停车请求；Q 或退出时也请求停车。
benchmark.py：无 ROS、无发布的本机推理计时，适合先在 TX2 执行。
models/meta_ams_s0_leader：仅领车固定权重、尺度/路径配置、来源哈希及导出验证。
tests/test_core.py：离线故障注入测试，不连接 ROS。
tests/validate_against_source.py：训练服务器上的实际源码函数对照工具，需要 PyTorch、PyYAML 和原始源文件。
tests/ros1_loopback.py：仅测试使用的隔离 localhost ROS1 master，不接实际底盘。
validation/：本轮验证报告和离线候选输出；不是实车实验结果。

三、先确认实车信息
==================
1. 已选ROS1，具体发行版及 TX2 的 Python/NumPy 环境待现场核对。运行代码为 Python 3.6+ 语法，不能直接用 Python2 执行。
   运行依赖 numpy，以及对应 Python 的 rospy 或 rclpy、geometry_msgs、std_msgs、std_srvs。
   ROS1/ROS2 的 Python 绑定必须与所用解释器匹配；本包不安装或升级 JetPack/系统 ROS。
   服务器已验证 Python3.13/NumPy2.3 和 Python3.7/NumPy1.21 的核心；未实测 Python3.6/TX2。
2. 确认当前 cmd_vel 的 Angular.Z 到 STM32 的实际语义、单位和转向正负号。
3. 测量轴距 L、车体长宽；确认实际等效转角范围、速度死区和制动性能。
4. 确认动捕 yaw 单位、frame_id、频率和 header.stamp 是否为真实采集时间。
   多机时钟必须同步。不能把冻结的旧位姿反复盖上当前时间，否则会掩盖数据陈旧。
5. 实测路径朝向、起点、可用场地边界和动捕标记相对模型车体参考点的偏移。
6. 实测 STM32/底盘在停止收到命令时能自主停车；保留可触及的物理停止手段。
   software stop、Python finally 都不能处理 TX2 断电、guard 被 SIGKILL 或链路全断。
   base_command_timeout_verified 只能在真实测试通过后确认，本包没有修改 STM32 固件。

上述校准填入 config/single_car_clean.json 的副本。不要仅把 confirmed 改为 true 来绕过检查。
protocol_confirmed、geometry_confirmed、transform_confirmed、geofence_confirmed 都是实测确认状态。
vehicle_length/width、geofence 当前为模板值，不是本实验室场地或实车测量结果。
特别是旧模板车长0.24m小于暂定轴距0.30m，不能用于这辆实车；需填写实测车体包络，不能由轴距猜车长。
guard会拒绝车长小于轴距的配置，即使误将geometry_confirmed设为true也不能arm。
速度初始限值 0.15m/s、加速度 0.20m/s²、转角速度 0.20rad/s、角速度 0.35rad/s 是待标定调试设置，
不构成已验证安全阈值。这些新增限制会改变闭环行为，不能把实车表现与仿真表直接视为同协议。

四、观测与场地对齐
==================
领车观测：[0,0,0,0, vx_body,vy_body,yaw_rate, clip(y-y_ref,-2,2), sin(yaw-heading_ref),0,0]。
模型的领车没有前车，使用 actor[0]、role=0。不能把跟随车 role 或前车输入随意置零后冒充五车验证。
动捕差分得到世界系速度，经滤波和旋转后转为车体系；yaw 差分先处理 ±pi 跨越。
滤波/延迟/噪声与仿真的真实状态仍有差别，必须通过实测反馈判断是否需要硬件匹配的仿真微调。

参考路径保留已训练的空间五次曲线：x=-7.75 开始，长度6m，y 从 -0.065 到 -1.160。
默认领车起点 (-8.75,-0.065)，起点到变道段末端约7m，之后还需稳定及停车余量。
origin_world_xy 是实车参考点的实测起点，映射到 origin_model_xy=(-8.75,-0.065)。
path_heading_world_rad 是模型 +x 在动捕世界系中的朝向。程序只做平移和旋转，不缩放空间。
body_to_marker_xy_m 是车体参考点指向动捕标记的向量；marker_to_body_yaw_rad 是朝向偏置。
两者用于把标记位姿还原到与训练状态对应的参考点。不能不加区分地用任意标记中心替代。
原仿真轴距0.14325m只留作来源信息，不能拿来代替实车L。
若实际轴距、速度响应或场地与仿真明显不同，先匹配仿真模型并复验/微调，再做实车策略验收。
单纯换算 omega=v*tan(delta)/L 只解决接口单位，不能自动消除动力学差异。

五、TX2 首次操作顺序
===================
复制本目录，在正确 ROS/Python 环境下进入目录。下面路径都是相对本目录。
先执行不连接底盘的测试和计时：
  python3 tests/test_core.py
  python3 benchmark.py --model models/meta_ams_s0_leader
计时未含 ROS 传输；检查实际端到端延迟是否满足50Hz和配置的超时门限。

第一次只启动 policy，看实时坐标、观测和候选输出，不向底盘发布命令：
  python3 run_node.py policy --ros 1 --config config/single_car_clean.json --model models/meta_ams_s0_leader --log-dir runs/policy_shadow_001
另一个终端可启动 shadow guard：
  python3 run_node.py guard --ros 1 --config config/single_car_clean.json --model models/meta_ams_s0_leader --log-dir runs/guard_shadow_001
ROS2 把 --ros 1 改成 --ros 2；当前 ROS2 适配器尚待实际系统联调。
每次 --log-dir 必须是新目录。重用目录会直接退出，避免覆盖旧数据。
policy 和 guard 要使用相同配置/模型；候选消息带有配置+模型指纹，混用会停车。

先完成校准、零指令检查、轮子悬空的方向检查，以及独立底盘超时停车测试。
实车低速试验前停掉 MATLAB、move_base、键盘遥控等其他底盘发布者，并停止 shadow guard。
同一主机/底盘 topic 的重复 guard 会被文件锁拒绝；其他主机上的发布者仍需人工核对。
在 policy 持续输出且有足够现场空间时，用实测配置启动真实 guard（此命令只在车旁执行）：
  python3 run_node.py guard --ros 1 --config config/single_car_clean.json --model models/meta_ams_s0_leader --log-dir runs/guard_clean_001 --execute
另一个本地终端提前启动停车键盘：
  python3 stop_keyboard.py --ros 1 --config config/single_car_clean.json
guard 初始 DISARMED，持续发布零命令；不自动起步。检查状态后显式启动：
  rosservice call /ams/car05/arm "{}"
软件停车：按 S/空格，或
  rosservice call /ams/car05/stop "{}"
ROS2 对应服务命令：
  ros2 service call /ams/car05/arm std_srvs/srv/Trigger "{}"
  ros2 service call /ams/car05/stop std_srvs/srv/Trigger "{}"
上述服务名固定 car05，当前只接一辆车；不能直接多开并冒充完整五车部署。

guard 只在起点附近、朝向正确、已静止、位姿新鲜且所有实测条件确认后接受 arm。
位置时间戳缺失/过旧、策略断流、guard 调度延迟、异常值、车体越界、过大跟踪误差等会锁定停车。
恢复数据不会自行恢复行驶，需要回到合格起始状态并显式重新 arm。
圆道路径到达 progress>=2.0 后先进入终点捕获，稳定0.5s。严格精度条件仍为
横向误差<=0.12m、航向误差<=0.12rad并记为single_vehicle_complete；捕获区放宽为
横向误差<=0.15m并记为single_vehicle_endpoint_capture。直线回退路径仍使用原
progress>=0.99 和2s dwell条件。
这只是单车条件，不含五车完成/间距条件，不能记作五车实验通过。
Ctrl+C/SIGTERM 正常退出时连续发零命令；底盘自身的断令停车负责进程被强杀和主机故障情形。

六、记录与之后的攻击实验
======================
每次新建 session.json、samples.csv、result.json，失败/提前停车的数据也保留。
policy 记录观测、网络原始动作、原 shield 后动作；guard 记录实际发出的限幅后速度/转角/第二通道、
限制介入标记、停车原因与单车完成状态。命令不是实测舵角/车速；如底盘有反馈应另录 ROS bag。
实车拍摄真实变道视频并同步保存动捕/底盘反馈、guard 状态和停车话题，不能用旧仿真视频替代。
首次 clean 验收先检查完整路径、误差、真实车体边界、停止距离和监督介入率，再决定扩展。

下一步顺序：
  A. 单车 clean：当前接口完成硬件校准、shadow、悬空方向验证、低速闭环。
  B. 两车 clean：部署真实跟随车 actor、前车观测及对应后处理；验证共同坐标和数据时间对齐。
  C. 五车 clean：恢复五个 actor/角色及完整观测/安全盾，检验全车依次通过同一空间路径和车距。
  D. 应用层受控攻击：在提供给策略的观测/候选指令支路上模拟有界FDI、丢包、延迟和混合扰动，
     同步保存原始、受扰、策略、guard 后动作及攻击配置/种子。独立动捕真值与停车链路保持可用。
     注入位置、掩码、保持/置零策略和强度要逐一对齐当前训练 attacker，不能只叫同一个名字。
     从低强度开始，每档同时做 clean 回归；不得把无线干扰或阻断急停当作攻击实现方式。
  E. 相同实车协议比较 Meta-AMS、消融和传统控制器，报告所有失败及监督介入，区分训练种子和重复实车试验。

当前单车 clean 不能证明五车协同或混合攻击鲁棒性；也未开始实车在线探索训练。
本包不会因命令行参数启用攻击。本次没有改论文、旧模型、原实验配置或结果。
