#!/usr/bin/env python3
"""Bench-only chassis direction and stop test. Wheels must be suspended."""
from __future__ import print_function

import argparse
import json
import math
import signal
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import load_config


def median_or_none(values):
    return statistics.median(values) if values else None


def summarize(ack_samples, odom_samples, since):
    ack = [sample for sample in ack_samples if sample[0] >= since]
    odom = [sample for sample in odom_samples if sample[0] >= since]
    return {
        'ackermann_command_speed': median_or_none([sample[1] for sample in ack]),
        'ackermann_command_steering_angle': median_or_none([sample[2] for sample in ack]),
        'odom_linear_x': median_or_none([sample[1] for sample in odom]),
        'odom_angular_z': median_or_none([sample[2] for sample in odom]),
        'ackermann_samples': len(ack),
        'odom_samples': len(odom),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'config/tx2_car.json')
    parser.add_argument('--confirm-suspended', action='store_true',
                        help='Required: confirm the drive wheels are off the ground')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print planned commands and exit without using ROS')
    parser.add_argument('--forward-speed', type=float, default=0.08)
    parser.add_argument('--steer-speed', type=float, default=0.04)
    parser.add_argument('--steer-angle', type=float, action='append',
                        help='Desired equivalent front steering angle in radians; repeatable')
    parser.add_argument('--hold', type=float, default=2.0)
    parser.add_argument('--zero-hold', type=float, default=1.2)
    parser.add_argument('--steer-tolerance', type=float, default=0.08)
    parser.add_argument('--require-ackermann-command', action='store_true',
                        help='Fail unless cmd2ackermann publishes the expected intermediate Ackermann command')
    parser.add_argument('--require-feedback', action='store_true',
                        help=argparse.SUPPRESS)
    parser.add_argument('--log-dir', type=Path,
                        help='New directory for result.json; default runs/bench_chassis_<time>')
    args = parser.parse_args()
    require_ackermann_command = (
        args.require_ackermann_command or args.require_feedback
    )
    if args.require_feedback:
        print(
            'DEPRECATED: --require-feedback checks cmd2ackermann output only; '
            'it does not measure the physical wheel angle',
            file=sys.stderr,
            flush=True,
        )

    config = load_config(args.config)
    hardware = config['hardware']
    topics = config['topics']
    wheelbase = hardware['wheelbase_m']
    if hardware['command_mode'] != 'speed_yaw_rate':
        parser.error('This bench test requires hardware.command_mode=speed_yaw_rate')
    if wheelbase is None or not math.isfinite(float(wheelbase)) or wheelbase <= 0:
        parser.error('Measured hardware.wheelbase_m is required')
    if not 0.03 <= args.forward_speed <= 0.12:
        parser.error('--forward-speed must be in [0.03, 0.12] m/s')
    if not 0.02 <= args.steer_speed <= 0.08:
        parser.error('--steer-speed must be in [0.02, 0.08] m/s')
    steer_angles = args.steer_angle or [0.10]
    if any(not 0.03 <= angle <= 0.50 for angle in steer_angles):
        parser.error('each --steer-angle must be in [0.03, 0.50] rad')
    if not 0.005 <= args.steer_tolerance <= 0.20:
        parser.error('--steer-tolerance must be in [0.005, 0.20] rad')
    if not 0.5 <= args.hold <= 5.0 or not 0.5 <= args.zero_hold <= 5.0:
        parser.error('--hold and --zero-hold must be in [0.5, 5.0] seconds')

    steering_sign = float(hardware['steering_sign'])
    phases = []
    phases.append({
        'label': 'FORWARD',
        'speed_mps': args.forward_speed,
        'desired_delta_rad': 0.0,
        'commanded_angular_z_radps': 0.0,
    })
    for angle in steer_angles:
        for label, delta in (
            ('LEFT_POSITIVE_DELTA_%.3f' % angle, angle),
            ('RIGHT_NEGATIVE_DELTA_%.3f' % angle, -angle),
        ):
            omega = args.steer_speed * math.tan(delta) / wheelbase
            phases.append({
                'label': label,
                'speed_mps': args.steer_speed,
                'desired_delta_rad': delta,
                'commanded_angular_z_radps': omega * steering_sign,
            })

    plan = {
        'config': str(args.config),
        'chassis_topic': topics['chassis'],
        'wheelbase_m': wheelbase,
        'steering_sign': steering_sign,
        'hold_s': args.hold,
        'zero_hold_s': args.zero_hold,
        'phases': phases,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    if not args.confirm_suspended:
        parser.error('Refuse to run without --confirm-suspended (wheels must be off the ground)')

    print(
        'NOTE: /wheeltec_05/ackermann_cmd is a command sent to wheeltec_robot_node, '
        'not a measured wheel angle; visually confirm every steering phase.',
        flush=True,
    )

    import rospy
    import rosgraph
    from ackermann_msgs.msg import AckermannDriveStamped
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry

    stop_requested = [False]

    def request_stop(_signum, _frame):
        stop_requested[0] = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    rospy.init_node('ams_bench_chassis_direction_test', anonymous=True, disable_signals=True)
    try:
        wheelbase_param = float(rospy.get_param('/wheeltec_05/cmd2ackermann/wheelbase'))
    except Exception:
        wheelbase_param = None
    if wheelbase_param is None or abs(wheelbase_param - wheelbase) > 1e-6:
        rospy.signal_shutdown('preflight failed')
        raise SystemExit(
            'cmd2ackermann wheelbase is %r but config requires %r; refusing to test'
            % (wheelbase_param, wheelbase)
        )

    try:
        state = rosgraph.Master('/ams_bench_chassis_direction_test').getSystemState()
        existing_publishers = []
        for topic, nodes in state[0]:
            if topic == topics['chassis']:
                existing_publishers.extend(nodes)
    except Exception as exc:
        rospy.signal_shutdown('preflight failed')
        raise SystemExit('Cannot query ROS master for existing publishers: %s' % exc)
    if existing_publishers:
        rospy.signal_shutdown('preflight failed')
        raise SystemExit(
            'Existing publishers on %s: %s' % (topics['chassis'], ', '.join(existing_publishers))
        )

    log_dir = args.log_dir or (ROOT/'runs'/('bench_chassis_'+datetime.now().strftime('%Y%m%d_%H%M%S')))
    log_dir.mkdir(parents=True, exist_ok=False)
    result = {
        'started_wall_time': time.time(),
        'plan': plan,
        'wheelbase_param': wheelbase_param,
        'phases': [],
        'interrupted': False,
        'error': None,
    }

    publisher = rospy.Publisher(topics['chassis'], Twist, queue_size=1)
    ack_samples = []
    odom_samples = []

    def on_ackermann(message):
        ack_samples.append((
            time.monotonic(),
            float(message.drive.speed),
            float(message.drive.steering_angle),
        ))

    def on_odom(message):
        odom_samples.append((
            time.monotonic(),
            float(message.twist.twist.linear.x),
            float(message.twist.twist.angular.z),
        ))

    rospy.Subscriber('/wheeltec_05/ackermann_cmd', AckermannDriveStamped, on_ackermann, queue_size=100)
    rospy.Subscriber('/wheeltec_05/odom', Odometry, on_odom, queue_size=100)

    def publish_for(speed, angular_z, duration, interruptible=True):
        message = Twist()
        message.linear.x = float(speed)
        message.angular.z = float(angular_z)
        started = time.monotonic()
        deadline = started + duration
        while time.monotonic() < deadline:
            if interruptible and stop_requested[0]:
                break
            publisher.publish(message)
            rospy.sleep(min(0.05, max(0.0, deadline-time.monotonic())))
        return time.monotonic()

    try:
        for _ in range(40):
            if publisher.get_num_connections() >= 1:
                break
            rospy.sleep(0.05)
        if publisher.get_num_connections() < 1:
            raise RuntimeError('No subscriber connected to ' + topics['chassis'])

        publish_for(0.0, 0.0, 1.0)
        for phase in phases:
            if stop_requested[0]:
                result['interrupted'] = True
                break
            print(
                'PHASE %s: speed=%.3f m/s desired_delta=%.4f rad commanded_angular_z=%.5f rad/s'
                % (
                    phase['label'],
                    phase['speed_mps'],
                    phase['desired_delta_rad'],
                    phase['commanded_angular_z_radps'],
                ),
                flush=True,
            )
            active_start = time.monotonic()
            active_end = publish_for(
                phase['speed_mps'],
                phase['commanded_angular_z_radps'],
                args.hold,
            )
            active = summarize(ack_samples, odom_samples, max(active_start, active_end-0.6))
            zero_start = time.monotonic()
            zero_end = publish_for(0.0, 0.0, args.zero_hold)
            stopped = summarize(ack_samples, odom_samples, max(zero_start, zero_end-0.4))
            record = dict(phase)
            record['active'] = active
            record['zero'] = stopped
            commanded_angle = active['ackermann_command_steering_angle']
            record['ackermann_command_angle_error_rad'] = (
                None if commanded_angle is None
                else commanded_angle-phase['desired_delta_rad']
            )
            record['ackermann_command_direction_ok'] = (
                None if commanded_angle is None else
                (abs(commanded_angle) <= args.steer_tolerance
                 if abs(phase['desired_delta_rad']) < 1e-12
                 else commanded_angle*phase['desired_delta_rad'] > 0.0)
            )
            record['ackermann_command_angle_reached'] = (
                None if commanded_angle is None else
                abs(record['ackermann_command_angle_error_rad']) <= args.steer_tolerance
            )
            # /ackermann_cmd is the command sent to wheeltec_robot_node, not a
            # measured steering angle. Physical wheel travel requires visual
            # verification or a chassis sensor topic not used by this script.
            record['physical_wheel_angle_verified'] = False
            result['phases'].append(record)
            print('  active=%s' % json.dumps(active, sort_keys=True), flush=True)
            print('  zero=%s' % json.dumps(stopped, sort_keys=True), flush=True)
        if require_ackermann_command:
            missing = [
                phase['label'] for phase in result['phases']
                if phase['ackermann_command_angle_reached'] is not True or
                phase['ackermann_command_direction_ok'] is not True
            ]
            if missing:
                raise RuntimeError(
                    'Ackermann command check failed for: '+', '.join(missing)
                )
            result['ackermann_command_checks_passed'] = True
    except Exception as exc:
        result['error'] = repr(exc)
        raise
    finally:
        # Always force a zero command, even after an exception or SIGINT.
        try:
            publish_for(0.0, 0.0, 1.0, interruptible=False)
        finally:
            result['finished_wall_time'] = time.time()
            (log_dir/'result.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
            print('LOG_DIR='+str(log_dir), flush=True)
            rospy.signal_shutdown('done')
    return 0


if __name__ == '__main__':
    sys.exit(main())
