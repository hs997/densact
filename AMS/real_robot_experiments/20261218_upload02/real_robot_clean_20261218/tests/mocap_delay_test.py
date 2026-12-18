#!/usr/bin/env python3
"""Record mocap pose arrival timing for a fixed duration into runs/<session>/."""
from __future__ import print_function

import argparse
import bisect
import csv
import json
import math
import signal
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered)-1, max(0, int(round(q*(len(ordered)-1)))))
    return ordered[index]


def timing_summary(values):
    if not values:
        return {'count': 0}
    return {
        'count': len(values),
        'min_ms': round(min(values)*1000.0, 3),
        'p10_ms': round(percentile(values, 0.10)*1000.0, 3),
        'median_ms': round(statistics.median(values)*1000.0, 3),
        'p90_ms': round(percentile(values, 0.90)*1000.0, 3),
        'max_ms': round(max(values)*1000.0, 3),
        'gt_20ms': sum(value > 0.020 for value in values),
        'gt_40ms': sum(value > 0.040 for value in values),
        'gt_60ms': sum(value > 0.060 for value in values),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'config/tx2_car.json')
    parser.add_argument('--duration', type=float, default=10.0,
                        help='Recording duration after the first pose message')
    parser.add_argument('--startup-timeout', type=float, default=10.0,
                        help='Maximum wait for the first pose message')
    parser.add_argument('--output-dir', type=Path,
                        help='Output directory; default runs/mocap_delay_<timestamp>')
    args = parser.parse_args()

    if not 1.0 <= args.duration <= 120.0:
        parser.error('--duration must be in [1, 120] seconds')
    if not 1.0 <= args.startup_timeout <= 60.0:
        parser.error('--startup-timeout must be in [1, 60] seconds')

    config_path = args.config if args.config.is_absolute() else (Path.cwd()/args.config)
    config_path = config_path.resolve()
    config = json.loads(config_path.read_text())
    topic = config.get('topics', {}).get('mocap')
    if not topic:
        parser.error('Config has no topics.mocap: %s' % config_path)

    output_dir = args.output_dir or (
        ROOT/'runs'/('mocap_delay_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    csv_path = output_dir/'pose_intervals.csv'
    summary_path = output_dir/'summary.json'

    import rospy
    from geometry_msgs.msg import PoseStamped

    stop_requested = [False]

    def request_stop(_signum, _frame):
        stop_requested[0] = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    rospy.init_node('ams_mocap_delay_test', anonymous=True, disable_signals=True)

    rows = []
    first_recv = [None]
    recording = [True]

    def on_pose(message):
        recv_mono = time.monotonic()
        if not recording[0]:
            return
        if first_recv[0] is None:
            first_recv[0] = recv_mono
        if recv_mono - first_recv[0] > args.duration:
            recording[0] = False
            return

        position = message.pose.position
        quaternion = message.pose.orientation
        qnorm = math.sqrt(
            quaternion.x**2 + quaternion.y**2 + quaternion.z**2 + quaternion.w**2
        )
        if qnorm > 1e-9:
            qx, qy, qz, qw = (
                quaternion.x/qnorm,
                quaternion.y/qnorm,
                quaternion.z/qnorm,
                quaternion.w/qnorm,
            )
            yaw = math.atan2(2.0*(qw*qz + qx*qy), 1.0-2.0*(qy*qy + qz*qz))
        else:
            yaw = None

        rows.append({
            'recv_monotonic_s': recv_mono,
            'recv_wall_s': time.time(),
            'ros_now_s': rospy.Time.now().to_sec(),
            'header_stamp_s': message.header.stamp.to_sec(),
            'frame_id': message.header.frame_id,
            'x': position.x,
            'y': position.y,
            'z': position.z,
            'yaw_rad': yaw,
        })

    subscriber = rospy.Subscriber(
        topic, PoseStamped, on_pose, queue_size=2000, tcp_nodelay=True
    )
    wait_started = time.monotonic()
    while (
        not stop_requested[0]
        and first_recv[0] is None
        and time.monotonic()-wait_started < args.startup_timeout
    ):
        rospy.sleep(0.02)

    if first_recv[0] is None:
        recording[0] = False
        rospy.signal_shutdown('no mocap')
        raise SystemExit(
            'No pose messages on %s within %.1f s' % (topic, args.startup_timeout)
        )

    startup_wait_s = first_recv[0]-wait_started
    record_end = first_recv[0]+args.duration
    while not stop_requested[0] and time.monotonic() < record_end:
        rospy.sleep(0.02)
    recording[0] = False
    subscriber.unregister()
    rospy.signal_shutdown('done')

    rows = [
        row for row in rows
        if first_recv[0] <= row['recv_monotonic_s'] <= record_end
    ]

    fields = [
        'seq', 'recv_monotonic_s', 'recv_wall_s', 'ros_now_s', 'header_stamp_s',
        'receive_dt_ms', 'header_dt_ms', 'local_age_ms', 'frame_id',
        'x', 'y', 'z', 'yaw_rad',
    ]
    previous = None
    with csv_path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(rows):
            if previous is None:
                receive_dt_ms = ''
                header_dt_ms = ''
            else:
                receive_dt_ms = round(
                    (row['recv_monotonic_s']-previous['recv_monotonic_s'])*1000.0, 3
                )
                header_dt_ms = round(
                    (row['header_stamp_s']-previous['header_stamp_s'])*1000.0, 3
                )
            writer.writerow({
                'seq': index,
                'recv_monotonic_s': '%.9f' % row['recv_monotonic_s'],
                'recv_wall_s': '%.9f' % row['recv_wall_s'],
                'ros_now_s': '%.9f' % row['ros_now_s'],
                'header_stamp_s': '%.9f' % row['header_stamp_s'],
                'receive_dt_ms': receive_dt_ms,
                'header_dt_ms': header_dt_ms,
                'local_age_ms': round(
                    (row['ros_now_s']-row['header_stamp_s'])*1000.0, 3
                ),
                'frame_id': row['frame_id'],
                'x': row['x'],
                'y': row['y'],
                'z': row['z'],
                'yaw_rad': row['yaw_rad'],
            })
            previous = row

    receive_dt = [
        rows[i]['recv_monotonic_s']-rows[i-1]['recv_monotonic_s']
        for i in range(1, len(rows))
    ]
    header_dt = [
        rows[i]['header_stamp_s']-rows[i-1]['header_stamp_s']
        for i in range(1, len(rows))
    ]
    local_age = [row['ros_now_s']-row['header_stamp_s'] for row in rows]
    recv_times = [row['recv_monotonic_s'] for row in rows]
    header_stamps = [row['header_stamp_s'] for row in rows]

    simulated_ticks = 0
    simulated_new_stamps = 0
    if recv_times:
        tick = recv_times[0]
        last_stamp = None
        while tick <= recv_times[-1]:
            index = bisect.bisect_right(recv_times, tick)-1
            if index >= 0:
                stamp = header_stamps[index]
                if stamp != last_stamp:
                    simulated_new_stamps += 1
                    last_stamp = stamp
            simulated_ticks += 1
            tick += 0.02

    span_s = (rows[-1]['recv_monotonic_s']-rows[0]['recv_monotonic_s']) if len(rows) > 1 else 0.0
    summary = {
        'started_wall_time': time.time()-span_s-args.duration,
        'finished_wall_time': time.time(),
        'config': str(config_path),
        'topic': topic,
        'duration_requested_s': args.duration,
        'startup_wait_s': round(startup_wait_s, 6),
        'recorded_span_s': round(span_s, 6),
        'message_count': len(rows),
        'unique_header_stamps': len(set(header_stamps)),
        'avg_rate_hz': round((len(rows)-1)/span_s, 3) if span_s > 0 else None,
        'receive_dt': timing_summary(receive_dt),
        'header_dt': timing_summary(header_dt),
        'local_age': timing_summary(local_age),
        'frame_mismatches': sum(
            bool(config.get('mocap', {}).get('expected_frame_id'))
            and row['frame_id'] != config['mocap']['expected_frame_id']
            for row in rows
        ),
        'simulated_50hz_ticks': simulated_ticks,
        'simulated_50hz_new_stamps': simulated_new_stamps,
        'simulated_50hz_new_stamp_rate_hz': (
            round(simulated_new_stamps/span_s, 3) if span_s > 0 else None
        ),
        'interrupted': bool(stop_requested[0]),
        'note': (
            'header_stamp is client ROS publish time when '
            'vrpn_client_ros use_server_time is false'
        ),
        'files': {
            'csv': str(csv_path),
            'summary': str(summary_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2)+'\n')

    print('CSV='+str(csv_path))
    print('SUMMARY='+str(summary_path))
    print('messages=%d avg_rate_hz=%s' % (len(rows), summary['avg_rate_hz']))
    print('startup_wait_ms=%.1f' % (startup_wait_s*1000.0))
    print('receive_dt_ms='+json.dumps(summary['receive_dt'], sort_keys=True))
    print('header_dt_ms='+json.dumps(summary['header_dt'], sort_keys=True))
    print('simulated_50hz_new_stamp_rate_hz=%s' % summary['simulated_50hz_new_stamp_rate_hz'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
