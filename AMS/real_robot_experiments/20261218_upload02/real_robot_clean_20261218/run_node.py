#!/usr/bin/env python3
"""Run either the shadow/clean actor or the independent latched command guard.

Neither role publishes to the chassis without guard --execute. No motion is
possible until explicit arming plus verified commissioning settings.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse
import csv
import fcntl
import json
import math
import signal
import sys
import threading
import time
from pathlib import Path

from core import (Guard, NumpyActor, PoseTracker, decode_pose, leader_action,
                  leader_observation, load_config, path_command_mapping,
                  path_reference, pose_fresh, runtime_identity)
from path import circle_policy_hint

MOCAP_READY_SETTLE_S = 0.5
MOCAP_ARM_WAIT_S = 5.0


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('role', choices=['policy', 'guard'])
    parser.add_argument('--ros', type=int, choices=[1, 2], default=1)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--log-dir', type=Path, required=True, help='Must not already exist')
    parser.add_argument('--execute', action='store_true', help='Guard only: create the physical chassis publisher')
    args = parser.parse_args()
    if args.role == 'policy' and args.execute:
        parser.error('Only the independent guard may execute chassis commands')
    config = load_config(args.config)
    actor = NumpyActor(args.model)
    profile, identity = actor.meta['profile'], runtime_identity(config, actor.meta)
    if args.execute:
        h = config['hardware']
        if h['command_mode'] == 'unconfirmed' or not all(h[k] is True for k in
                ['protocol_confirmed', 'geometry_confirmed', 'base_command_timeout_verified']):
            parser.error('Confirm protocol, measured geometry and independent base command timeout first')
        if not config['mocap']['transform_confirmed'] or not config['safety']['geofence_confirmed']:
            parser.error('Confirm mocap transform and measured geofence first')
    # Avoid duplicate same-host publishers. Other hosts/controllers must also be stopped.
    lockfile = None
    if args.role == 'guard':
        import hashlib
        key = hashlib.sha256(config['topics']['chassis'].encode()).hexdigest()[:16]
        lockfile = open('/tmp/ams_guard_'+key+'.lock', 'a')
        try:
            fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            parser.error('A guard for this chassis topic is already running on this host')
    args.log_dir.mkdir(parents=True, exist_ok=False)
    (args.log_dir/'session.json').write_text(json.dumps(dict(config=config, model=actor.meta,
        role=args.role, ros=args.ros, execute=args.execute, runtime_identity=identity,
        started_wall_time=time.time(), argv=sys.argv, status='started'), indent=2)+'\n')
    from ros_io import ROSBus
    bus = ROSBus(args.ros, 'ams_car05_'+args.role)
    stop_event, lock = threading.Event(), threading.RLock()
    tracker = PoseTracker(config)
    guard = Guard(config, profile, identity)
    last_error = ['']
    publisher = bus.publisher(config['topics']['candidate'], bus.TwistStamped) if args.role == 'policy' else None
    chassis = bus.publisher(config['topics']['chassis'], bus.Twist) if args.execute else None
    status_pub = bus.publisher(config['topics']['status'], bus.String) if args.role == 'guard' else None
    output = open(str(args.log_dir/'samples.csv'), 'x', newline='')
    fields = ['wall_time','monotonic_time','role','source_stamp','mode','reason','x','y','yaw',
              'vx_body','vy_body','yaw_rate','observation','raw_action','semantic_action',
              'centerline_correction','path_type','path_progress','cross_track_error_m',
              'heading_error_rad','curvature_ref','delta_ff','delta_actor','delta_total',
              'v_actor_x','speed_factor','v_total','speed','steering','angular_z',
              'limited','completed']
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader(); output.flush()
    last_flush = [time.monotonic()]
    mocap_ready = [False]
    mocap_fresh_since = [None]
    mocap_wait_log_time = [0.0]
    mocap_reject_log_time = [0.0]
    path_angle = [None]

    def write_row(values):
        row = dict(wall_time=time.time(), monotonic_time=time.monotonic(), role=args.role)
        row.update(values)
        writer.writerow({k: row.get(k, '') for k in fields})
        now = time.monotonic()
        if now-last_flush[0] >= 0.5:
            output.flush()
            last_flush[0] = now

    def on_pose(message):
        with lock:
            try:
                expected = config['mocap']['expected_frame_id']
                if expected and message.header.frame_id != expected:
                    raise ValueError('Unexpected mocap frame_id')
                p, q = message.pose.position, message.pose.orientation
                xyz = decode_pose((p.x,p.y,p.z), (q.x,q.y,q.z,q.w), config['mocap'])
                state = tracker.push(*xyz, stamp=bus.stamp(message), receive_mono=time.monotonic(), ros_now=bus.now())
                guard.update_pose(state)
                last_error[0] = ''
                if tracker.last_rejection is not None:
                    now = time.monotonic()
                    if now-mocap_reject_log_time[0] >= 0.5:
                        rejection = tracker.last_rejection
                        print(
                            'MOCAP_REJECTED: speed=%.3f m/s yaw_rate=%.3f rad/s '
                            'stamp=%.6f; keeping previous pose (count=%d)' % (
                                rejection['linear_speed_mps'],
                                rejection['yaw_rate_rps'],
                                rejection['stamp'],
                                tracker.rejected_count,
                            ),
                            flush=True,
                        )
                        mocap_reject_log_time[0] = now
            except Exception as exc:
                guard.stop('invalid_mocap: '+str(exc))
                tracker.state = None
                guard.state = None
                last_error[0] = str(exc)

    def on_candidate(message):
        with lock:
            t = message.twist
            if any(v != 0 for v in [t.linear.y,t.linear.z,t.angular.x,t.angular.y]):
                guard.stop('unexpected_candidate_fields'); return
            guard.receive_candidate(t.linear.x,t.angular.z,bus.stamp(message),time.monotonic(),bus.now(),message.header.frame_id)

    def arm():
        if not args.execute:
            return False, 'guard is in shadow mode; no physical publisher'
        deadline = time.monotonic() + MOCAP_ARM_WAIT_S
        while time.monotonic() < deadline:
            with lock:
                current = dict(tracker.state) if tracker.state else None
            if mocap_ready[0] and pose_fresh(current, config, time.monotonic(), bus.now()):
                break
            time.sleep(0.02)
        with lock:
            if not mocap_ready[0] or not pose_fresh(guard.state, config, time.monotonic(), bus.now()):
                return False, 'waiting_for_initial_mocap_data'
            return guard.arm(time.monotonic(), bus.now())

    def emergency_stop():
        with lock:
            guard.stop('operator_estop')
            if chassis is not None: chassis.publish(bus.twist())
        return True, 'latched stop; explicit arm required to resume'

    def shutdown(signum, frame):
        stop_event.set()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    bus.subscribe(config['topics']['mocap'], bus.PoseStamped, on_pose, sensor=True)
    if args.role == 'guard':
        bus.subscribe(config['topics']['candidate'], bus.TwistStamped, on_candidate)
        bus.subscribe(config['topics']['estop'], bus.Bool, lambda msg: emergency_stop() if msg.data else None)
        bus.trigger('/ams/car05/arm', arm)
        bus.trigger('/ams/car05/stop', emergency_stop)
    print('role=%s ros=%d execute=%s identity=%s' % (args.role,args.ros,args.execute,identity), flush=True)
    print('Hardware output only from guard --execute, initially DISARMED. Logs: '+str(args.log_dir), flush=True)
    print('Waiting for stable mocap data (%.2f s) before experiment...' % MOCAP_READY_SETTLE_S, flush=True)
    period, last_stamp, status_time = 1.0/config['control']['rate_hz'], None, 0.0
    failure = None
    try:
        while bus.ok() and not stop_event.is_set():
            start = time.monotonic()
            with lock:
                check_now = time.monotonic()
                check_ros_now = bus.now()
                state_for_readiness = dict(tracker.state) if tracker.state else None
            fresh = pose_fresh(state_for_readiness, config, check_now, check_ros_now)
            if fresh:
                if mocap_fresh_since[0] is None:
                    mocap_fresh_since[0] = check_now
                if not mocap_ready[0] and check_now-mocap_fresh_since[0] >= MOCAP_READY_SETTLE_S:
                    mocap_ready[0] = True
                    print('MOCAP_READY: stable pose received for %.2f s' % (check_now-mocap_fresh_since[0]), flush=True)
            else:
                mocap_fresh_since[0] = None
                if not mocap_ready[0] and check_now-mocap_wait_log_time[0] >= 1.0:
                    print('WAITING_MOCAP: no stable fresh pose yet', flush=True)
                    mocap_wait_log_time[0] = check_now
            if args.role == 'policy':
                state = state_for_readiness
                if mocap_ready[0] and fresh and state['stamp'] != last_stamp:
                    hint = path_angle[0]
                    if config.get('path', {}).get('type') == 'circle':
                        hint = circle_policy_hint(state, config, hint)
                    ref = path_reference(state, config, profile, q_hint=hint)
                    path_angle[0] = ref.get('path_angle')
                    observation = leader_observation(state, profile, config, path_ref=ref)
                    raw = actor(observation)
                    physical, semantic, correction = leader_action(raw, state, profile, config)
                    mapped = path_command_mapping(
                        physical[0], physical[1], ref, config
                    )
                    # Stamp denotes the input observation, not completion time of potentially slow inference.
                    if pose_fresh(state, config, time.monotonic(), bus.now()):
                        publisher.publish(bus.candidate_message(physical[0],physical[1],state['stamp'],identity))
                        write_row(dict(state, source_stamp=state['stamp'], mode='CANDIDATE_ONLY',
                            observation=json.dumps(observation.tolist()), raw_action=json.dumps(raw.tolist()),
                            semantic_action=json.dumps(semantic.tolist()), centerline_correction=correction,
                            path_type=ref['path_type'], path_progress=ref['progress'],
                            cross_track_error_m=ref['signed_cross_track_error'],
                            heading_error_rad=ref['heading_error'],
                            curvature_ref=ref['curvature_ref'],
                            **mapped,
                            speed=physical[0], steering=physical[1]))
                    last_stamp = state['stamp']
                elif start-status_time >= 1:
                    reason = last_error[0] or (
                        'waiting_for_initial_mocap' if not mocap_ready[0] else 'waiting_for_fresh_pose'
                    )
                    write_row(dict(
                        mode='WAITING', reason=reason,
                        path_type=config.get('path', {}).get('type', 'straight'),
                    ))
                    status_time = start
            else:
                # Publish while holding the state lock: a concurrent stop cannot be overwritten by an old nonzero tick.
                with lock:
                    tick_now = time.monotonic()
                    tick_ros_now = bus.now()
                    result = guard.tick(tick_now, tick_ros_now)
                    if chassis is not None: chassis.publish(bus.twist(result['speed'],result['angular_z']))
                    state = dict(guard.state) if guard.state else {}
                    row = dict(state, source_stamp=state.get('stamp',''))
                    row.update(result)
                    write_row(row)
                    if start-status_time >= 0.2:
                        msg = bus.String(); msg.data = json.dumps(dict(result, execute=args.execute, identity=identity))
                        status_pub.publish(msg); status_time = start
            stop_event.wait(max(0, period-(time.monotonic()-start)))
    except Exception as exc:
        failure = repr(exc)
        raise
    finally:
        # Does not cover SIGKILL/power loss: a base watchdog is a separate commissioning requirement.
        try:
            with lock:
                final_mode, final_reason, completed = guard.mode, guard.reason, guard.completed
                guard.stop('process_shutdown')
                if chassis is not None:
                    for _ in range(3):
                        chassis.publish(bus.twist()); time.sleep(0.02)
            (args.log_dir/'result.json').write_text(json.dumps(dict(ended_wall_time=time.time(),
                status='error' if failure else 'stopped', error=failure, role=args.role,
                execute=args.execute, final_guard_mode=final_mode, final_guard_reason=final_reason,
                single_vehicle_completed=completed, partial_data_preserved=True),indent=2)+'\n')
        finally:
            output.close(); bus.close()
            if lockfile is not None: lockfile.close()


if __name__ == '__main__':
    main()
