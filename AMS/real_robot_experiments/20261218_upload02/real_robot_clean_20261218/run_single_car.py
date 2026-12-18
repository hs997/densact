#!/usr/bin/env python3
"""Launch policy and guard for one single-car run from one terminal."""
from __future__ import print_function

import argparse
import json
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from core import NumpyActor, load_config


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / 'config' / 'tx2_circle.json'
DEFAULT_MODEL = ROOT / 'models' / 'meta_ams_s0_leader'

STOP_REASON_TEXT = {
    'single_vehicle_complete': 'circle path completed',
    'single_vehicle_endpoint_capture': (
        'endpoint captured within tolerance but strict accuracy not met'
    ),
    'endpoint_capture_hold': 'guard is holding zero speed in endpoint capture zone',
    'endpoint_capture_failed': 'endpoint capture did not remain inside its tolerance',
    'operator_estop': 'operator stop/estop service',
    'process_shutdown': 'launcher or process shutdown',
    'guard_loop_deadline': 'guard loop missed its deadline',
    'mocap_timeout': 'mocap pose timed out',
    'run_timeout': 'maximum run time exceeded',
    'policy_timeout': 'policy candidate timed out',
    'candidate_observation_timeout': 'policy observation is too old',
    'tracking_error': 'cross-track error limit exceeded',
    'heading_error': 'heading error limit exceeded',
    'vehicle_footprint_outside_geofence': 'vehicle footprint left geofence',
    'invalid_mocap': 'invalid mocap sample',
    'candidate_identity_or_nonfinite': 'invalid candidate identity or value',
    'candidate_outside_training_action_bounds': 'candidate outside action bounds',
    'stale_candidate_source': 'candidate source timestamp is stale',
    'candidate_timestamp_order': 'candidate timestamps are out of order',
}


def execution_issues(config):
    """Return settings that prevent run_node.py guard --execute from arming."""
    issues = []
    hardware = config['hardware']
    if hardware['command_mode'] == 'unconfirmed':
        issues.append('hardware.command_mode is unconfirmed')
    for key in ('protocol_confirmed', 'geometry_confirmed',
                'base_command_timeout_verified'):
        if hardware[key] is not True:
            issues.append('hardware.%s is false' % key)
    if config['mocap']['transform_confirmed'] is not True:
        issues.append('mocap.transform_confirmed is false')
    if config['safety']['geofence_confirmed'] is not True:
        issues.append('safety.geofence_confirmed is false')
    return issues


def next_run_dirs(runs_dir, run_prefix):
    """Choose the next unused matching policy/guard suffix pair."""
    prefix = str(run_prefix)
    if (not prefix or prefix in ('.', '..') or
            Path(prefix).name != prefix or '/' in prefix or '\\' in prefix):
        raise ValueError('run_prefix must be one path component')
    runs_dir = Path(runs_dir)
    for index in range(1, 10000):
        policy = runs_dir / ('%s_policy_%03d' % (prefix, index))
        guard = runs_dir / ('%s_guard_%03d' % (prefix, index))
        if not policy.exists() and not guard.exists():
            return policy, guard
    raise RuntimeError('No free run suffix below %s' % runs_dir)


def build_process_commands(python_exe, config_path, model_dir, ros_version,
                           runs_dir, run_prefix):
    """Build the exact policy/guard commands and their automatically named logs."""
    config_path = Path(config_path).resolve()
    model_dir = Path(model_dir).resolve()
    policy_dir, guard_dir = next_run_dirs(runs_dir, run_prefix)
    run_node = ROOT / 'run_node.py'
    common = [
        str(python_exe), str(run_node),
        '--ros', str(int(ros_version)),
        '--config', str(config_path),
        '--model', str(model_dir),
    ]
    policy_command = common[:2] + ['policy'] + common[2:] + [
        '--log-dir', str(policy_dir),
    ]
    guard_command = common[:2] + ['guard'] + common[2:] + [
        '--log-dir', str(guard_dir), '--execute',
    ]
    return policy_command, guard_command, policy_dir, guard_dir


def preflight(config_path, model_dir):
    config = load_config(config_path)
    issues = execution_issues(config)
    if issues:
        raise ValueError('Execution configuration is not ready: ' +
                         '; '.join(issues))
    actor = NumpyActor(model_dir)
    return config, actor.meta


def stop_reason_text(reason):
    reason = str(reason)
    key = reason.split(':', 1)[0]
    return STOP_REASON_TEXT.get(key, 'see guard reason and samples.csv')


class GuardStatusReporter(object):
    def __init__(self, periodic_s=1.0):
        self.periodic_s = float(periodic_s)
        self.last_key = None
        self.last_periodic = None

    @staticmethod
    def _value(payload, key, fmt):
        value = payload.get(key)
        if value is None:
            return ''
        try:
            return (' %s='+fmt) % (key, float(value))
        except (TypeError, ValueError):
            return ''

    def _format(self, payload, stopped=False):
        mode = payload.get('mode', 'UNKNOWN')
        reason = payload.get('reason', 'unknown')
        fields = [
            '[status]',
            'mode=%s' % mode,
            'reason=%s' % reason,
        ]
        if stopped:
            fields[0] = '[status][STOP]'
            fields.append('meaning="%s"' % stop_reason_text(reason))
            if payload.get('completed') is not None:
                fields.append('completed=%s' % payload.get('completed'))
        for key, fmt in (
            ('path_progress', '%.4f'),
            ('cross_track_error_m', '%+.4f'),
            ('heading_error_rad', '%+.4f'),
            ('speed', '%.4f'),
            ('steering', '%+.4f'),
            ('v_total', '%.4f'),
            ('delta_ff', '%+.4f'),
        ):
            value = self._value(payload, key, fmt)
            if value:
                fields.append(value.strip())
        return ' '.join(fields)

    def update(self, payload, now):
        mode = payload.get('mode', 'UNKNOWN')
        reason = payload.get('reason', 'unknown')
        key = (mode, reason)
        if key != self.last_key:
            self.last_key = key
            self.last_periodic = now
            return self._format(payload, stopped=mode == 'STOPPED')
        if mode == 'ARMED' and (
                self.last_periodic is None or
                now-self.last_periodic >= self.periodic_s):
            self.last_periodic = now
            return self._format(payload)
        return None


class RosTriggerClient(object):
    def __init__(self):
        self.rospy = None
        self.trigger_type = None
        self.status_subscriber = None

    def _ensure_initialized(self):
        if self.rospy is not None:
            return
        import rospy
        from std_srvs.srv import Trigger
        rospy.init_node(
            'ams_car05_launcher', anonymous=True, disable_signals=True
        )
        self.rospy, self.trigger_type = rospy, Trigger

    def start_status(self, topic, callback):
        self._ensure_initialized()
        from std_msgs.msg import String
        self.status_subscriber = self.rospy.Subscriber(
            topic, String, callback, queue_size=10
        )

    def call(self, service_name):
        self._ensure_initialized()
        self.rospy.wait_for_service(service_name, timeout=2.0)
        response = self.rospy.ServiceProxy(
            service_name, self.trigger_type
        )()
        return bool(response.success), str(response.message)

    def close(self):
        if self.rospy is not None:
            self.rospy.signal_shutdown('launcher exiting')


def start_line_reader(role, stream, output_lock, mocap_ready):
    def run():
        try:
            for line in iter(stream.readline, ''):
                if 'MOCAP_READY:' in line:
                    mocap_ready.set()
                with output_lock:
                    print('[%s] %s' % (role, line.rstrip()), flush=True)
        finally:
            stream.close()
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def stop_processes(processes, timeout_s=5.0):
    for role in ('guard', 'policy'):
        process = processes.get(role)
        if process is not None and process.poll() is None:
            try:
                process.send_signal(signal.SIGINT)
            except (OSError, ValueError):
                pass
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if all(process.poll() is not None for process in processes.values()):
            return
        time.sleep(0.05)
    for process in processes.values():
        if process.poll() is None:
            process.terminate()
    for process in processes.values():
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--ros', type=int, choices=[1, 2], default=1)
    parser.add_argument('--run-prefix', default='circle')
    parser.add_argument('--runs-dir', type=Path, default=ROOT / 'runs')
    parser.add_argument('--dry-run', action='store_true',
                        help='Validate and print the exact commands without starting')
    args = parser.parse_args()

    try:
        config_path = args.config.resolve()
        model_path = args.model.resolve()
        runs_dir = args.runs_dir.resolve()
        config, _ = preflight(config_path, model_path)
        policy_command, guard_command, policy_dir, guard_dir = (
            build_process_commands(
                sys.executable, config_path, model_path, args.ros,
                runs_dir, args.run_prefix
            )
        )
    except Exception as exc:
        parser.error(str(exc))

    plan = {
        'policy_command': policy_command,
        'guard_command': guard_command,
        'policy_log_dir': str(policy_dir),
        'guard_log_dir': str(guard_dir),
        'automatic_arm': False,
        'stop_keyboard': False,
        'rosbag': False,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    print('Policy log: %s' % policy_dir, flush=True)
    print('Guard log : %s' % guard_dir, flush=True)
    print('Guard starts DISARMED. No stop_keyboard or rosbag is started.',
          flush=True)

    output_lock = threading.Lock()
    mocap_ready = {
        'policy': threading.Event(),
        'guard': threading.Event(),
    }
    processes = {}
    readers = []
    stop_requested = threading.Event()

    def request_stop(_signum, _frame):
        stop_requested.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    service_client = RosTriggerClient()
    status_reporter = GuardStatusReporter(periodic_s=1.0)
    failure = None
    try:
        for role, command in (
            ('guard', guard_command),
            ('policy', policy_command),
        ):
            process = subprocess.Popen(
                command,
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1,
            )
            processes[role] = process
            readers.append(start_line_reader(
                role, process.stdout, output_lock, mocap_ready[role]
            ))

        def on_guard_status(message):
            try:
                payload = json.loads(message.data)
                line = status_reporter.update(payload, time.monotonic())
                if line:
                    with output_lock:
                        print(line, flush=True)
            except Exception as exc:
                with output_lock:
                    print('[status] failed to parse guard_status: %s' % exc,
                          flush=True)

        try:
            service_client.start_status(config['topics']['status'],
                                        on_guard_status)
        except Exception as exc:
            with output_lock:
                print('[status] monitor unavailable: %s' % exc, flush=True)

        commands = queue.Queue()
        if sys.stdin.isatty():
            def read_commands():
                while not stop_requested.is_set():
                    try:
                        commands.put(input())
                    except (EOFError, KeyboardInterrupt):
                        return
            threading.Thread(target=read_commands, daemon=True).start()
            print(
                "Commands: a/arm, s/stop, q/quit. "
                "Arm requires both nodes to report MOCAP_READY.",
                flush=True,
            )

        clean_quit = False
        while not stop_requested.is_set():
            for role, process in processes.items():
                code = process.poll()
                if code is not None:
                    failure = '%s exited unexpectedly with code %s' % (
                        role, code
                    )
                    stop_requested.set()
                    break
            if stop_requested.is_set():
                break

            while not commands.empty():
                command = commands.get_nowait().strip().lower()
                if command in ('q', 'quit'):
                    try:
                        ok, message = service_client.call('/ams/car05/stop')
                        print('STOP: success=%s message=%s' % (ok, message),
                              flush=True)
                        # Allow the guard to publish its latched STOPPED status.
                        time.sleep(0.25)
                    except Exception as exc:
                        print('STOP before quit failed: %s' % exc, flush=True)
                    clean_quit = True
                    stop_requested.set()
                    break
                if command in ('h', 'help'):
                    print(
                        'a/arm: trigger /ams/car05/arm after MOCAP_READY; '
                        's/stop: /ams/car05/stop; q/quit: stop both and exit',
                        flush=True,
                    )
                    continue
                if command in ('a', 'arm'):
                    if not all(event.is_set() for event in mocap_ready.values()):
                        print(
                            'Arm refused: waiting for MOCAP_READY from both '
                            'policy and guard.',
                            flush=True,
                        )
                        continue
                    try:
                        ok, message = service_client.call('/ams/car05/arm')
                        print('ARM: success=%s message=%s' % (ok, message),
                              flush=True)
                    except Exception as exc:
                        print('ARM failed: %s' % exc, flush=True)
                    continue
                if command in ('s', 'stop'):
                    try:
                        ok, message = service_client.call('/ams/car05/stop')
                        print('STOP: success=%s message=%s' % (ok, message),
                              flush=True)
                    except Exception as exc:
                        print('STOP failed: %s' % exc, flush=True)
                    continue
                if command:
                    print("Unknown command '%s'; use a, s or q." % command,
                          flush=True)
            time.sleep(0.05)
        if clean_quit:
            print('Quitting: stopping guard and policy...', flush=True)
    finally:
        stop_processes(processes)
        for reader in readers:
            reader.join(timeout=1.0)
        service_client.close()

    if failure:
        print(failure, file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
