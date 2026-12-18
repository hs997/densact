"""Offline tests for the one-terminal policy/guard launcher."""
import copy
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import load_config
from run_single_car import (GuardStatusReporter, build_process_commands,
                            execution_issues, next_run_dirs,
                            stop_reason_text)


class SingleCarLauncherTests(unittest.TestCase):
    def test_run_suffix_increments_automatically(self):
        with tempfile.TemporaryDirectory() as directory:
            runs = Path(directory)
            (runs / 'circle_policy_001').mkdir()
            policy, guard = next_run_dirs(runs, 'circle')
            self.assertEqual(policy.name, 'circle_policy_002')
            self.assertEqual(guard.name, 'circle_guard_002')

    def test_commands_include_roles_logs_and_guard_execute(self):
        with tempfile.TemporaryDirectory() as directory:
            policy, guard, policy_log, guard_log = build_process_commands(
                'python3', ROOT / 'config/tx2_circle.json',
                ROOT / 'models/meta_ams_s0_leader', 1,
                Path(directory), 'circle'
            )
            self.assertEqual(policy[2], 'policy')
            self.assertEqual(guard[2], 'guard')
            self.assertIn('--execute', guard)
            self.assertNotIn('--execute', policy)
            self.assertEqual(policy[policy.index('--log-dir') + 1],
                             str(policy_log))
            self.assertEqual(guard[guard.index('--log-dir') + 1],
                             str(guard_log))
            joined = ' '.join(policy + guard)
            self.assertNotIn('stop_keyboard', joined)
            self.assertNotIn('rosbag', joined)

    def test_execution_requirements_match_guard_preconditions(self):
        config = copy.deepcopy(
            load_config(ROOT / 'config/tx2_circle.json')
        )
        config['mocap']['transform_confirmed'] = False
        self.assertIn('mocap.transform_confirmed is false',
                      execution_issues(config))
        config['mocap']['transform_confirmed'] = True
        self.assertEqual(execution_issues(config), [])

    def test_status_reporter_prints_progress_and_stop_reason(self):
        reporter = GuardStatusReporter(periodic_s=1.0)
        running = {
            'mode': 'ARMED', 'reason': 'running',
            'path_progress': 0.25, 'speed': 0.3,
        }
        self.assertIn('mode=ARMED', reporter.update(running, 10.0))
        self.assertIsNone(reporter.update(running, 10.5))
        self.assertIn('path_progress=0.2500',
                      reporter.update(running, 11.1))

        stopped = {
            'mode': 'STOPPED', 'reason': 'policy_timeout',
            'completed': False,
        }
        line = reporter.update(stopped, 11.2)
        self.assertIn('[status][STOP]', line)
        self.assertIn('reason=policy_timeout', line)
        self.assertIn('policy candidate timed out', line)
        self.assertIsNone(reporter.update(stopped, 11.4))
        self.assertIn('circle path completed',
                      stop_reason_text('single_vehicle_complete'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
