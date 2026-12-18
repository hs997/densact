"""Offline geometry, policy and guard tests for the tx2 circle path."""
import copy
import hashlib
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import (Guard, NumpyActor, decode_pose, leader_action,
                  leader_observation, load_config, path_reference,
                  runtime_identity)
from path import circle_policy_hint


class CircleTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(ROOT/'config/tx2_circle.json')
        self.meta = json.loads(
            (ROOT/'models/meta_ams_s0_leader/metadata.json').read_text()
        )
        self.profile = self.meta['profile']
        self.transition_angle = self.config['path']['transition_angle_rad']
        self.guide_angle = (
            self.config['path']['guide_arc_m'] /
            self.config['path']['inner_radius_m']
        )
        self.outer_start = (
            self.guide_angle + self.transition_angle
        )
        self.outer_end = (
            self.outer_start + self.config['path']['outer_arc_angle_rad']
        )

    def path_point(self, q, normal_offset=0.0):
        p = self.config['path']
        if q <= self.guide_angle:
            radius, dr = p['inner_radius_m'], 0.0
        elif q < self.outer_start:
            u = (q-self.guide_angle)/self.transition_angle
            smooth = 10.0*u**3-15.0*u**4+6.0*u**5
            ds = 30.0*u**2-60.0*u**3+30.0*u**4
            radius = p['inner_radius_m']+(
                p['outer_radius_m']-p['inner_radius_m']
            )*smooth
            dr = (
                (p['outer_radius_m']-p['inner_radius_m'])*ds /
                self.transition_angle
            )
        else:
            radius, dr = p['outer_radius_m'], 0.0
        phi = p['start_polar_angle_rad']+q
        x = radius*math.cos(phi)
        y = radius*math.sin(phi)
        heading = math.atan2(
            math.sin(phi+math.atan2(radius, dr)),
            math.cos(phi+math.atan2(radius, dr)),
        )
        x += normal_offset*(-math.sin(heading))
        y += normal_offset*math.cos(heading)
        return x, y, heading, radius

    def state(self, q=0.0, stamp=100.0, normal_offset=0.0, yaw_offset=0.0):
        x, y, heading, _ = self.path_point(q, normal_offset)
        return dict(
            x=x, y=y, yaw=heading+yaw_offset, stamp=stamp,
            receive_mono=stamp, ready=True, vx_body=0.0,
            vy_body=0.0, vx_world=0.0, vy_world=0.0, yaw_rate=0.0,
        )

    def ready_guard(self):
        self.config['mocap']['transform_confirmed'] = True
        guard = Guard(self.config, self.profile, 'test')
        guard.update_pose(self.state(0.0))
        ok, reason = guard.arm(100.0, 100.0)
        self.assertTrue(ok, reason)
        return guard

    def feed(self, guard, stamp, q, v=.48, delta=0.0, normal_offset=0.0):
        guard.update_pose(self.state(
            q, stamp=stamp, normal_offset=normal_offset
        ))
        guard.receive_candidate(v, delta, stamp, stamp, stamp, 'test')
        return guard.tick(stamp, stamp)

    def test_tx2_circle_config_and_runtime_identity(self):
        c = self.config
        self.assertEqual(c['hardware']['wheelbase_m'], 0.32)
        self.assertEqual(c['hardware']['steering_sign'], 1)
        self.assertEqual(c['safety']['max_speed_mps'], 0.55)
        self.assertEqual(c['safety']['max_steering_rad'], 0.50)
        self.assertEqual(c['safety']['max_yaw_rate_rps'], 0.35)
        self.assertEqual(c['control']['max_run_s'], 70.0)
        self.assertEqual(c['mocap']['timeout_s'], 0.20)
        self.assertEqual(c['mocap']['max_source_age_s'], 0.20)
        self.assertEqual(c['mocap']['max_sample_gap_s'], 0.20)
        self.assertIsInstance(c['mocap']['transform_confirmed'], bool)
        self.assertEqual(c['path']['type'], 'circle')
        self.assertFalse(c['path']['centerline_shield_enabled'])
        self.assertEqual(c['safety']['model_geofence']['radius_m'], 3.0)
        self.assertAlmostEqual(c['path']['guide_arc_m'], 2.0*math.pi, places=9)
        self.assertAlmostEqual(
            c['path']['outer_arc_angle_rad'], math.pi, places=9
        )
        self.assertEqual(c['path']['completion_progress'], 2.0)
        self.assertEqual(c['path']['endpoint_capture_lateral_m'], 0.15)
        self.assertEqual(c['path']['endpoint_capture_heading_rad'], 0.12)
        self.assertEqual(c['path']['finish_dwell_s'], 0.5)
        self.assertGreater(
            c['path']['endpoint_capture_lateral_m'],
            self.profile['completion']['lateral_m'],
        )
        self.assertGreater(
            c['safety']['command_timeout_s'],
            c['mocap']['timeout_s'],
        )
        unconfirmed = copy.deepcopy(c)
        unconfirmed['mocap']['transform_confirmed'] = False
        guard = Guard(unconfirmed, self.profile, 'test')
        guard.update_pose(self.state(0.0))
        self.assertEqual(
            guard.arm(100.0, 100.0),
            (False, 'commissioning_fields_not_confirmed'),
        )
        first = runtime_identity(c, self.meta)
        changed = copy.deepcopy(c)
        changed['path']['transition_angle_rad'] += 0.01
        self.assertNotEqual(first, runtime_identity(changed, self.meta))

    def test_scheme_a_transform_maps_start_and_center(self):
        mocap = copy.deepcopy(self.config['mocap'])
        mocap['marker_to_body_yaw_rad'] = 0.0
        angle = math.pi/2.0
        quaternion = (0.0, 0.0, math.sin(angle/2.0), math.cos(angle/2.0))
        start = decode_pose((1.0, 0.15, 0.0), quaternion, mocap)
        self.assertAlmostEqual(start[0], 0.0, places=9)
        self.assertAlmostEqual(start[1], -1.0, places=9)
        self.assertAlmostEqual(start[2], 0.0, places=9)
        center = decode_pose((0.0, 0.15, 0.0), quaternion, mocap)
        self.assertAlmostEqual(center[0], 0.0, places=9)
        self.assertAlmostEqual(center[1], 0.0, places=9)
        wrong_marker = decode_pose((1.0, 0.0, 0.0), quaternion, mocap)
        self.assertGreater(
            math.hypot(wrong_marker[0], wrong_marker[1]+1.0),
            self.config['safety']['arm_position_tolerance_m'],
        )

    def test_reference_on_all_segments_and_signed_normal_error(self):
        samples = [
            (0.0, 0.0, 'guide'),
            (math.pi/2.0, 0.0, 'guide'),
            (self.guide_angle, 0.0, 'guide'),
            (self.guide_angle+0.2, 0.2/self.transition_angle, 'transition'),
            (self.guide_angle+1.5, 1.5/self.transition_angle, 'transition'),
            (self.guide_angle+2.8, 2.8/self.transition_angle, 'transition'),
            (self.outer_start, 1.0, 'outer'),
            (self.outer_start+0.7, 1.0+0.7/math.pi, 'outer'),
            (self.outer_end, 2.0, 'outer'),
        ]
        for q, expected_progress, segment in samples:
            x, y, heading, _ = self.path_point(q)
            ref = path_reference(
                dict(x=x, y=y, yaw=heading), self.config, self.profile,
                q_hint=q
            )
            self.assertEqual(ref['segment'], segment)
            self.assertAlmostEqual(ref['progress'], expected_progress, places=3)
            self.assertAlmostEqual(ref['signed_cross_track_error'], 0.0, places=6)
            self.assertAlmostEqual(ref['heading_error'], 0.0, places=6)
        for q in (math.pi/2.0, self.guide_angle+0.2,
                  self.guide_angle+2.8, self.outer_start+0.7):
            for offset, sign in ((-0.1, -1.0), (0.1, 1.0)):
                state = self.state(q, normal_offset=offset)
                ref = path_reference(
                    state, self.config, self.profile, q_hint=q
                )
                self.assertAlmostEqual(
                    ref['signed_cross_track_error'], sign*0.1, places=3
                )

    def test_previous_path_angle_tracks_one_full_guide_lap(self):
        hint = None
        for index in range(201):
            q = self.outer_end*index/200.0
            ref = path_reference(
                self.state(q), self.config, self.profile, q_hint=hint
            )
            self.assertAlmostEqual(ref['path_angle'], q, places=3)
            hint = ref['path_angle']
        self.assertAlmostEqual(ref['progress'], 2.0, places=6)

    def test_feedforward_speed_factor_and_max_actor_mapping(self):
        start_ref = path_reference(
            dict(x=0.0, y=-1.0, yaw=0.0), self.config, self.profile
        )
        self.assertAlmostEqual(start_ref['curvature_ref'], 1.0, places=9)
        self.assertAlmostEqual(start_ref['delta_ff'], 0.3097029445, places=8)
        self.assertAlmostEqual(start_ref['speed_factor'], 0.5, places=9)
        outer_ref = path_reference(
            self.state(self.outer_start+0.5), self.config, self.profile,
            q_hint=self.outer_start+0.5
        )
        self.assertAlmostEqual(outer_ref['curvature_ref'], 0.5, places=9)
        self.assertAlmostEqual(outer_ref['delta_ff'], 0.1586552622, places=8)
        self.assertAlmostEqual(outer_ref['speed_factor'], 1.0, places=9)

        guard = self.ready_guard()
        start_result = self.feed(guard, 100.02, 0.0, v=.48, delta=0.0)
        self.assertTrue(set([
            'path_type', 'path_progress', 'cross_track_error_m',
            'heading_error_rad', 'curvature_ref', 'delta_ff',
            'delta_actor', 'delta_total', 'v_actor_x', 'speed_factor',
            'v_total',
        ]).issubset(start_result))
        self.assertAlmostEqual(start_result['v_total'], 0.25, places=6)
        self.assertAlmostEqual(start_result['speed_factor'], 0.5, places=9)
        self.assertAlmostEqual(start_result['delta_total'], 0.3097029445, places=8)
        self.assertAlmostEqual(start_result['delta_actor'], 0.0, places=9)

        for index in range(1, 111):
            q = index*0.1
            result = self.feed(guard, 100.02+index*0.02, q)
        self.assertEqual(result['reason'], 'running')
        self.assertAlmostEqual(result['speed_factor'], 1.0, places=9)
        self.assertAlmostEqual(result['delta_ff'], 0.1586552622, places=8)
        self.assertAlmostEqual(result['delta_total'], 0.1586552622, places=8)
        self.assertAlmostEqual(result['v_total'], 0.5, places=6)

    def test_transition_is_left_turn_and_speed_rises_smoothly(self):
        guard = self.ready_guard()
        guard.path_angle = self.guide_angle
        speeds = []
        delta_totals = []
        curvature = []
        confidence = []
        steps = 40
        for index in range(steps+1):
            u = index/float(steps)
            q = self.guide_angle+u*self.transition_angle
            stamp = 100.02+index*0.02
            if index == 0:
                q = self.guide_angle+0.000001
            result = self.feed(guard, stamp, q, v=.48, delta=0.0)
            self.assertEqual(result['reason'], 'running')
            speeds.append(result['v_total'])
            delta_totals.append(result['delta_total'])
            curvature.append(result['curvature_ref'])
            confidence.append(
                result['v_total']*result['curvature_ref']
            )
        self.assertTrue(all(value > 0.0 for value in delta_totals))
        self.assertTrue(all(value > 0.0 for value in curvature))
        self.assertTrue(all(
            speeds[index+1] >= speeds[index]-1e-9
            for index in range(len(speeds)-1)
        ))
        self.assertAlmostEqual(speeds[0], 0.25, places=3)
        self.assertAlmostEqual(speeds[-1], 0.5, places=6)
        self.assertLess(max(confidence), 0.35)
        self.assertAlmostEqual(max(confidence), 0.300325, places=3)

    def test_policy_uses_circle_error_and_disables_centerline_shield(self):
        state = dict(x=0.0, y=-0.9, yaw=0.2, vx_body=0.2, vy_body=0.0,
                     yaw_rate=0.01)
        ref = path_reference(state, self.config, self.profile)
        observation = leader_observation(
            state, self.profile, self.config, path_ref=ref
        )
        self.assertAlmostEqual(float(observation[7]), 0.1, places=6)
        self.assertAlmostEqual(
            float(observation[8]), math.sin(0.2-ref['heading_ref']), places=6
        )
        physical, semantic, correction = leader_action(
            np.asarray([10.0, 10.0]), state, self.profile, self.config
        )
        np.testing.assert_allclose(physical, [0.48, 0.128], atol=1e-7)
        np.testing.assert_allclose(semantic, [0.4, 0.4], atol=1e-7)
        self.assertEqual(correction, 0.0)

    def test_actor_runs_on_circle_observations_with_original_weights(self):
        actor = NumpyActor(ROOT/'models/meta_ams_s0_leader')
        for q in (
            0.0, math.pi/2.0, self.guide_angle,
            self.guide_angle+0.5, self.guide_angle+2.5,
            self.outer_start+0.5, self.outer_end,
        ):
            state = self.state(q)
            state.update(vx_body=0.2, vy_body=0.01, yaw_rate=0.1)
            ref = path_reference(
                state, self.config, self.profile, q_hint=q
            )
            observation = leader_observation(
                state, self.profile, self.config, path_ref=ref
            )
            raw = actor(observation)
            physical, semantic, correction = leader_action(
                raw, state, self.profile, self.config
            )
            self.assertEqual(observation.shape, (11,))
            self.assertEqual(raw.shape, (2,))
            self.assertTrue(np.isfinite(raw).all())
            self.assertLessEqual(abs(physical[0]), 0.48+1e-7)
            self.assertLessEqual(abs(physical[1]), 0.128+1e-7)
            self.assertEqual(correction, 0.0)

    def test_guard_preserves_actor_residual_and_stops_at_outer_end(self):
        guard = self.ready_guard()
        outer_sample = self.outer_start+0.3
        steps = int(math.ceil(outer_sample/0.1))
        for index in range(1, steps+1):
            q = min(outer_sample, index*0.1)
            result = self.feed(
                guard, 100.02+index*0.02, q,
                v=.24, delta=.05,
            )
        self.assertEqual(result['reason'], 'running')
        self.assertAlmostEqual(result['delta_actor'], 0.05, places=9)
        self.assertAlmostEqual(result['v_actor_x'], 0.24, places=9)
        self.assertAlmostEqual(
            result['delta_total'],
            result['delta_ff']+result['delta_actor'], places=9
        )
        self.assertAlmostEqual(
            result['v_total'],
            result['v_actor_x']*result['speed_factor']*1.0416667,
            places=9,
        )

        self.assertFalse(guard.completed)
        stamp = 100.02+(steps+1)*0.02
        result = self.feed(
            guard, stamp, self.outer_end, v=.24, delta=.05
        )
        self.assertEqual(result['mode'], 'FINISH_CAPTURE')
        self.assertEqual(result['reason'], 'endpoint_capture_hold')
        self.assertEqual(result['speed'], 0.0)
        self.assertFalse(result['completed'])
        for index in range(1, 40):
            result = self.feed(
                guard, stamp+index*0.02, self.outer_end,
                v=.24, delta=.05
            )
            if result['completed']:
                break
        self.assertTrue(result['completed'])
        self.assertEqual(result['mode'], 'STOPPED')
        self.assertEqual(result['reason'], 'single_vehicle_complete')
        self.assertEqual(result['speed'], 0.0)
        self.assertEqual(result['steering'], 0.0)
        next_stamp = stamp+0.82
        guard.update_pose(self.state(0.0, stamp=next_stamp))
        self.assertTrue(guard.arm(next_stamp, next_stamp)[0])

    def test_endpoint_capture_allows_only_capture_tolerance(self):
        guard = self.ready_guard()
        guard.path_angle = self.outer_end
        stamp = 100.02
        result = self.feed(
            guard, stamp, self.outer_end, normal_offset=0.13
        )
        self.assertEqual(result['mode'], 'FINISH_CAPTURE')
        self.assertFalse(result['completed'])
        for index in range(1, 40):
            result = self.feed(
                guard, stamp+index*0.02, self.outer_end,
                normal_offset=0.13
            )
            if result['completed']:
                break
        self.assertTrue(result['completed'])
        self.assertEqual(result['reason'], 'single_vehicle_endpoint_capture')
        self.assertEqual(result['mode'], 'STOPPED')

    def test_endpoint_capture_fails_if_outside_capture_zone(self):
        guard = self.ready_guard()
        guard.path_angle = self.outer_end
        stamp = 100.02
        result = self.feed(
            guard, stamp, self.outer_end, normal_offset=0.20
        )
        self.assertEqual(result['mode'], 'FINISH_CAPTURE')
        for index in range(1, 40):
            result = self.feed(
                guard, stamp+index*0.02, self.outer_end,
                normal_offset=0.20
            )
            if result['mode'] == 'STOPPED':
                break
        self.assertEqual(result['mode'], 'STOPPED')
        self.assertEqual(result['reason'], 'endpoint_capture_failed')
        self.assertFalse(result['completed'])

    def test_circle_geofence_checks_vehicle_corners(self):
        guard = self.ready_guard()
        corner_outside = self.state(0.0, stamp=100.02)
        corner_outside.update(x=2.85, y=0.0, yaw=0.0)
        guard.update_pose(corner_outside)
        self.assertEqual(
            guard.pose_problem(), 'vehicle_footprint_outside_geofence'
        )
        outer = self.state(self.outer_start+0.5, stamp=100.02)
        guard.path_angle = self.outer_start+0.5
        guard.update_pose(outer)
        self.assertIsNone(guard.pose_problem())

    def test_policy_hint_resets_only_when_stationary_at_start(self):
        self.assertEqual(
            circle_policy_hint(self.state(0.0), self.config, 5.0), 0.0
        )
        moving = self.state(0.0)
        moving['vx_body'] = 0.2
        self.assertEqual(
            circle_policy_hint(moving, self.config, 5.0), 5.0
        )
        away = self.state(math.pi/2.0)
        self.assertEqual(
            circle_policy_hint(away, self.config, 5.0), 5.0
        )

    def test_actor_weights_are_untouched(self):
        weights = ROOT/'models/meta_ams_s0_leader/actor.npz'
        digest = hashlib.sha256(weights.read_bytes()).hexdigest()
        self.assertEqual(
            digest,
            'd91a533d3294a834954d54062bbd4eb91bbcbb61d1bc8b11b72468bc8a24747e',
        )


if __name__ == '__main__':
    unittest.main(verbosity=2)
