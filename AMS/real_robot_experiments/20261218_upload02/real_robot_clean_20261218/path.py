"""Path references shared by the actor-facing policy and independent guard.

All coordinates are in the calibrated model frame. Circle paths are parameterized
by CCW polar advance from the start point, with radius 1 -> 2 over the quintic
transition. The returned cross-track error is positive on the left of the path.
"""
import math


def clip(value, low, high):
    return max(low, min(high, float(value)))


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def _quintic(u):
    s = 10.0*u**3 - 15.0*u**4 + 6.0*u**5
    ds = 30.0*u**2 - 60.0*u**3 + 30.0*u**4
    dds = 60.0*u - 180.0*u**2 + 120.0*u**3
    return s, ds, dds


def straight_reference(state, profile):
    """Legacy straight lane-change reference, preserved for fallback mode."""
    p = profile['path']
    x = state['x']
    u = clip((x-p['start_x'])/p['length_m'], 0.0, 1.0)
    dy = p['end_y']-p['start_y']
    smooth = 10.0*u**3 - 15.0*u**4 + 6.0*u**5
    first = dy*(30.0*u**2 - 60.0*u**3 + 30.0*u**4)/p['length_m']
    second = dy*(60.0*u - 180.0*u**2 + 120.0*u**3)/(p['length_m']**2)
    y_ref = p['start_y']+dy*smooth
    heading_ref = math.atan(first)
    curvature_ref = second/(1.0+first**2)**1.5
    return {
        'path_type': 'straight',
        'progress': u,
        'path_angle': u,
        'segment': 'straight',
        'x_ref': x,
        'y_ref': y_ref,
        'polar_angle_ref': 0.0,
        'radius_ref': 0.0,
        'signed_cross_track_error': state['y']-y_ref,
        'heading_ref': heading_ref,
        'heading_error': wrap(state['yaw']-heading_ref),
        'curvature_ref': curvature_ref,
        'speed_factor': 1.0,
    }


def _circle_geometry(config, profile):
    p = config.get('path', {})
    if p.get('type') != 'circle':
        raise ValueError('Circle geometry requested for a non-circle path')
    center = p.get('center_model_xy', [0.0, 0.0])
    start_angle = float(p.get('start_polar_angle_rad', -math.pi/2.0))
    r1 = float(p['inner_radius_m'])
    r2 = float(p['outer_radius_m'])
    guide_angle = float(p['guide_arc_m'])/r1
    transition_angle = float(p['transition_angle_rad'])
    outer_angle = float(p['outer_arc_angle_rad'])
    outer_start = guide_angle+transition_angle
    return {
        'center_x': float(center[0]),
        'center_y': float(center[1]),
        'start_angle': start_angle,
        'inner_radius': r1,
        'outer_radius': r2,
        'guide_angle': guide_angle,
        'transition_angle': transition_angle,
        'outer_start_angle': outer_start,
        'outer_end_angle': outer_start+outer_angle,
        'speed_reference_radius': float(p['speed_reference_radius_m']),
        'wheelbase': float(config['hardware']['wheelbase_m']),
    }


def _circle_point(q, g):
    """Position, tangent heading, curvature, progress and radius at advance q."""
    q = max(0.0, min(float(q), g['outer_end_angle']))
    if q <= g['guide_angle']:
        radius = g['inner_radius']
        dr = 0.0
        ddr = 0.0
        progress = 0.0
        segment = 'guide'
    elif q < g['outer_start_angle']:
        u = (q-g['guide_angle'])/g['transition_angle']
        smooth, ds, dds = _quintic(u)
        delta_r = g['outer_radius']-g['inner_radius']
        radius = g['inner_radius']+delta_r*smooth
        dr = delta_r*ds/g['transition_angle']
        ddr = delta_r*dds/(g['transition_angle']**2)
        progress = u
        segment = 'transition'
    elif q < g['outer_end_angle']:
        radius = g['outer_radius']
        dr = 0.0
        ddr = 0.0
        progress = 1.0+(
            (q-g['outer_start_angle']) /
            (g['outer_end_angle']-g['outer_start_angle'])
        )
        segment = 'outer'
    else:
        radius = g['outer_radius']
        dr = 0.0
        ddr = 0.0
        progress = 2.0
        segment = 'outer'
    phi = g['start_angle']+q
    x = g['center_x']+radius*math.cos(phi)
    y = g['center_y']+radius*math.sin(phi)
    tangent_denominator = radius*radius+dr*dr
    heading = wrap(phi+math.atan2(radius, dr))
    curvature = (
        (radius*radius+2.0*dr*dr-radius*ddr) /
        (tangent_denominator**1.5)
    )
    speed_factor = (
        math.sqrt(tangent_denominator)/g['speed_reference_radius']
    )
    return {
        'q': q,
        'segment': segment,
        'progress': progress,
        'x': x,
        'y': y,
        'phi': phi,
        'radius': radius,
        'dr': dr,
        'heading': heading,
        'curvature': curvature,
        'speed_factor': speed_factor,
    }


def _distance_sq(x, y, point):
    return (x-point['x'])**2 + (y-point['y'])**2


def _transition_projection(x, y, g):
    """Nearest transition point by coarse bracket plus golden-section refinement."""
    lo, hi = g['guide_angle'], g['outer_start_angle']
    steps = 16
    best_index = 0
    best_point = None
    best_distance = None
    for index in range(steps+1):
        q = lo+(hi-lo)*index/steps
        point = _circle_point(q, g)
        distance = _distance_sq(x, y, point)
        if best_distance is None or distance < best_distance:
            best_index, best_point, best_distance = index, point, distance
    left = lo+(hi-lo)*max(0, best_index-1)/steps
    right = lo+(hi-lo)*min(steps, best_index+1)/steps
    ratio = (math.sqrt(5.0)-1.0)/2.0
    c = right-ratio*(right-left)
    d = left+ratio*(right-left)
    fc = _distance_sq(x, y, _circle_point(c, g))
    fd = _distance_sq(x, y, _circle_point(d, g))
    for _ in range(28):
        if fc <= fd:
            right, d, fd = d, c, fc
            c = right-ratio*(right-left)
            fc = _distance_sq(x, y, _circle_point(c, g))
        else:
            left, c, fc = c, d, fd
            d = left+ratio*(right-left)
            fd = _distance_sq(x, y, _circle_point(d, g))
    point = _circle_point(0.5*(left+right), g)
    return point if _distance_sq(x, y, point) <= best_distance else best_point


def _nearest_path_point(x, y, delta, g):
    """Closest candidate when no previous path angle is available."""
    guide_q = clip(delta, 0.0, g['guide_angle'])
    candidates = [
        _circle_point(guide_q, g),
        _transition_projection(x, y, g),
    ]
    outer_start_delta = g['outer_start_angle'] % (2.0*math.pi)
    relative = (delta-outer_start_delta) % (2.0*math.pi)
    if relative <= g['outer_end_angle']-g['outer_start_angle']:
        candidates.append(_circle_point(g['outer_start_angle']+relative, g))
    else:
        candidates.append(_circle_point(g['outer_start_angle'], g))
        candidates.append(_circle_point(g['outer_end_angle'], g))
    return min(candidates, key=lambda point: _distance_sq(x, y, point))


def circle_reference(state, config, profile=None, q_hint=None):
    """Closest-point reference on the guide/transition/outer circle path.

    A full R1 guide lap returns to the start point, so the polar angle alone
    cannot distinguish lap start from lap end. Passing the previous unwrapped
    path angle resolves that ambiguity while keeping the function stateless.
    """
    g = _circle_geometry(config, profile)
    x, y, yaw = float(state['x']), float(state['y']), float(state['yaw'])
    dx, dy = x-g['center_x'], y-g['center_y']
    phi = math.atan2(dy, dx)
    vehicle_radius = math.hypot(dx, dy)
    if vehicle_radius < 1e-12:
        phi = g['start_angle']
    delta = (phi-g['start_angle']) % (2.0*math.pi)
    if q_hint is None:
        point = _nearest_path_point(x, y, delta, g)
    else:
        cycles = round((float(q_hint)-delta)/(2.0*math.pi))
        q = delta+cycles*2.0*math.pi
        q = clip(q, 0.0, g['outer_end_angle'])
        if q <= g['guide_angle']:
            point = _circle_point(q, g)
        elif q < g['outer_start_angle']:
            point = _transition_projection(x, y, g)
        else:
            point = _circle_point(q, g)
    normal_x = -math.sin(point['heading'])
    normal_y = math.cos(point['heading'])
    signed_error = (
        (x-point['x'])*normal_x+(y-point['y'])*normal_y
    )
    delta_ff = math.atan(g['wheelbase']*point['curvature'])
    return {
        'path_type': 'circle',
        'progress': point['progress'],
        'segment': point['segment'],
        'x_ref': point['x'],
        'y_ref': point['y'],
        'polar_angle_ref': point['phi'],
        'radius_ref': point['radius'],
        'signed_cross_track_error': signed_error,
        'heading_ref': point['heading'],
        'heading_error': wrap(yaw-point['heading']),
        'curvature_ref': point['curvature'],
        'delta_ff': delta_ff,
        'speed_factor': point['speed_factor'],
        'path_angle': point['q'],
        'outer_complete': point['progress'] >= 2.0-1e-9,
    }


def path_reference(state, config, profile=None, q_hint=None):
    """Unified path reference interface used by policy observations and guard."""
    p = config.get('path', {})
    path_type = p.get('type', 'straight')
    if path_type == 'circle':
        return circle_reference(state, config, profile, q_hint=q_hint)
    if profile is None:
        raise ValueError('Straight path mode requires the actor profile')
    return straight_reference(state, profile)


def circle_policy_hint(state, config, previous_hint):
    """Reset to the first guide point only while stationary at the start."""
    if config.get('path', {}).get('type') != 'circle' or state is None:
        return previous_hint
    start = config['mocap']['origin_model_xy']
    safety = config['safety']
    near_start = (
        math.hypot(state['x']-start[0], state['y']-start[1]) <=
        safety['arm_position_tolerance_m']
    )
    stationary = (
        math.hypot(state.get('vx_body', 0.0), state.get('vy_body', 0.0)) <=
        safety['arm_speed_tolerance_mps']
    )
    if near_start and stationary:
        return 0.0
    return previous_hint
