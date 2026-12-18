#!/usr/bin/env python3
"""Isolated localhost ROS1 integration test. Synthetic poses; NO chassis connected.

Creates its own temporary master port, private topics, and test-only confirmed
geometry. These simulated configuration confirmations are not hardware evidence.
"""
import argparse
import csv
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import xmlrpc.client
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def find_roscore():
    executable=shutil.which('roscore')
    if executable:
        return executable
    candidates=[]
    distro=os.environ.get('ROS_DISTRO')
    if distro:
        candidates.append('/opt/ros/%s/bin/roscore' % distro)
    candidates.extend(['/opt/ros/melodic/bin/roscore','/opt/ros/noetic/bin/roscore'])
    for candidate in candidates:
        if os.path.isfile(candidate) and os.access(candidate,os.X_OK):
            return candidate
    raise RuntimeError(
        'roscore not found; source /opt/ros/<distro>/setup.bash before running'
    )


def wait_for(fn,timeout=8):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        value=fn()
        if value: return value
        time.sleep(.02)
    raise TimeoutError('Loopback assertion timed out')


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'config/single_car_clean.json')
    args=p.parse_args(); args.output=args.output.resolve(); args.output.mkdir(parents=True,exist_ok=False)
    with socket.socket() as s:
        s.bind(('127.0.0.1',0)); port=s.getsockname()[1]
    os.environ.update(ROS_MASTER_URI='http://127.0.0.1:%d'%port,ROS_HOSTNAME='127.0.0.1',
                      ROS_HOME=str(args.output/'ros_home'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    os.environ.pop('ROS_IP',None)
    processes=[]; handles=[]; shutdown=threading.Event(); pose_enabled=threading.Event()
    inject_jump=threading.Event()
    report=dict(passed=False,isolated_master=os.environ['ROS_MASTER_URI'],physical_hardware_connected=False)
    def launch(name,command):
        log=(args.output/(name+'.log')).open('x'); handles.append(log)
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy(),start_new_session=True)
        processes.append(child); return child
    ros=None
    try:
        master=launch('master',[find_roscore(),'-p',str(port)])
        def master_ready():
            if master.poll() is not None: raise RuntimeError('Test master failed; see master.log')
            try: return xmlrpc.client.ServerProxy(os.environ['ROS_MASTER_URI']).getUri('/ams_loopback')[0]==1
            except OSError: return False
        wait_for(master_ready)
        import rospy as ros
        from geometry_msgs.msg import PoseStamped,Twist
        from std_srvs.srv import Trigger
        ros.init_node('ams_loopback_harness',anonymous=True,disable_signals=True)
        config_path=args.config if args.config.is_absolute() else Path.cwd()/args.config
        config=json.loads(config_path.read_text())
        for key in config['topics']: config['topics'][key]='/ams_loopback_test/'+key
        if config['hardware']['command_mode'] == 'unconfirmed' or config['hardware']['wheelbase_m'] is None:
            raise ValueError('Select a command mode and test wheelbase in config before this test')
        config['hardware'].update(protocol_confirmed=True,geometry_confirmed=True,base_command_timeout_verified=True)
        # Mock geometry only; the real configuration remains unconfirmed.
        config['safety']['vehicle_length_m']=max(.40,config['hardware']['wheelbase_m']+.10)
        config['mocap']['transform_confirmed']=True; config['safety']['geofence_confirmed']=True
        config['control']['max_run_s']=30.
        report.update(ros_version=1,command_mode=config['hardware']['command_mode'],
                      wheelbase_m=config['hardware']['wheelbase_m'],
                      path_type=config.get('path',{}).get('type','straight'))
        cfg=args.output/'SYNTHETIC_TEST_ONLY.json'; cfg.write_text(json.dumps(config,indent=2)+'\n')
        commands=[]; mutex=threading.Lock()
        def on_command(msg):
            with mutex: commands.append((time.monotonic(),msg.linear.x,msg.angular.z))
        sub=ros.Subscriber(config['topics']['chassis'],Twist,on_command,queue_size=100)
        pub=ros.Publisher(config['topics']['mocap'],PoseStamped,queue_size=1)
        mocap=config['mocap']
        body_yaw=mocap['path_heading_world_rad']
        bx,by=mocap['body_to_marker_xy_m']
        marker_x=mocap['origin_world_xy'][0]+math.cos(body_yaw)*bx-math.sin(body_yaw)*by
        marker_y=mocap['origin_world_xy'][1]+math.sin(body_yaw)*bx+math.cos(body_yaw)*by
        marker_yaw=math.atan2(math.sin(body_yaw-mocap['marker_to_body_yaw_rad']),
                              math.cos(body_yaw-mocap['marker_to_body_yaw_rad']))
        def poses():
            while not shutdown.is_set():
                if pose_enabled.is_set():
                    msg=PoseStamped(); msg.header.stamp=ros.Time.now()
                    msg.header.frame_id=mocap.get('expected_frame_id','')
                    if inject_jump.is_set():
                        msg.pose.position.x=marker_x+.5; inject_jump.clear()
                    else:
                        msg.pose.position.x=marker_x
                    msg.pose.position.y=marker_y
                    if mocap['encoding']=='xy_yaw_position_z':
                        msg.pose.position.z=marker_yaw
                        msg.pose.orientation.w=1.
                    else:
                        msg.pose.orientation.z=math.sin(marker_yaw/2.0)
                        msg.pose.orientation.w=math.cos(marker_yaw/2.0)
                    pub.publish(msg)
                shutdown.wait(.02)
        thread=threading.Thread(target=poses,daemon=True); thread.start(); pose_enabled.set()
        def node(role,execute=False):
            cmd=[sys.executable,str(ROOT/'run_node.py'),role,'--ros','1','--config',str(cfg),
                 '--model',str(ROOT/'models/meta_ams_s0_leader'),'--log-dir',str(args.output/role)]
            if execute: cmd.append('--execute')
            return launch(role,cmd)
        guard=node('guard',True); policy=node('policy')
        ros.wait_for_service('/ams/car05/arm',timeout=10)
        arm=ros.ServiceProxy('/ams/car05/arm',Trigger); stop=ros.ServiceProxy('/ams/car05/stop',Trigger)
        def nonzero_since(t):
            with mutex: return any(stamp>t and speed>0 for stamp,speed,_ in commands)
        def zero_since(t):
            with mutex:
                recent=[(speed,w) for stamp,speed,w in commands if stamp>t]
            return len(recent)>=3 and all(speed==0 and w==0 for speed,w in recent)
        def last_three_zero():
            with mutex:
                recent=[(speed,w) for _,speed,w in commands[-3:]]
            return len(recent)==3 and all(speed==0 and w==0 for speed,w in recent)
        time.sleep(.8)
        with mutex: assert commands and all(v==0 and w==0 for _,v,w in commands), 'Moved before arm'
        assert arm().success
        started=time.monotonic(); wait_for(lambda: nonzero_since(started))
        report['explicit_arming']=True
        jump_started=time.monotonic(); inject_jump.set()
        time.sleep(.25)
        with mutex:
            tail=[(speed,w) for stamp,speed,w in commands if stamp>jump_started]
        assert len(tail)>=3 and all(speed>0 for speed,w in tail), \
            'Guard stopped on a single-frame mocap jump'
        report['single_frame_mocap_jump_dropped']=True
        os.kill(policy.pid,signal.SIGSTOP)
        wait_for(last_three_zero)
        zero_check_time=time.monotonic()
        os.kill(policy.pid,signal.SIGCONT)
        time.sleep(.2); assert zero_since(zero_check_time), 'Unexpected auto restart'
        report['hung_policy_stops_and_latches']=True
        assert arm().success
        resumed=time.monotonic(); wait_for(lambda: nonzero_since(resumed))
        pose_enabled.clear()
        wait_for(last_three_zero)
        zero_check_time=time.monotonic()
        report['lost_mocap_stops']=True
        pose_enabled.set(); time.sleep(.2)
        assert zero_since(zero_check_time), 'Unexpected auto restart after mocap recovery'
        # After a missing-frame fault, two valid samples rebuild velocity.
        assert arm().success
        resumed=time.monotonic(); wait_for(lambda: nonzero_since(resumed))
        assert stop().success; stopped=time.monotonic()
        wait_for(last_three_zero)
        report['explicit_stop_stops_and_latches']=True
        # samples.csv is flushed every 0.5 s in run_node; let the final
        # pre-stop command reach disk before comparing wire output to logs.
        time.sleep(.6)
        with mutex:
            report['output_samples']=len(commands)
            report['max_mock_speed_mps']=max(abs(v) for _,v,_ in commands)
        with (args.output/'guard/samples.csv').open() as f:
            rows=list(csv.DictReader(f))
        assert any(row.get('mode')=='STOPPED' and
                   row.get('reason')=='operator_estop' and
                   row.get('path_progress') for row in rows), \
            'STOPPED guard status was not persisted to the original CSV format'
        report['stopped_status_persisted']=True
        with (args.output/'policy/samples.csv').open() as f:
            policy_rows=list(csv.DictReader(f))
        assert any(row.get('mode')=='CANDIDATE_ONLY' for row in policy_rows), \
            'Policy candidate rows were not persisted to CSV'
        report['policy_candidates_persisted']=True
        if report['path_type']=='circle':
            running=[row for row in rows if row.get('reason')=='running']
            assert running, 'No running guard samples for circle path'
            expected_ff=math.atan(config['hardware']['wheelbase_m']/
                                  config['path']['inner_radius_m'])
            assert all(row['path_type']=='circle' for row in running)
            assert max(abs(float(row['delta_ff'])-expected_ff) for row in running)<1e-9
            assert max(abs(float(row['speed_factor'])-
                           config['path']['inner_radius_m']/
                           config['path']['outer_radius_m']) for row in running)<1e-9
            report['r1_feedforward_rad']=expected_ff
            report['circle_guard_fields_verified']=True
        expected_wire=set()
        output_errors=[]
        for row in rows:
            v,delta,second=float(row['speed']),float(row['steering']),float(row['angular_z'])
            expected=delta if config['hardware']['command_mode']=='speed_steering_angle' else v*math.tan(delta)/config['hardware']['wheelbase_m']
            expected*=config['hardware']['steering_sign']
            output_errors.append(abs(second-expected)); expected_wire.add((v,second))
        with mutex: observed=[(v,w) for _,v,w in commands if v>0 and w!=0]
        assert observed, 'No nonzero steering messages observed'
        missing=[pair for pair in observed if pair not in expected_wire]
        assert not missing, 'Wire/log command mismatch: %r' % missing[:5]
        assert max(output_errors)<1e-12, 'Angular.Z semantics do not match selected mode'
        report['angular_z_matches_selected_units']=True
        report['angular_z_max_absolute_error']=max(output_errors)
        assert policy.poll() is None and guard.poll() is None
        report['passed']=True
    finally:
        shutdown.set()
        for child in reversed(processes):
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGCONT)
                os.killpg(child.pid,signal.SIGTERM)
                try: child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL); child.wait(timeout=3)
        if ros is not None: ros.signal_shutdown('Isolated test complete')
        for f in handles:f.close()
        (args.output/'loopback_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
