#!/usr/bin/env python3
"""Offline planning and stored replay for SURENA V (Gazebo only).
Existing motion solvers stay unchanged. No direct joint publication.
"""
import argparse
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

GAIT = Path(__file__).resolve().parents[1]
REPO = GAIT.parent
SOLVERS = GAIT / "scripts" / "acrobatic"
sys.path.insert(0, str(SOLVERS))
URDF = REPO / 'simulation/surenaV_description/urdf/surenaV.urdf'
SOLE = GAIT / 'config/surenav_config.json'
OUTPUT = GAIT / 'acrobatic_output'
MOTIONS = {
    'lateral_leg_raise': ('lateral_leg_raise.py', {'height', 'lateral', 'arm', 'torso_roll', 'opposite_arm', 'swing_roll_relax'}),
    'forward_knee_raise': ('forward_knee_raise.py', {'forward', 'height', 'torso_pitch', 'arm_back'}),
    'backward_leg_curl': ('backward_leg_curl.py', {'backward', 'height', 'torso_pitch', 'arm_forward', 'arm_lateral', 'head_pitch', 'arm_asymmetry', 'toe_down', 'head_relative'}),
}
TIMING = {'prepare', 'shift', 'settle', 'lift', 'pose', 'hold'}
BALANCE = {'drop', 'initial_lift', 'ankle_height', 'margin', 'com_offset'}
SIDES = ('right', 'left')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def model_id():
    return {'urdf_sha256': digest(URDF), 'sole_config_sha256': digest(SOLE)}


def destination(motion, support):
    if motion not in (*MOTIONS, 'continuous_sequence') or support not in SIDES:
        raise ValueError('Unknown motion or support leg')
    return OUTPUT / motion / support


@contextmanager
def busy_lock():
    # One lock shared by planner, adopt and replay, even across processes.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / '.operation.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Acrobatic planner/replay is busy')
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def load_config(path):
    import yaml
    with Path(path).open() as f:
        c = yaml.safe_load(f)
    if not isinstance(c, dict) or set(c) != {'motion','support','pose','timing','balance','sampling'}:
        raise ValueError('Expected motion, support, pose, timing, balance, sampling sections')
    destination(c['motion'], c['support'])
    # Older lateral YAML files retain their original behavior.
    if c['motion'] == 'lateral_leg_raise' and isinstance(c['pose'], dict):
        c['pose'].setdefault('opposite_arm', 0.0)
        c['pose'].setdefault('swing_roll_relax', 0.0)
    if isinstance(c['balance'], dict):
        c['balance'].setdefault('com_offset', 0.0)
    if c['motion'] not in MOTIONS: raise ValueError('Use the sequence command for continuous_sequence')
    pose_keys = MOTIONS[c['motion']][1]
    for group, keys in [('pose',pose_keys),('timing',TIMING),('balance',BALANCE),('sampling',{'hz'})]:
        if not isinstance(c[group], dict) or set(c[group]) != keys:
            raise ValueError('Incorrect %s keys; expected %s' % (group, sorted(keys)))
        for key, val in c[group].items():
            if key == 'head_relative':
                if type(val) is not bool: raise ValueError('head_relative must be boolean')
            elif type(val) not in (int,float) or not math.isfinite(val):
                raise ValueError('Invalid numeric parameter: '+key)
    hz = c['sampling']['hz']
    if type(hz) is not int or not 10 <= hz <= 200:
        raise ValueError('hz must be integer 10..200 (RobotManager replay constraint)')
    if any(v <= 0 for v in c['timing'].values()): raise ValueError('Timing must be positive')
    if sum(max(2,round(v*hz))*(1 if k=='hold' else 2) for k,v in c['timing'].items())/hz > 600:
        raise ValueError('Trajectory exceeds replay duration limit')
    if c['balance']['margin'] < .015:
        raise ValueError('Keep at least the original nominal 15 mm ZMP margin')
    return c


def planner_args(c, out):
    solver = SOLVERS / MOTIONS[c['motion']][0]
    if not solver.is_file():
        raise FileNotFoundError('Organized motion solver missing: ' + str(solver))
    cmd = [sys.executable, str(solver), '--support', c['support'], '--urdf', str(URDF), '--config', str(SOLE), '--out', str(out)]
    for group in ('pose','timing','balance','sampling'):
        for key, value in c[group].items():
            option = '--'+key.replace('_','-')
            if isinstance(value,bool):
                if value: cmd.append(option)
            else: cmd.extend([option,str(value)])
    return cmd


def validate(folder, min_margin=.015):
    # Independent command-format checks; no dynamics, contact or collision proof.
    from whole_body_model import BRIDGE_ORDER
    limits = {}
    for j in ET.parse(str(URDF)).getroot().findall('joint'):
        if j.get('name') in BRIDGE_ORDER:
            lim=j.find('limit')
            limits[j.get('name')]=tuple(float(lim.get(k)) for k in ('lower','upper','velocity'))
    bounds = [limits[n] for n in BRIDGE_ORDER]
    count=0; last_t=None; first_q=None; last_q=None; min_active=math.inf; max_ratio=0.
    with (folder/'joint_trajectory.csv').open(newline='') as f, (folder/'balance_diagnostics.csv').open(newline='') as g:
        reader=csv.reader(f); diag=csv.DictReader(g)
        if next(reader,None)!=['time']+list(BRIDGE_ORDER): raise ValueError('Wrong joint CSV header')
        if not {'time','active_margin','phase','nominal_contact'}.issubset(diag.fieldnames or []): raise ValueError('Missing diagnostics columns')
        for row in reader:
            count+=1
            if count>120001 or len(row)!=30: raise ValueError('Invalid trajectory size or row')
            vals=list(map(float,row)); t=vals[0]; q=vals[1:]
            if not all(map(math.isfinite,vals)) or t>600: raise ValueError('Nonfinite or excessive time')
            d=next(diag,None)
            if d is None or not math.isfinite(float(d['time'])) or abs(float(d['time'])-t)>1e-8: raise ValueError('Diagnostics do not match trajectory time')
            margin=float(d['active_margin'])
            if not math.isfinite(margin) or margin<min_margin-1e-9: raise ValueError('Insufficient nominal ZMP margin')
            min_active=min(min_active,margin)
            for x,(lo,hi,vmax) in zip(q,bounds):
                if not lo-1e-9<=x<=hi+1e-9 or vmax<=0: raise ValueError('Joint limit violation')
            if last_t is None:
                if abs(t)>1e-9: raise ValueError('Expected t=0')
                first_q=q
            else:
                dt=t-last_t
                if not .004999<=dt<=.100001: raise ValueError('Invalid time interval')
                ratio=max(abs(x-y)/dt/b[2] for x,y,b in zip(q,last_q,bounds))
                max_ratio=max(max_ratio,ratio)
                if ratio>1+1e-8: raise ValueError('Joint velocity limit exceeded')
            last_t,last_q=t,q
        if count<2 or next(diag,None) is not None: raise ValueError('Missing samples or mismatched diagnostics')
    if max(abs(a-b) for a,b in zip(first_q,last_q))>1e-9: raise ValueError('Trajectory does not return to initial joints')
    return {'samples':count,'duration_s':last_t,'max_velocity_ratio':max_ratio,'min_nominal_margin_m':min_active}


def store(stage, dst, replace, motion, support, source, parameters, min_margin):
    checks=validate(stage,min_margin)
    meta={'motion':motion,'support':support,'source':source,'parameters':parameters,'checks':checks,
          'model_at_save':model_id(),'trajectory_sha256':digest(stage/'joint_trajectory.csv'),
          'note':'Offline checks only. Simulation use; not certified dynamically. Adopted inputs are operator-labelled.'}
    (stage/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists() and not replace: raise FileExistsError('Saved motion already exists; use --replace explicitly')
    # Staging directory is on same filesystem. Previous saved output survives failed planning.
    with tempfile.TemporaryDirectory(dir=str(OUTPUT),prefix='.backup-') as tmp:
        backup=Path(tmp)/'previous'
        if dst.exists(): dst.rename(backup)
        try: stage.rename(dst)
        except BaseException:
            if backup.exists(): backup.rename(dst)
            raise
    print('Saved:',dst,flush=True); print(json.dumps(checks,indent=2),flush=True)
    return dst


def plan(c, replace=False):
    dst=destination(c['motion'],c['support'])
    if dst.exists() and not replace: raise FileExistsError('Saved motion exists; use --replace explicitly')
    with tempfile.TemporaryDirectory(dir=str(OUTPUT),prefix='.plan-') as tmp:
        stage=Path(tmp)/'result'
        subprocess.run(planner_args(c,stage),check=True,cwd=str(GAIT))
        return store(stage,dst,replace,c['motion'],c['support'],'generated',c,c['balance']['margin'])


def sequence(support, order, transition, clearance, replace=False):
    from continuous_sequence import generate
    if len(order)!=3 or set(order)!=set(MOTIONS): raise ValueError('Specify all three different motions')
    dst=destination('continuous_sequence',support)
    if dst.exists() and not replace: raise FileExistsError('Saved sequence exists; use --replace explicitly')
    paths=[saved_path(m,support) for m in order]
    for path in paths: validate(path.parent)
    with tempfile.TemporaryDirectory(dir=str(OUTPUT),prefix='.sequence-') as tmp:
        stage=Path(tmp)/'result'
        margin=generate(stage,paths,URDF,SOLE,support,transition,clearance)
        return store(stage,dst,replace,'continuous_sequence',support,'sequence',
                     {'order':order,'transition_s':transition,'clearance_m':clearance,'source_hashes':{m:digest(p) for m,p in zip(order,paths)}},margin)


def adopt(motion,support,source,replace=False):
    dst=destination(motion,support); source=Path(source).resolve()
    if source==dst.resolve(): raise ValueError('Source and destination must differ')
    if dst.exists() and not replace: raise FileExistsError('Saved motion exists; use --replace explicitly')
    with tempfile.TemporaryDirectory(dir=str(OUTPUT),prefix='.adopt-') as tmp:
        stage=Path(tmp)/'result'; stage.mkdir()
        for name in ('joint_trajectory.csv','balance_diagnostics.csv'):
            shutil.copy2(source/name,stage/name)
        for picture in source.glob('*.png'): shutil.copy2(picture,stage/picture.name)
        return store(stage,dst,replace,motion,support,'adopted from '+str(source),None,.015)


def saved_path(motion,support):
    dst=destination(motion,support)
    meta=json.loads((dst/'metadata.json').read_text())
    path=dst/'joint_trajectory.csv'
    if (meta['motion'],meta['support'])!=(motion,support): raise ValueError('Saved motion label mismatch')
    if meta['model_at_save']!=model_id(): raise ValueError('URDF or sole configuration changed; regenerate/revalidate the trajectory')
    if digest(path)!=meta['trajectory_sha256']: raise ValueError('Stored trajectory changed; regenerate or adopt again')
    return path


def replay(motion,support):
    # Caller holds busy_lock. No solver or trajectory generator runs here.
    import rospy
    from robot_manager.srv import PlayJointTrajectory
    path=saved_path(motion,support)
    rospy.wait_for_service('/play_joint_trajectory',timeout=5.)
    return rospy.ServiceProxy('/play_joint_trajectory',PlayJointTrajectory)(str(path))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    for command in ('plan','plan-and-execute'):
        x=sub.add_parser(command); x.add_argument('--config',type=Path,required=True); x.add_argument('--replace',action='store_true')
    for command in ('adopt','execute'):
        x=sub.add_parser(command); x.add_argument('--motion',choices=sorted(MOTIONS) if command=='adopt' else sorted([*MOTIONS,'continuous_sequence']),required=True); x.add_argument('--support',choices=SIDES,default='right')
        if command=='adopt': x.add_argument('--source',type=Path,required=True); x.add_argument('--replace',action='store_true')
    x=sub.add_parser('sequence'); x.add_argument('--support',choices=SIDES,default='right'); x.add_argument('--order',nargs=3,choices=sorted(MOTIONS),default=list(MOTIONS)); x.add_argument('--transition',type=float,default=5.); x.add_argument('--clearance',type=float,default=.07); x.add_argument('--replace',action='store_true')
    a=p.parse_args()
    try:
        with busy_lock():
            if a.command in ('plan','plan-and-execute'):
                c=load_config(a.config); plan(c,a.replace)
                if a.command=='plan': return 0
                motion,support=c['motion'],c['support']
            elif a.command=='sequence': sequence(a.support,a.order,a.transition,a.clearance,a.replace); return 0
            elif a.command=='adopt': adopt(a.motion,a.support,a.source,a.replace); return 0
            else: motion,support=a.motion,a.support
            import rospy
            rospy.init_node('acrobatic_cli',anonymous=True)
            r=replay(motion,support); print(r)
            return 0 if r.success else 1
    except Exception as exc:
        print('Acrobatic operation failed: '+str(exc),file=sys.stderr); return 1


if __name__=='__main__': sys.exit(main())
