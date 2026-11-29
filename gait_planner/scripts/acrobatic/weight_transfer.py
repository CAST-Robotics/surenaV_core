#!/usr/bin/env python3
"""Offline SURENA V double-support weight-transfer prototype. No ROS publication.
Requires whole_body_model.py next to this script, numpy, scipy, matplotlib (optional).
Initial configuration: all joint angles zero, upright base, both ankle frames fixed.
"""
import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import brentq
from scipy.spatial import ConvexHull
from whole_body_model import WholeBodyModel, BRIDGE_ORDER


def smooth(s):
    s = np.clip(s, 0., 1.)
    return s**3*(10+s*(-15+6*s))


class Transfer:
    def __init__(self, model):
        self.m = model
        self.q0 = model.validate_q(np.zeros(29))
        self.T0 = model.fk(self.q0)
        self.c0 = model.com(self.q0)
        self.leg = {}
        joints = {j[0]: j for j in model.joints}
        for side in ('r','l'):
            names = [side+'_'+x+'_joint' for x in ('hip_yaw','hip_roll','hip_pitch','knee','ankle_pitch','ankle_roll')]
            chain = [joints[n] for n in names]
            axes = np.array([j[5] for j in chain])
            if not np.allclose(axes, [[0,0,1],[1,0,0],[0,1,0],[0,1,0],[0,1,0],[1,0,0]]) or any(not np.allclose(j[4][:3,:3],np.eye(3)) for j in chain):
                raise ValueError('URDF leg conventions changed; analytical IK not applicable')
            if not (np.allclose(chain[2][4][:3,3],0) and np.allclose(chain[5][4][:3,3],0) and np.allclose(chain[1][4][:2,3],0) and np.allclose(chain[3][4][:2,3],0) and np.allclose(chain[4][4][:2,3],0)):
                raise ValueError('URDF leg offsets changed')
            h = self.T0[side+'_hip_pitch'][:3,3]
            f = self.T0[side+'_ankle_roll'][:3,3]
            a,b = -chain[3][4][2,3],-chain[4][4][2,3]
            if min(a,b)<=0 or not np.allclose(self.T0[side+'_ankle_roll'][:3,:3],np.eye(3)):
                raise ValueError('Unsupported geometry')
            self.leg[side] = ([model.index[n] for n in names],h,f,a,b)

    def ik(self, base_delta):
        """Upright base translated by base_delta; both world ankle poses fixed."""
        q=self.q0.copy()
        for idx,h,f,a,b in self.leg.values():
            x,y,z=f-h-base_delta
            roll=np.arctan2(y,-z)
            zp=-np.hypot(y,z)
            cosk=(x*x+zp*zp-a*a-b*b)/(2*a*b)
            if abs(cosk)>1+1e-10: raise ValueError('Unreachable leg target')
            knee=np.arccos(np.clip(cosk,-1,1))
            hip=np.arctan2(-x,-zp)-np.arctan2(b*np.sin(knee),a+b*np.cos(knee))
            q[idx]=[0,roll,hip,knee,-hip-knee,-roll]
        return self.m.validate_q(q)

    def com(self, delta):
        q=self.ik(delta)
        return self.m.com(q)+delta

    def support_com_y(self, side, com_offset=0.):
        if not np.isfinite(com_offset) or not 0 <= com_offset <= .05:
            raise ValueError("com_offset must be 0..0.05 m toward the body center")
        return self.leg[side][2][1] + (com_offset if side == "r" else -com_offset)

    def target_y(self, side, drop, com_offset=0.):
        target=self.support_com_y(side, com_offset)
        sign=np.sign(target-self.c0[1])
        # Search only a geometrically reachable interval, then solve actual CoM target.
        a=0.; fa=self.com(np.array([0,a,-drop]))[1]-target
        for b in sign*np.linspace(.001,.20,200):
            try: fb=self.com(np.array([0,b,-drop]))[1]-target
            except ValueError: break
            if fa*fb<=0:
                return brentq(lambda y:self.com(np.array([0,y,-drop]))[1]-target,min(a,b),max(a,b),xtol=1e-12)
            a,fa=b,fb
        raise ValueError('Target CoM not reachable at specified drop')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parents[2]
    p.add_argument('--urdf',type=Path,default=root/'simulation/surenaV_description/urdf/surenaV.urdf')
    p.add_argument('--config',type=Path,default=root/'gait_planner/config/surenav_config.json')
    p.add_argument('--support',choices=['right','left'],default='right')
    p.add_argument('--hz',type=int,default=200)
    p.add_argument('--drop',type=float,default=.035,help='base lowering [m], proposed not validated')
    p.add_argument('--ankle-height',type=float,default=.06,help='assumed right ankle height above ground [m]; verify mesh before physical conclusions')
    p.add_argument('--margin',type=float,default=.015,help='nominal polygon inset [m]')
    p.add_argument('--prepare',type=float,default=4.)
    p.add_argument('--shift',type=float,default=4.)
    p.add_argument('--hold',type=float,default=2.)
    p.add_argument('--out',type=Path,default=Path('weight_transfer_output'))
    a=p.parse_args()
    if a.hz<10 or a.hz>1000 or not np.isfinite([a.drop,a.ankle_height,a.margin,a.prepare,a.shift,a.hold]).all() or min(a.drop,a.ankle_height,a.prepare,a.shift,a.hold)<=0 or a.margin<0:
        p.error('invalid parameters')
    m=WholeBodyModel(a.urdf); tr=Transfer(m); cfg=json.loads(a.config.read_text())
    side=a.support[0]; ygoal=tr.target_y(side,a.drop)
    # Translate coordinates so nominal right ankle has selected ground-relative height.
    zoff=a.ankle_height-tr.leg['r'][2][2]
    # phase durations snapped to integer sample counts, with no duplicated endpoints.
    phases=[('prepare',a.prepare),('shift',a.shift),('hold',a.hold),('return',a.shift),('recover',a.prepare)]
    t=[]; q=[]; c=[]; labels=[]; errors=[]; roterrs=[]; deltas=[]
    for phase,duration in phases:
        n=max(2,round(duration*a.hz))
        for k in range(n+(phase=='recover')):
            s=smooth(k/n)
            if phase=='prepare': y,z=0.,-a.drop*s*s
            elif phase=='shift': y,z=ygoal*s,-a.drop
            elif phase=='hold': y,z=ygoal,-a.drop
            elif phase=='return': y,z=ygoal*(1-s),-a.drop
            else: y,z=0.,-a.drop*(1-s)**2
            delta=np.array([0.,y,z]); qq=tr.ik(delta)
            T=m.fk(qq); cc=sum(mass*(T[name][:3,:3]@local+T[name][:3,3]) for name,(mass,local) in m.links.items())/m.mass+delta+[0,0,zoff]
            e=max(np.linalg.norm(T[sid+'_ankle_roll'][:3,3]+delta-tr.leg[sid][2]) for sid in ('r','l'))
            er=max(np.linalg.norm(T[sid+'_ankle_roll'][:3,:3]-np.eye(3)) for sid in ('r','l'))
            t.append(len(t)/a.hz); q.append(qq); c.append(cc); labels.append(phase); errors.append(e); roterrs.append(er); deltas.append(delta)
    t,q,c,deltas=map(np.asarray,(t,q,c,deltas)); dt=1/a.hz
    cd=np.gradient(c,dt,axis=0,edge_order=2); cdd=np.gradient(cd,dt,axis=0,edge_order=2)
    # Constant-height DCM diagnostic; actual height varies, not a DCM planner.
    omega=np.sqrt(9.81/c[0,2]); xi=c[:,:2]+cd[:,:2]/omega
    # Variable-height zero-angular-momentum ZMP approximation.
    denom=9.81+cdd[:,2]
    if min(denom)<=0: raise ValueError('Nonpositive modeled normal acceleration')
    zmp=c[:,:2]-c[:,2,None]*cdd[:,:2]/denom[:,None]
    # Nominal rectangles from gait_planner/config and Collision.cpp, NOT verified mesh.
    front,back,half=[float(cfg[k]) for k in ('sole_x_front','sole_x_back','sole_y')]
    if min(front,back,half)<=0: raise ValueError('invalid nominal polygon')
    polys={sid:tr.leg[sid][2][:2]+np.array([[-back,-half],[front,-half],[front,half],[-back,half]]) for sid in ('r','l')}
    def margins(points,poly):
        eq=ConvexHull(poly).equations; return np.min(-(points@eq[:,:2].T+eq[:,2])/np.linalg.norm(eq[:,:2],axis=1),axis=1)
    dsp_margin=margins(zmp,np.concatenate(list(polys.values())))
    support_margin=margins(zmp,polys[side]); hold=np.array(labels)=='hold'
    qd=np.gradient(q,dt,axis=0,edge_order=2)
    limits={j.get('name'):float(j.find('limit').get('velocity','inf')) for j in ET.parse(a.urdf).getroot().findall('joint') if j.get('type')!='fixed'}
    ratio=np.max(np.abs(qd)/np.array([limits[n] for n in BRIDGE_ORDER]))
    checks={'fixed_feet':max(errors)<1e-7 and max(roterrs)<1e-7,'velocity_limits':bool(ratio<=1+1e-8),'nominal_dsp_zmp_margin':bool(min(dsp_margin)>=a.margin),'nominal_hold_support_zmp_margin':bool(min(support_margin[hold])>=a.margin)}
    a.out.mkdir(parents=True,exist_ok=True)
    np.savetxt(a.out/'joint_trajectory.csv',np.column_stack([t,q]),delimiter=',',header=','.join(['time']+list(BRIDGE_ORDER)),comments='')
    with (a.out/'balance_diagnostics.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['time','phase','com_x','com_y','com_z','com_vx','com_vy','com_vz','com_ax','com_ay','com_az','dcm_x_nominal','dcm_y_nominal','zmp_x_approx','zmp_y_approx','dsp_margin','support_margin','foot_position_error','foot_rotation_matrix_error','base_dx','base_dy','base_dz'])
        for k in range(len(t)): w.writerow([t[k],labels[k],*c[k],*cd[k],*cdd[k],*xi[k],*zmp[k],dsp_margin[k],support_margin[k],errors[k],roterrs[k],*deltas[k]])
    print('Support target:',a.support,'samples:',len(t),'duration [s]:',t[-1])
    print('Initial CoM [m]:',c[0]); print('Hold CoM [m]:',c[hold][0]); print('CoM lateral change [m]:',c[hold][0,1]-c[0,1]); print('Base lateral shift [m]:',ygoal)
    print('Max foot position error [m]:',max(errors),'max foot rotation matrix error:',max(roterrs))
    print('Max joint velocity [rad/s]:',np.max(np.abs(qd)),'max URDF velocity ratio:',ratio)
    print('Minimum nominal DSP ZMP margin [m]:',min(dsp_margin)); print('Minimum nominal support ZMP margin during hold [m]:',min(support_margin[hold])); print('Offline checks:',checks)
    print('Assumed ankle height [m]:',a.ankle_height,'; nominal sole polygon, angular momentum neglected. Both feet stay fixed. No contact forces verified, no motion published.')
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig,ax=plt.subplots(3,1,figsize=(9,8),sharex=True)
        ax[0].plot(t,c[:,1],label='CoM y'); ax[0].plot(t,xi[:,1],'--',label='DCM y (nominal)'); ax[0].plot(t,zmp[:,1],':',label='ZMP y (approx.)'); ax[0].axhline(tr.leg[side][2][1],color='gray',label='Target ankle y'); ax[0].set_ylabel('y [m]'); ax[0].legend()
        ax[1].plot(t,c[:,2],label='CoM z'); ax[1].set_ylabel('z [m]'); ax[1].legend()
        ax[2].plot(t,dsp_margin,label='DSP'); ax[2].plot(t,support_margin,label='Selected foot'); ax[2].axhline(a.margin,color='gray',ls='--'); ax[2].set_ylabel('Nominal margin [m]'); ax[2].set_xlabel('Time [s]'); ax[2].legend()
        for x in ax: x.grid(alpha=.25)
        fig.tight_layout(); fig.savefig(a.out/'weight_transfer.png',dpi=150); plt.close(fig)
    except ImportError: print('matplotlib unavailable; CSV files still generated')
    if not all(checks.values()): raise SystemExit('One or more offline checks failed; do not execute trajectory.')

if __name__=='__main__': main()
