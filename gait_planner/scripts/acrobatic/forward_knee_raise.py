#!/usr/bin/env python3
"""SURENA V offline forward knee raise V2. Backward torso pitch and both arms, fixed support ankle,
level swing ankle, two-axis whole-body CoM compensation in nominal SSP.
No ROS publishing. Simulation only; nominal ZMP neglects angular momentum.
"""
import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import root
from scipy.spatial import ConvexHull
from whole_body_model import WholeBodyModel, BRIDGE_ORDER, rot
from weight_transfer import Transfer, smooth


class ForwardRaise(Transfer):
    def __init__(self, model):
        super().__init__(model)
        self.pivot = (self.leg['r'][1]+self.leg['l'][1])/2
        for side in ('r','l'):
            joint = next(j for j in model.joints if j[0] == side+'_arm_pitch_joint')
            if not np.allclose(joint[5], [0,1,0]) or not np.allclose(joint[4][:3,:3], np.eye(3)):
                raise ValueError('Unsupported shoulder pitch convention')

    def ik_swing(self, delta, swing, forward, height, pitch=0., arm=0.):
        # Negative world pitch leans the torso backward (+x forward, +z up).
        R = rot([0,1,0], -pitch)
        d = delta + self.pivot - R@self.pivot
        F = R.T  # desired ankle orientation in base: world identity
        q = self.q0.copy()
        for side, (idx, h, f, a, b) in self.leg.items():
            target = f + (np.array([forward, 0., height]) if side == swing else 0.)
            v = R.T@(target-d)-h
            # The leg's sagittal plane contains v and desired ankle x axis.
            normal = np.cross(F[:,0], v)
            norm = np.linalg.norm(normal)
            if norm < 1e-10: raise ValueError('Singular leg plane')
            normal /= norm
            if normal[1] < 0: normal = -normal
            yaw = np.arctan2(-normal[0], normal[1])
            roll = np.arcsin(np.clip(normal[2],-1.,1.))
            Q = rot([0,0,1],yaw)@rot([1,0,0],roll)
            x,y,z = Q.T@v
            if abs(y)>1e-8 or z>=0: raise ValueError('Unsupported leg plane')
            cosk = (x*x+z*z-a*a-b*b)/(2*a*b)
            if abs(cosk)>1+1e-10: raise ValueError('Unreachable ankle target')
            knee=np.arccos(np.clip(cosk,-1.,1.))
            hip=np.arctan2(-x,-z)-np.arctan2(b*np.sin(knee),a+b*np.cos(knee))
            W=Q.T@F
            total_pitch=np.arctan2(-W[2,0],W[0,0])
            ankle_roll=np.arctan2(-W[1,2],W[1,1])
            q[idx]=[yaw,roll,hip,knee,total_pitch-hip-knee,ankle_roll]
        for side in ('r','l'):
            q[self.m.index[side+'_arm_pitch_joint']]=arm
        return d,R,self.m.validate_q(q)

    def compensated(self, swing, drop, forward, height, target, seed, pitch, arm):
        def pose(xy):
            return self.ik_swing(np.r_[xy,-drop],swing,forward,height,pitch,arm)
        def residual(xy):
            d,R,q=pose(xy)
            return (R@self.m.com(q)+d)[:2]-target
        try:
            if np.linalg.norm(residual(seed),np.inf)<1e-11:
                return seed.copy(),*pose(seed)
            sol=root(residual,seed,tol=1e-10,options={'factor':0.1,'diag':[1.,1.]})
            if not np.isfinite(sol.x).all() or np.linalg.norm(residual(sol.x),np.inf)>1e-8:
                raise ValueError('CoM solver residual too large')
            return sol.x.copy(),*pose(sol.x)
        except ValueError as exc:
            raise ValueError('Infeasible compensated pose (forward %.5f, lift %.5f, pitch %.5f): %s' % (forward,height,pitch,exc)) from exc


def margin(points, polygon):
    eq = ConvexHull(polygon).equations
    return np.min(-(points @ eq[:, :2].T + eq[:, 2]) / np.linalg.norm(eq[:, :2], axis=1), axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parents[2]
    p.add_argument('--urdf', type=Path, default=repo/'simulation/surenaV_description/urdf/surenaV.urdf')
    p.add_argument('--config', type=Path, default=repo/'gait_planner/config/surenav_config.json')
    p.add_argument('--support', choices=['right', 'left'], default='right')
    p.add_argument('--forward', type=float, default=.12, help='forward ankle displacement [m]')
    p.add_argument('--height', type=float, default=.10, help='ankle lift [m]')
    p.add_argument('--torso-pitch', type=float, default=.10, help='backward torso inclination magnitude [rad]')
    p.add_argument('--arm-back', type=float, default=.22, help='backward shoulder pitch relative to torso [rad], both arms')
    p.add_argument('--initial-lift', type=float, default=.015)
    p.add_argument('--drop', type=float, default=.035)
    p.add_argument('--ankle-height', type=float, default=.06, help='nominal ground offset, not mesh verified')
    p.add_argument('--margin', type=float, default=.015)
    p.add_argument('--hz', type=int, default=200)
    p.add_argument('--prepare', type=float, default=4.)
    p.add_argument('--shift', type=float, default=4.)
    p.add_argument('--settle', type=float, default=1.)
    p.add_argument('--lift', type=float, default=3.)
    p.add_argument('--pose', type=float, default=4.)
    p.add_argument('--hold', type=float, default=1.)
    p.add_argument('--out', type=Path, default=Path('forward_knee_v2_output'))
    p.add_argument('--com-offset', type=float, default=0., help='CoM target offset toward body center [m]')
    a = p.parse_args()
    vals=[a.forward,a.height,a.initial_lift,a.drop,a.ankle_height,a.prepare,a.shift,a.settle,a.lift,a.pose,a.hold]
    if not np.isfinite(vals+[a.margin,a.torso_pitch,a.arm_back]).all() or min(vals)<=0 or a.initial_lift>=a.height or a.margin<0 or not 0<=a.torso_pitch<=.35 or not 0<=a.arm_back<=.7 or not 10<=a.hz<=1000:
        p.error('Invalid parameters')
    m = WholeBodyModel(a.urdf); tr = ForwardRaise(m); cfg=json.loads(a.config.read_text())
    side=a.support[0]; swing='l' if side=='r' else 'r'
    ygoal=tr.target_y(side,a.drop,a.com_offset)
    d_hold=np.array([0., ygoal, -a.drop])
    # Preserve the longitudinal CoM achieved by the tested weight-transfer phase;
    # lateral CoM is above support ankle. Check this 2D point against the sole.
    target=tr.com(d_hold)[:2]
    if not np.isfinite(a.com_offset) or not 0 <= a.com_offset <= min(.05, float(cfg['sole_y'])-a.margin):
        p.error('com_offset exceeds allowed inward range or nominal sole margin')
    zoff=a.ankle_height-tr.leg['r'][2][2]
    phases=[('prepare',a.prepare),('shift',a.shift),('settle',a.settle),('lift',a.lift),('extend',a.pose),('hold',a.hold),('retract',a.pose),('lower',a.lift),('settle_down',a.settle),('return',a.shift),('recover',a.prepare)]
    single_phases={'lift','extend','hold','retract','lower'}
    ts=[]; qs=[]; cs=[]; ds=[]; labels=[]; heights=[]; forwards=[]; errors=[]; roterrs=[]; pitches=[]; arms=[]
    cache={}; seed=d_hold[:2].copy()
    for phase,duration in phases:
        n=max(2,round(duration*a.hz))
        for k in range(n+int(phase=='recover')):
            s=float(smooth(k/n)); h=0.; x=0.; pitch=0.; arm=0.; R=np.eye(3)
            if phase=='prepare': d=np.array([0.,0.,-a.drop*s*s])
            elif phase=='shift': d=np.array([0.,ygoal*s,-a.drop])
            elif phase=='return': d=np.array([0.,ygoal*(1-s),-a.drop])
            elif phase=='recover': d=np.array([0.,0.,-a.drop*(1-s)**2])
            else: d=d_hold.copy()
            if phase in single_phases:
                if phase=='lift': h=a.initial_lift*s
                elif phase=='lower': h=a.initial_lift*float(smooth((n-k)/n))
                else:
                    u=s if phase=='extend' else float(smooth((n-k)/n)) if phase=='retract' else 1.
                    x=a.forward*u; h=a.initial_lift+(a.height-a.initial_lift)*u
                    pitch=a.torso_pitch*u; arm=a.arm_back*u
                key=tuple(round(v,13) for v in (x,h,pitch,arm))
                if key not in cache: cache[key]=tr.compensated(swing,a.drop,x,h,target,seed,pitch,arm)
                seed,d,R,q=cache[key]
            else: q=tr.ik(d)
            T=m.fk(q)
            c=R@(sum(mass*(T[name][:3,:3]@local+T[name][:3,3]) for name,(mass,local) in m.links.items())/m.mass)+d+[0.,0.,zoff]
            e=max(np.linalg.norm(R@T[sid+'_ankle_roll'][:3,3]+d-tr.leg[sid][2]-(np.array([x,0.,h]) if sid==swing else 0.)) for sid in ('r','l'))
            er=max(np.linalg.norm(R@T[sid+'_ankle_roll'][:3,:3]-np.eye(3)) for sid in ('r','l'))
            ts.append(len(ts)/a.hz); qs.append(q); cs.append(c); ds.append(d); labels.append(phase); heights.append(h); forwards.append(x); errors.append(e); roterrs.append(er); pitches.append(pitch); arms.append(arm)
    t,q,c,d,h,x=map(np.asarray,(ts,qs,cs,ds,heights,forwards)); dt=1/a.hz
    single=np.isin(labels,list(single_phases)); hold=np.array(labels)=='hold'; lift_end=np.flatnonzero(np.array(labels)=='extend')[0]
    cd=np.gradient(c,dt,axis=0,edge_order=2); cdd=np.gradient(cd,dt,axis=0,edge_order=2)
    denom=9.81+cdd[:,2]
    if min(denom)<=0: raise ValueError('Nonpositive modeled normal acceleration')
    zmp=c[:,:2]-c[:,2,None]*cdd[:,:2]/denom[:,None]
    xi=c[:,:2]+cd[:,:2]/np.sqrt(9.81/c[0,2])
    front,back,half=[float(cfg[k]) for k in ('sole_x_front','sole_x_back','sole_y')]
    if min(front,back,half)<=0: raise ValueError('Invalid nominal sole polygon')
    polys={sid:tr.leg[sid][2][:2]+np.array([[-back,-half],[front,-half],[front,half],[-back,half]]) for sid in ('r','l')}
    ssp=margin(zmp,polys[side]); dsp=margin(zmp,np.concatenate(list(polys.values()))); active=np.where(single,ssp,dsp)
    lim={j.get('name'):float(j.find('limit').get('velocity','inf')) for j in ET.parse(a.urdf).getroot().findall('joint') if j.get('type')!='fixed'}
    vel_limits=np.array([lim[n] for n in BRIDGE_ORDER]); qd=np.gradient(q,dt,axis=0,edge_order=2)
    ratio=max(np.max(abs(qd)/vel_limits),np.max(abs(np.diff(q,axis=0)/dt)/vel_limits))
    hip=q[:,m.index[swing+'_hip_pitch_joint']]; knee=q[:,m.index[swing+'_knee_joint']]
    com_error=np.max(np.linalg.norm(c[single,:2]-target,axis=1))
    checks={'ankle_pose_tracking':max(errors)<1e-7 and max(roterrs)<1e-7, 'joint_velocity':bool(ratio<=1+1e-8), 'nominal_active_zmp_margin':bool(min(active)>=a.margin), 'ssp_com_xy_target':bool(com_error<1e-7), 'forward_hip_and_knee_flexion':bool(hip[hold][0]<hip[lift_end] and knee[hold][0]>knee[lift_end]), 'return_to_initial':bool(np.max(abs(q[-1]-q[0]))<1e-9)}
    print('Support:',a.support,'samples:',len(t),'duration [s]:',t[-1])
    print('Swing ankle forward/lift [m]:',a.forward,a.height,'hold hip/knee [deg]:',np.rad2deg([hip[hold][0],knee[hold][0]]))
    print('Hold torso backward / shoulder backward relative to torso [deg]:',np.rad2deg([a.torso_pitch,a.arm_back]))
    print('Hold CoM [m]:',c[hold][0], 'max SSP CoM xy error [m]:',com_error)
    print('Max ankle error [m]:',max(errors),'max rotation matrix error:',max(roterrs))
    print('Max joint velocity [rad/s]:',np.max(abs(qd)),'max velocity ratio:',ratio)
    print('Min nominal SSP ZMP margin [m]:',min(ssp[single]),'min active margin [m]:',min(active))
    print('Offline checks:',checks)
    print('Nominal contacts/sole geometry and ground height assumed. No angular momentum, collision, torque or contact force validation. No commands published.')
    if not all(checks.values()): raise SystemExit('Failed checks; no new output written. Do not execute old output.')
    a.out.mkdir(parents=True,exist_ok=True)
    np.savetxt(a.out/'joint_trajectory.csv',np.column_stack([t,q]),delimiter=',',header=','.join(['time']+list(BRIDGE_ORDER)),comments='')
    with (a.out/'balance_diagnostics.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['time','phase','nominal_contact','swing_forward','swing_lift','swing_hip_pitch','swing_knee','com_x','com_y','com_z','dcm_x_nominal','dcm_y_nominal','zmp_x_approx','zmp_y_approx','active_margin','ssp_margin','ankle_error','base_dx','base_dy','base_dz','torso_backward_pitch','arm_backward_pitch'])
        for k in range(len(t)): w.writerow([t[k],labels[k],'SSP' if single[k] else 'DSP',x[k],h[k],hip[k],knee[k],*c[k],*xi[k],*zmp[k],active[k],ssp[k],errors[k],*d[k],pitches[k],arms[k]])
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig,ax=plt.subplots(6,1,figsize=(10,13),sharex=True)
        for j in range(2):
            ax[j].plot(t,c[:,j],label='CoM'); ax[j].plot(t,xi[:,j],'--',label='DCM (nominal)'); ax[j].plot(t,zmp[:,j],':',label='ZMP (approx.)'); ax[j].set_ylabel('xy'[j]+' [m]'); ax[j].legend()
        ax[2].plot(t,x,label='Forward'); ax[2].plot(t,h,label='Lift'); ax[2].set_ylabel('Ankle offset [m]'); ax[2].legend()
        ax[3].plot(t,np.rad2deg(-hip),label='Hip flexion'); ax[3].plot(t,np.rad2deg(knee),label='Knee flexion'); ax[3].set_ylabel('Angle [deg]'); ax[3].legend()
        ax[4].plot(t,np.rad2deg(pitches),label='Torso backward'); ax[4].plot(t,np.rad2deg(arms),label='Shoulder backward (relative)'); ax[4].set_ylabel('Angle [deg]'); ax[4].legend()
        ax[5].plot(t,active,label='Active nominal polygon'); ax[5].axhline(a.margin,ls='--',color='gray'); ax[5].set_ylabel('ZMP margin [m]'); ax[5].set_xlabel('Time [s]'); ax[5].legend()
        for a1 in ax: a1.axvspan(t[single][0],t[single][-1],alpha=.1); a1.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(a.out/'forward_knee_raise_v2.png',dpi=150); plt.close(fig)
    except ImportError: print('matplotlib unavailable; CSV generated.')


if __name__=='__main__': main()
