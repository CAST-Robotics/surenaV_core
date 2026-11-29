#!/usr/bin/env python3
"""Offline SURENA V lateral leg raise with synchronized arm abduction. Reuses weight-transfer and whole-body models.
No ROS publication. Only for simulation; nominal ZMP check neglects angular momentum.
V2: coordinated lateral torso roll, arm abduction and swing ankle translation.
Support ankle stays level; airborne swing ankle roll can relax. Lateral CoM
is compensated offline; no actual contact or stability is guaranteed.
"""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import brentq
from scipy.spatial import ConvexHull
from whole_body_model import WholeBodyModel, BRIDGE_ORDER, rot
from weight_transfer import Transfer, smooth


class LateralRaise(Transfer):
    def __init__(self, model):
        super().__init__(model)
        self.pivot = (self.leg['r'][1] + self.leg['l'][1])/2

    def ik_feet(self, delta, lift, swing, lateral, arm, torso, opposite_arm=0., swing_roll_relax=0.):
        """World-fixed support ankle, horizontal ankle orientations, base roll about hip midpoint."""
        R = rot([1,0,0], torso)
        d = delta + self.pivot - R@self.pivot
        q = self.q0.copy()
        for side, (idx, h, f, a, b) in self.leg.items():
            target = f + np.array([0., lateral if side == swing else 0., lift if side == swing else 0.])
            x, y, z = R.T@(target-d)-h
            roll = np.arctan2(y, -z)
            zp = -np.hypot(y, z)
            cosk = (x*x + zp*zp - a*a - b*b)/(2*a*b)
            if abs(cosk) > 1+1e-10:
                raise ValueError('Unreachable ankle target')
            knee = np.arccos(np.clip(cosk, -1., 1.))
            hip = np.arctan2(-x, -zp)-np.arctan2(b*np.sin(knee), a+b*np.cos(knee))
            ankle_roll = -roll-torso
            if side == swing:
                ankle_roll *= 1.-swing_roll_relax
            q[idx] = [0., roll, hip, knee, -hip-knee, ankle_roll]
        q[self.m.index[swing+"_arm_roll_joint"]] = arm
        support = "r" if swing == "l" else "l"
        q[self.m.index[support+"_arm_roll_joint"]] = opposite_arm
        return d, R, self.m.validate_q(q)

    def lifted_pose(self, side, drop, lift, lateral, arm, torso, y0, opposite_arm=0., com_offset=0., swing_roll_relax=0.):
        swing = 'l' if side == 'r' else 'r'
        target = self.support_com_y(side, com_offset)
        def pose(y):
            return self.ik_feet(np.array([0., y, -drop]), lift, swing, lateral, arm, torso, opposite_arm, swing_roll_relax)
        def residual(y):
            d, R, q = pose(y)
            return (R@self.m.com(q)+d)[1]-target
        try:
            r0 = residual(y0)
            if abs(r0) < 1e-11:
                return pose(y0)
            for width in (.002, .005, .01, .02, .04, .06, .08):
                for y in (y0-width, y0+width):
                    try:
                        if residual(y)*r0 <= 0:
                            return pose(brentq(residual, min(y,y0), max(y,y0), xtol=1e-12))
                    except ValueError:
                        continue
        except ValueError:
            pass
        # Fall back to a local scan if the previous upright seed is not feasible.
        last = None
        for y in np.linspace(y0-.12,y0+.12,121):
            try:
                r = residual(y)
                if abs(r)<1e-11: return pose(y)
                if last is not None and r*last[1]<0:
                    return pose(brentq(residual,last[0],y,xtol=1e-12))
                last=(y,r)
            except ValueError:
                last=None
        raise ValueError('No feasible lateral CoM compensation for lifted foot and torso roll')


def signed_margin(points, poly):
    eq = ConvexHull(poly).equations
    return np.min(-(points @ eq[:, :2].T + eq[:, 2]) /
                  np.linalg.norm(eq[:, :2], axis=1), axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[3]
    p.add_argument('--urdf', type=Path, default=root/'simulation/surenaV_description/urdf/surenaV.urdf')
    p.add_argument('--config', type=Path, default=root/'gait_planner/config/surenav_config.json')
    p.add_argument('--support', choices=['right','left'], default='right')
    p.add_argument('--height', type=float, default=.08, help='target swing ankle lift in m')
    p.add_argument('--initial-lift', type=float, default=.015)
    p.add_argument('--lateral', type=float, default=.08, help='outward ankle displacement [m]')
    p.add_argument('--arm', type=float, default=.70, help='outward shoulder roll magnitude [rad]')
    p.add_argument('--opposite-arm', type=float, default=0., help='outward support-side shoulder roll magnitude [rad]')
    p.add_argument('--torso-roll', type=float, default=.14, help='torso inclination toward support [rad]')
    p.add_argument('--pose', type=float, default=4., help='lateral pose transition time [s]')
    p.add_argument('--drop', type=float, default=.035)
    p.add_argument('--ankle-height', type=float, default=.06, help='assumed nominal ground offset')
    p.add_argument('--margin', type=float, default=.015)
    p.add_argument('--hz', type=int, default=200)
    p.add_argument('--prepare', type=float, default=4.)
    p.add_argument('--shift', type=float, default=4.)
    p.add_argument('--settle', type=float, default=1.)
    p.add_argument('--lift', type=float, default=3.)
    p.add_argument('--hold', type=float, default=1.)
    p.add_argument('--out', type=Path, default=Path('lateral_leg_v2_output'))
    p.add_argument('--com-offset', type=float, default=0., help='CoM target offset toward body center [m]')
    p.add_argument('--swing-roll-relax', type=float, default=0., help='fraction of level-foot ankle roll removed at peak pose [0..1]')
    a = p.parse_args()
    if not np.isfinite(a.swing_roll_relax) or not 0 <= a.swing_roll_relax <= 1:
        p.error('swing_roll_relax must be 0..1')
    vals=[a.height,a.drop,a.ankle_height,a.prepare,a.shift,a.settle,a.lift,a.hold,a.initial_lift,a.lateral,a.pose]
    if not np.isfinite(vals+[a.margin,a.arm,a.torso_roll,a.opposite_arm]).all() or min(vals)<=0 or a.margin<0 or a.arm<0 or a.opposite_arm<0 or not 0<=a.torso_roll<=.5 or a.initial_lift>a.height or not 10<=a.hz<=1000:
        p.error('invalid parameters')
    model=WholeBodyModel(a.urdf); tr=LateralRaise(model)
    cfg=json.loads(a.config.read_text())
    side=a.support[0]; swing='l' if side=='r' else 'r'; direction=1 if swing=='l' else -1
    ygoal=tr.target_y(side,a.drop,a.com_offset)
    if not np.isfinite(a.com_offset) or not 0 <= a.com_offset <= min(.05, float(cfg['sole_y'])-a.margin):
        p.error('com_offset exceeds allowed inward range or nominal sole margin')
    zoff=a.ankle_height-tr.leg['r'][2][2]
    phases=[('prepare',a.prepare),('shift',a.shift),('settle',a.settle),('lift',a.lift),('extend',a.pose),('hold',a.hold),('retract',a.pose),('lower',a.lift),('settle_down',a.settle),('return',a.shift),('recover',a.prepare)]
    t=[]; qs=[]; cs=[]; labels=[]; heights=[]; errors=[]; roterrs=[]; deltas=[]; laterals=[]; arms=[]; rolls=[]; opposite_arms=[]; clearances=[]; foot_rolls=[]
    half=float(cfg['sole_y']); front=float(cfg['sole_x_front']); back=float(cfg['sole_x_back'])
    corners=np.array([[x,y,-a.ankle_height] for x in (-back,front) for y in (-half,half)])
    # Cache repeated lifted configurations for symmetric lift/lower and hold.
    cache={}
    for phase,duration in phases:
        n=max(2,round(duration*a.hz))
        for k in range(n+(phase=='recover')):
            s=smooth(k/n); h=0.; lateral=0.; arm=0.; opposite_arm=0.; torso=0.; relax=0.; R=np.eye(3)
            if phase=='prepare': d=np.array([0.,0.,-a.drop*s*s])
            elif phase=='shift': d=np.array([0.,ygoal*s,-a.drop])
            elif phase=='return': d=np.array([0.,ygoal*(1-s),-a.drop])
            elif phase=='recover': d=np.array([0.,0.,-a.drop*(1-s)**2])
            else: d=np.array([0.,ygoal,-a.drop])
            if phase in ('lift','extend','hold','retract','lower'):
                if phase=='lift': h=a.initial_lift*s; u=0.
                elif phase=='lower': h=a.initial_lift*smooth((n-k)/n); u=0.
                else:
                    u=s if phase=='extend' else smooth((n-k)/n) if phase=='retract' else 1.
                    h=a.initial_lift+(a.height-a.initial_lift)*u
                lateral=direction*a.lateral*u; arm=direction*a.arm*u; torso=direction*a.torso_roll*u; opposite_arm=-direction*a.opposite_arm*u
                relax=a.swing_roll_relax*u
                key=tuple(round(float(v),13) for v in (h,lateral,arm,torso,opposite_arm,relax))
                if key not in cache: cache[key]=tr.lifted_pose(side,a.drop,h,lateral,arm,torso,ygoal,opposite_arm,a.com_offset,relax)
                d,R,q=cache[key]
            else:
                q=tr.ik(d)
            T=model.fk(q)
            c=R@(sum(m*(T[name][:3,:3]@local+T[name][:3,3]) for name,(m,local) in model.links.items())/model.mass)+d+[0.,0.,zoff]
            e=max(np.linalg.norm(R@T[sid+'_ankle_roll'][:3,3]+d-tr.leg[sid][2]-[0.,lateral if sid==swing else 0.,h if sid==swing else 0.]) for sid in ('r','l'))
            swing_roll=relax*(q[model.index[swing+'_hip_roll_joint']]+torso)
            er=max(np.linalg.norm(R@T[sid+'_ankle_roll'][:3,:3]-(rot([1,0,0],swing_roll) if sid==swing else np.eye(3))) for sid in ('r','l'))
            F=R@T[swing+'_ankle_roll'][:3,:3]
            P=R@T[swing+'_ankle_roll'][:3,3]+d+[0.,0.,zoff]
            clearances.append(float(np.min((corners@F.T+P)[:,2])))
            foot_rolls.append(swing_roll)
            t.append(len(t)/a.hz); qs.append(q); cs.append(c); labels.append(phase); heights.append(h); errors.append(e); roterrs.append(er); deltas.append(d); laterals.append(lateral); arms.append(arm); rolls.append(torso); opposite_arms.append(opposite_arm)
    t,q,c,h,d=map(np.asarray,(t,qs,cs,heights,deltas)); dt=1/a.hz
    cd=np.gradient(c,dt,axis=0,edge_order=2); cdd=np.gradient(cd,dt,axis=0,edge_order=2)
    denom=9.81+cdd[:,2]
    if min(denom)<=0: raise ValueError('Nonpositive modeled normal acceleration')
    zmp=c[:,:2]-c[:,2,None]*cdd[:,:2]/denom[:,None]
    xi=c[:,:2]+cd[:,:2]/np.sqrt(9.81/c[0,2]) # nominal fixed-height diagnostic only
    front,back,half=[float(cfg[k]) for k in ('sole_x_front','sole_x_back','sole_y')]
    if min(front,back,half)<=0: raise ValueError('invalid nominal sole polygon')
    polys={sid:tr.leg[sid][2][:2]+np.array([[-back,-half],[front,-half],[front,half],[-back,half]]) for sid in ('r','l')}
    dsp=signed_margin(zmp,np.concatenate(list(polys.values())))
    ssp=signed_margin(zmp,polys[side]); single=np.isin(labels,['lift','extend','hold','retract','lower'])
    active=np.where(single,ssp,dsp)
    qd=np.gradient(q,dt,axis=0,edge_order=2)
    limits={j.get('name'):float(j.find('limit').get('velocity','inf')) for j in ET.parse(a.urdf).getroot().findall('joint') if j.get('type')!='fixed'}
    ratio=np.max(np.abs(qd)/np.array([limits[n] for n in BRIDGE_ORDER]))
    checks={'ankle_pose_tracking':max(errors)<1e-7 and max(roterrs)<1e-7,
            'joint_velocity':bool(ratio<=1+1e-8),
            'nominal_active_zmp_margin':bool(min(active)>=a.margin),
            'ssp_com_lateral_target':bool(max(abs(c[single,1]-tr.support_com_y(side,a.com_offset)))<1e-7),
            'nominal_sole_clearance':bool(min(clearances)>=-1e-9),
            'return_to_initial':bool(np.max(abs(q[-1]-q[0]))<1e-9)}
    print('Support:',a.support,'outward ankle displacement [m]:',max(abs(np.array(laterals))),'arm roll amplitude [rad]:',max(abs(np.array(arms))),'opposite arm roll amplitude [rad]:',max(abs(np.array(opposite_arms))),'torso roll [rad]:',max(abs(np.array(rolls))),'swing height [m]:',max(h),'samples:',len(t),'duration [s]:',t[-1])
    print('CoM at hold [m]:',c[np.array(labels)=='hold'][0])
    print('Max ankle error [m]:',max(errors),'rotation matrix error:',max(roterrs))
    print('Max joint velocity [rad/s]:',np.max(abs(qd)),'max URDF velocity ratio:',ratio)
    print('Min nominal SSP ZMP margin [m]:',min(ssp[single]),'min active margin [m]:',min(active))
    print('Offline checks:',checks)
    print('Nominal contact schedule only; sole geometry and ground height unverified. Angular momentum, collision, torque and contact forces not checked. No commands published.')
    if not all(checks.values()): raise SystemExit('Failed offline checks: no new trajectory written.')
    a.out.mkdir(parents=True,exist_ok=True)
    np.savetxt(a.out/'joint_trajectory.csv',np.column_stack([t,q]),delimiter=',',header=','.join(['time']+list(BRIDGE_ORDER)),comments='')
    with (a.out/'balance_diagnostics.csv').open('w') as f:
        f.write('time,phase,nominal_contact,swing_lift,swing_lateral,arm_roll,torso_roll,com_x,com_y,com_z,dcm_x_nominal,dcm_y_nominal,zmp_x_approx,zmp_y_approx,active_margin,ssp_margin,ankle_error,base_dx,base_dy,base_dz,opposite_arm_roll,swing_foot_roll,nominal_clearance\n')
        for i in range(len(t)):
            values=[t[i],labels[i],'SSP' if single[i] else 'DSP',h[i],laterals[i],arms[i],rolls[i],*c[i],*xi[i],*zmp[i],active[i],ssp[i],errors[i],*d[i],opposite_arms[i],foot_rolls[i],clearances[i]]
            f.write(','.join(map(str,values))+'\n')
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax=plt.subplots(6,1,figsize=(10,12),sharex=True)
        ax[0].plot(t,c[:,1],label='CoM y'); ax[0].plot(t,xi[:,1],'--',label='DCM y (nominal)'); ax[0].plot(t,zmp[:,1],':',label='ZMP y (approx.)'); ax[0].legend(); ax[0].set_ylabel('y [m]')
        ax[1].plot(t,h); ax[1].set_ylabel('Swing lift [m]')
        ax[2].plot(t,laterals); ax[2].set_ylabel('Swing y offset [m]')
        ax[3].plot(t,arms,label='Swing-side arm'); ax[3].plot(t,opposite_arms,label='Support-side arm'); ax[3].plot(t,rolls,label='Torso'); ax[3].set_ylabel('Roll [rad]'); ax[3].legend()
        ax[4].plot(t,c[:,2]); ax[4].set_ylabel('CoM z [m]')
        ax[5].plot(t,active,label='Active nominal polygon'); ax[5].axhline(a.margin,ls='--',color='gray'); ax[5].set_ylabel('ZMP margin [m]'); ax[5].set_xlabel('Time [s]'); ax[5].legend()
        for x in ax:
            x.axvspan(t[single][0],t[single][-1],alpha=.10); x.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(a.out/'lateral_leg_raise_v2.png',dpi=150); plt.close(fig)
    except ImportError: print('Matplotlib not available; CSV generated.')

if __name__=='__main__': main()
