"""Compose saved motions with Cartesian, CoM-compensated airborne transitions.
No ROS publication. Model-based screening only, Gazebo use only.
"""
import csv
import json
import math
import numpy as np
from scipy.optimize import root
from scipy.spatial.transform import Rotation, Slerp
from whole_body_model import WholeBodyModel, BRIDGE_ORDER, rot
from weight_transfer import Transfer, smooth
from lateral_leg_raise import signed_margin

NAMES=('lateral_leg_raise','forward_knee_raise','backward_leg_curl')

def generate(stage, paths, urdf, sole, support, transition, clearance):
    if not math.isfinite(transition) or not 1<=transition<=30 or not math.isfinite(clearance) or not .03<=clearance<=.15:
        raise ValueError('transition must be 1..30 s, clearance 0.03..0.15 m')
    m=WholeBodyModel(urdf); tr=Transfer(m); side=support[0]; swing='l' if side=='r' else 'r'
    pivot=(tr.leg['r'][1]+tr.leg['l'][1])/2
    cfg=json.loads(sole.read_text()); front,back,half=[float(cfg[k]) for k in ('sole_x_front','sole_x_back','sole_y')]
    if min(front,back,half)<=0: raise ValueError('Invalid sole dimensions')
    data=[]; margins=[]; hz0=None; height0=None
    for path in paths:
        meta=json.loads(path.with_name('metadata.json').read_text()); param=meta.get('parameters')
        if not param: raise ValueError('Sequence requires generated trajectories with parameters; plan each motion first')
        height=param['balance']['ankle_height']; hz=param['sampling']['hz']; margins.append(param['balance']['margin'])
        if hz0 is None: hz0,height0=hz,height
        if hz!=hz0 or height!=height0: raise ValueError('All motions need identical sampling hz and ankle_height')
        arr=np.loadtxt(path,delimiter=',',skiprows=1,ndmin=2)
        with path.with_name('balance_diagnostics.csv').open() as f: rows=list(csv.DictReader(f))
        if len(rows)!=len(arr) or not np.allclose(arr[:,0],np.arange(len(arr))/hz,rtol=0,atol=1e-8) or not np.allclose([float(r['time']) for r in rows],arr[:,0],rtol=0,atol=1e-8): raise ValueError('Nonuniform or mismatched source trajectory')
        holds=np.flatnonzero([r['phase']=='hold' for r in rows]); contact=np.array([r['nominal_contact'] for r in rows])
        if len(holds)<2 or not np.all(np.diff(holds)==1) or not np.all(contact[holds]=='SSP') or np.max(abs(arr[holds,1:]-arr[holds[0],1:]))>1e-8: raise ValueError('Expected one stationary SSP hold per motion')
        data.append((arr[:,1:], rows, int(holds[0]),int(holds[-1])+1))
    zoff=height0-tr.leg['r'][2][2]; offset=np.array([0.,0.,zoff]); anchor=tr.T0[side+'_ankle_roll'].copy()
    # All IK is in the original nominal base frame, then shift z to ground.
    def state(q):
        W=m.link_poses(q,side+'_ankle_roll',anchor); B=W[m.root]; F=W[swing+'_ankle_roll']; c=sum(mass*(W[n][:3,:3]@local+W[n][:3,3]) for n,(mass,local) in m.links.items())/m.mass
        return B[:3,:3],B[:3,3],F[:3,:3],F[:3,3],c,W
    def pose(xy,R,dz,F,p,upper):
        delta=np.r_[xy,dz]; d=delta+pivot-R@pivot; q=upper.copy()
        for leg,(idx,h,f,a,b) in tr.leg.items():
            target=p if leg==swing else f; A=R.T@(F if leg==swing else np.eye(3)); v=R.T@(target-d)-h
            normal=np.cross(A[:,0],v); length=np.linalg.norm(normal)
            if length<1e-10: raise ValueError('Singular leg plane')
            normal/=length
            if normal[1]<0: normal=-normal
            yaw=np.arctan2(-normal[0],normal[1]); roll=np.arcsin(np.clip(normal[2],-1,1)); Q=rot([0,0,1],yaw)@rot([1,0,0],roll)
            x,y,z=Q.T@v
            if abs(y)>1e-8 or z>=0: raise ValueError('Unsupported leg plane')
            ck=(x*x+z*z-a*a-b*b)/(2*a*b)
            if abs(ck)>1+1e-10: raise ValueError('Unreachable ankle')
            knee=np.arccos(np.clip(ck,-1,1)); hip=np.arctan2(-x,-z)-np.arctan2(b*np.sin(knee),a+b*np.cos(knee)); V=Q.T@A
            q[idx]=[yaw,roll,hip,knee,np.arctan2(-V[2,0],V[0,0])-hip-knee,np.arctan2(-V[1,2],V[1,1])]
        return d,m.validate_q(q)
    qs=[]; labels=[]; single=[]; expected=[]; target_errors=[]
    def append(q,label,ssp,goal=None,com_goal=None):
        qs.append(q.copy()); labels.append(label); single.append(ssp); expected.append(goal); target_errors.append(com_goal)
    def copy_segment(index,start,end):
        q,rows,_,_=data[index]
        for k in range(start,end): append(q[k],NAMES_LABEL[index]+'_'+rows[k]['phase'],rows[k]['nominal_contact']=='SSP')
    NAMES_LABEL=[p.parent.parent.name for p in paths]
    def bridge(qa,qb,label):
        Ra,da,Fa,pa,ca,_=state(qa); Rb,db,Fb,pb,cb,_=state(qb)
        da=da-pivot+Ra@pivot; db=db-pivot+Rb@pivot
        sr=Slerp([0,1],Rotation.from_matrix([Ra,Rb])); sf=Slerp([0,1],Rotation.from_matrix([Fa,Fb])); n=max(2,round(transition*hz0)); seed=da[:2].copy()
        # Dip toward a configurable airborne clearance at midpoint. x/y progress
        # continuously (no stop at midpoint), smooth at both end poses.
        zmid=tr.leg[swing][2][2]+clearance
        for k in range(n+1):
            u=float(smooth(k/n)); R=sr(u).as_matrix(); F=sf(u).as_matrix(); p=(1-u)*pa+u*pb
            p[2] += 4*u*(1-u)*(zmid-(pa[2]+pb[2])/2)
            dz=(1-u)*da[2]+u*db[2]; upper=(1-u)*qa+u*qb; target=(1-u)*ca[:2]+u*cb[:2]
            def residual(xy):
                d,q=pose(xy,R,dz,F,p,upper); return (R@m.com(q)+d)[:2]-target
            try:
                if np.max(abs(residual(seed)))>1e-11:
                    sol=root(residual,seed,tol=1e-10,options={'factor':.1}); seed=sol.x.copy()
                if not np.isfinite(seed).all() or np.max(abs(residual(seed)))>1e-8: raise ValueError('CoM residual too large')
                d,q=pose(seed,R,dz,F,p,upper)
                if k in (0,n) and np.max(abs(q-(qa if k==0 else qb)))>1e-6: raise ValueError('IK endpoint does not match saved pose')
                if k<n: append(qa if k==0 else q,label,True,(F,p),target)
            except ValueError as e: raise ValueError(f'{label} at {k/hz0:.3f}s: {e}') from e
    copy_segment(0,0,data[0][3])
    for i in range(2):
        qa=data[i][0][data[i][2]]; qb=data[i+1][0][data[i+1][2]]
        bridge(qa,qb,NAMES_LABEL[i]+'_to_'+NAMES_LABEL[i+1])
        copy_segment(i+1,data[i+1][2],data[i+1][3] if i==0 else len(data[i+1][0]))
    q=np.asarray(qs); single=np.asarray(single); t=np.arange(len(q))/hz0; cs=[]; feet=[]; clear=[]; errors=[]; com_errors=[]; support_errors=[]
    corners=np.array([[x,y,-height0] for x in (-back,front) for y in (-half,half)])
    for k,v in enumerate(q):
        R,d,F,p,c,W=state(v); cs.append(c+offset); feet.append(p-tr.leg[swing][2]); clear.append(np.min((corners@F.T+p+offset)[:,2])); A=W[side+'_ankle_roll']; support_errors.append(np.max(abs(A-anchor)))
        if expected[k] is not None:
            E,P=expected[k]; errors.append(max(np.linalg.norm(p-P),np.linalg.norm(F-E))); com_errors.append(np.max(abs(c[:2]-target_errors[k])))
            if clear[-1]<.01: raise ValueError('Transition nominal sole clearance < 10 mm')
        if not single[k] and (np.max(abs(p-tr.leg[swing][2]))>1e-7 or np.max(abs(F-np.eye(3)))>1e-7): raise ValueError('DSP swing foot not at original pose')
    c=np.asarray(cs); feet=np.asarray(feet); clear=np.asarray(clear); dt=1/hz0; cd=np.gradient(c,dt,axis=0,edge_order=2); cdd=np.gradient(cd,dt,axis=0,edge_order=2); denom=9.81+cdd[:,2]
    if np.min(denom)<=0: raise ValueError('Nonpositive modeled normal acceleration')
    zmp=c[:,:2]-c[:,2,None]*cdd[:,:2]/denom[:,None]; xi=c[:,:2]+cd[:,:2]/np.sqrt(9.81/c[0,2]); polys={sid:tr.leg[sid][2][:2]+corners[:,:2] for sid in ('r','l')}
    ssp=signed_margin(zmp,polys[side]); dsp=signed_margin(zmp,np.concatenate(list(polys.values()))); active=np.where(single,ssp,dsp)
    if np.min(active)<max(margins) or max(errors)>1e-7 or max(com_errors)>1e-7 or max(support_errors)>1e-7: raise ValueError('Sequence failed nominal ZMP / IK / CoM checks')
    if np.min(clear[single])<-.0003: raise ValueError('Nominal sole penetrates ground')
    stage.mkdir(parents=True,exist_ok=True)
    np.savetxt(stage/'joint_trajectory.csv',np.column_stack((t,q)),delimiter=',',header=','.join(['time',*BRIDGE_ORDER]),comments='')
    with (stage/'balance_diagnostics.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['time','phase','nominal_contact','swing_x','swing_y','swing_lift','nominal_clearance','com_x','com_y','com_z','dcm_x_nominal','dcm_y_nominal','zmp_x_approx','zmp_y_approx','active_margin','ssp_margin'])
        for k in range(len(t)): w.writerow([t[k],labels[k],'SSP' if single[k] else 'DSP',*feet[k],clear[k],*c[k],*xi[k],*zmp[k],active[k],ssp[k]])
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig,ax=plt.subplots(3,1,figsize=(11,8),sharex=True); ax[0].plot(t,feet); ax[0].legend(['x','y','z']); ax[0].set_ylabel('Swing offset [m]'); ax[1].plot(t,clear); ax[1].set_ylabel('Nominal clearance [m]'); ax[2].plot(t,active); ax[2].axhline(max(margins),ls='--',color='gray'); ax[2].set_ylabel('ZMP margin [m]'); ax[2].set_xlabel('Time [s]')
        for a in ax: a.grid(alpha=.3); a.fill_between(t,0,1,where=single,transform=a.get_xaxis_transform(),alpha=.08)
        fig.tight_layout(); fig.savefig(stage/'sequence.png',dpi=150); plt.close(fig)
    except ImportError: pass
    print('Nominal SSP duration [s]:',np.sum(single)/hz0,'minimum transition sole clearance [m]:',min(v for v,e in zip(clear,expected) if e is not None),'minimum active margin [m]:',min(active), 'max transition CoM error [m]:',max(com_errors))
    return max(margins)
