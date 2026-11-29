#!/usr/bin/env python3
"""Offline SURENA V centroidal dynamics and uniform time-scaling screening.
Uses URDF inertias as supplied (flags nonphysical tensors); no ROS commands.
Requires whole_body_model.py, numpy, scipy; matplotlib optional.
"""
import argparse, csv, json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull
from whole_body_model import WholeBodyModel, BRIDGE_ORDER, origin


def read_inputs(path, diagnostics):
    with path.open() as f:
        if next(csv.reader(f)) != ['time', *BRIDGE_ORDER]:
            raise ValueError('Unexpected trajectory column order')
    data = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    t, q = data[:,0], data[:,1:]
    if q.shape[1] != 29 or len(t)<5 or not np.isfinite(data).all():
        raise ValueError('Invalid trajectory')
    dt = np.diff(t)
    if abs(t[0])>1e-8 or min(dt)<=0 or not np.allclose(dt,dt[0],rtol=1e-6,atol=1e-9):
        raise ValueError('Expected uniform increasing time from zero')
    with diagnostics.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows)!=len(t) or not np.allclose([float(r['time']) for r in rows],t,rtol=0,atol=1e-8):
        raise ValueError('Diagnostics time does not match trajectory')
    contact=np.array([r['nominal_contact'] for r in rows])
    if not set(contact)<= {'DSP','SSP'} or not np.any(contact=='SSP'):
        raise ValueError('Expected DSP/SSP contact schedule')
    old=np.array([[float(r['com_'+k]) for k in 'xyz'] for r in rows])
    return t,q,contact=='SSP',old


def inertias(urdf):
    root=ET.parse(urdf).getroot(); tensors={}; issues=[]
    for link in root.findall('link'):
        name=link.get('name'); inertial=link.find('inertial'); x=inertial.find('inertia').attrib
        a,b,c,d,e,f=[float(x[k]) for k in ('ixx','ixy','ixz','iyy','iyz','izz')]
        I=np.array([[a,b,c],[b,d,e],[c,e,f]])
        if not np.isfinite(I).all(): raise ValueError('Nonfinite inertia: '+name)
        eig=np.linalg.eigvalsh(I); mass=float(inertial.find('mass').get('value'))
        if mass>0 and (eig[0]<=1e-10 or eig[2]>eig[0]+eig[1]+1e-10):
            issues.append(name)
        R=origin(inertial)[:3,:3]; tensors[name]=R@I@R.T
    limits={j.get('name'):float(j.find('limit').get('velocity')) for j in root.findall('joint') if j.get('type')!='fixed'}
    vel=np.array([limits[n] for n in BRIDGE_ORDER])
    if not np.isfinite(vel).all() or np.any(vel<=0): raise ValueError('Invalid velocity limits')
    return tensors,issues,vel


def world_kinematics(model,q,support,height):
    # Reconstruct world frame used by original planners: nominal zero base,
    # right ankle at assumed height above ground; anchor chosen support ankle.
    nominal=model.fk(np.zeros(29)); offset=np.array([0.,0.,height-nominal['r_ankle_roll'][2,3]])
    anchor=nominal[support+'_ankle_roll'].copy(); anchor[:3,3]+=offset
    names=list(model.links); n=len(q)
    pos=np.empty((n,len(names),3)); R=np.empty((n,len(names),3,3)); feet=np.empty((n,2,3)); foot_R=np.empty((n,2,3,3))
    for k,v in enumerate(q):
        T=model.link_poses(v,support+'_ankle_roll',anchor)
        for j,name in enumerate(names):
            A=T[name]; R[k,j]=A[:3,:3]; pos[k,j]=A[:3,:3]@model.links[name][1]+A[:3,3]
        for j,side in enumerate(('r','l')):
            feet[k,j]=T[side+'_ankle_roll'][:3,3]; foot_R[k,j]=T[side+'_ankle_roll'][:3,:3]
    return names,pos,R,feet,foot_R


def margin(points,poly):
    eq=ConvexHull(poly).equations
    return np.min(-(points@eq[:,:2].T+eq[:,2])/np.linalg.norm(eq[:,:2],axis=1),axis=1)


def main():
    p=argparse.ArgumentParser(description=__doc__); root=Path(__file__).resolve().parents[2]
    p.add_argument('trajectory',type=Path); p.add_argument('--diagnostics',type=Path)
    p.add_argument('--urdf',type=Path,default=root/'simulation/surenaV_description/urdf/surenaV.urdf')
    p.add_argument('--config',type=Path,default=root/'gait_planner/config/surenav_config.json')
    p.add_argument('--support',choices=['right','left'],required=True); p.add_argument('--ankle-height',type=float,default=.06)
    p.add_argument('--margin',type=float,default=.015); p.add_argument('--scales',type=float,nargs='+',default=[1,1.25,1.5,2,3,4])
    p.add_argument('--out',type=Path,default=Path('dynamics_output')); a=p.parse_args()
    if not np.isfinite([a.ankle_height,a.margin,*a.scales]).all() or min(a.scales)<=0 or a.ankle_height<=0 or a.margin<0: p.error('Invalid parameters')
    t,q,ssp,old=read_inputs(a.trajectory,a.diagnostics or a.trajectory.with_name('balance_diagnostics.csv'))
    model=WholeBodyModel(a.urdf); I,issues,limits=inertias(a.urdf); side=a.support[0]
    names,r,R,feet,foot_R=world_kinematics(model,q,side,a.ankle_height)
    m=np.array([model.links[n][0] for n in names]); mass=m.sum(); dt=t[1]-t[0]
    grad=lambda x: np.gradient(x,dt,axis=0,edge_order=2)
    c=np.einsum('j,tjk->tk',m,r)/mass; mismatch=np.max(np.linalg.norm(c-old,axis=1))
    if not np.isfinite(old).all() or mismatch>1e-5: raise ValueError('Reconstructed CoM differs from diagnostics by %.6g m: check support, height, or input files'%mismatch)
    si=0 if side=='r' else 1; wi=1-si
    dsp_error=np.max(np.linalg.norm(feet[~ssp,wi]-feet[0,wi],axis=1)); dsp_rot=np.max(np.linalg.norm(foot_R[~ssp,wi]-foot_R[0,wi],axis=(1,2)))
    if dsp_error>1e-5 or dsp_rot>1e-5: raise ValueError('Nominal DSP foot pose is not fixed')
    cd=grad(c); cdd=grad(cd); v=grad(r)
    skew=grad(R)@np.swapaxes(R,-1,-2); skew=(skew-np.swapaxes(skew,-1,-2))/2
    omega=np.stack([skew[...,2,1],skew[...,0,2],skew[...,1,0]],axis=-1)
    Iw=R@np.array([I[n] for n in names])[None]@np.swapaxes(R,-1,-2)
    H_orb=np.sum(np.cross(r-c[:,None,:],m[None,:,None]*(v-cd[:,None,:])),axis=1)
    H_spin=np.sum(np.einsum('tlij,tlj->tli',Iw,omega),axis=1)
    H=H_orb+H_spin; Hd=grad(H); Hdo=grad(H_orb)
    cfg=json.loads(a.config.read_text()); front,back,half=[float(cfg[k]) for k in ('sole_x_front','sole_x_back','sole_y')]
    if min(front,back,half)<=0: raise ValueError('Invalid sole dimensions')
    polygons=[f[:2]+np.array([[-back,-half],[front,-half],[front,half],[-back,half]]) for f in feet[0]]
    def active(z): return np.where(ssp,margin(z,polygons[si]),margin(z,np.concatenate(polygons)))
    qd=np.maximum(np.max(abs(grad(q)),axis=0),np.max(abs(np.diff(q,axis=0)/dt),axis=0)); ratio=np.max(qd/limits)
    def evaluate(s):
        acc=cdd*s*s; Fz=mass*(9.81+acc[:,2]); Fxy=mass*acc[:,:2]
        if np.min(Fz)<=0: return None
        zp=c[:,:2]-c[:,2,None]*Fxy/Fz[:,None]
        corr=lambda h: np.column_stack((-h[:,1],h[:,0]))*s*s/Fz[:,None]
        z=zp+corr(Hd); zo=zp+corr(Hdo)
        return Fz,zp,z,zo,active(z),active(zp),active(zo),np.linalg.norm(Fxy,axis=1)/Fz
    baseline=evaluate(1.)
    if baseline is None: raise ValueError('Nonpositive modeled normal force at original speed')
    Fz,zp,z,zo,mar,mp,mo,mu=baseline
    a.out.mkdir(parents=True,exist_ok=True)
    header=['time','ssp','com_x','com_y','com_z','H_x','H_y','H_z','Hdot_x','Hdot_y','Hdot_z','Fz','zmp_approx_x','zmp_approx_y','zmp_raw_inertia_x','zmp_raw_inertia_y','zmp_orbital_x','zmp_orbital_y','margin_raw','margin_approx','margin_orbital','net_friction_ratio']
    np.savetxt(a.out/'dynamic_diagnostics.csv',np.column_stack([t,ssp,c,H,Hd,Fz,zp,z,zo,mar,mp,mo,mu]),delimiter=',',header=','.join(header),comments='')
    print('Mass [kg]:',mass,'CoM reconstruction max error [m]:',mismatch)
    print('Nonphysical or degenerate inertia tensors:',len(issues), '/', len(names)); print(', '.join(issues))
    print('Baseline max |ZMP correction| [mm]:',1000*np.max(np.linalg.norm(z-zp,axis=1)))
    print('Baseline min SSP raw-inertia ZMP margin [mm]:',1000*np.min(mar[ssp]))
    print('Scale | duration [s] | max velocity ratio | min raw margin [mm] | min orbital margin [mm] | screening')
    report=[]
    for s in sorted(set([1.,*a.scales])):
        result=evaluate(s); row={'speed_scale':s,'duration_s':float(t[-1]/s),'velocity_ratio':float(ratio*s)}
        if result is None: row.update(status='FAIL_NONPOSITIVE_FZ')
        else:
            f,p0,p1,p2,m1,m0,m2,fr=result
            passed=ratio*s<=1+1e-8 and min(m1)>=a.margin and min(m2)>=a.margin
            row.update(min_raw_margin_m=float(min(m1)),min_orbital_margin_m=float(min(m2)),min_normal_force_N=float(min(f)),max_net_friction_ratio=float(max(fr)),status='PROVISIONAL_PASS' if passed else 'FAIL')
        report.append(row); print(f'{s:g} | {row["duration_s"]:.3f} | {ratio*s:.3f} | {1000*row.get("min_raw_margin_m",float("nan")):.3f} | {1000*row.get("min_orbital_margin_m",float("nan")):.3f} | {row["status"]}')
    (a.out/'summary.json').write_text(json.dumps({'support':a.support,'mass_kg':mass,'invalid_or_degenerate_inertias':issues,'com_reconstruction_error_m':float(mismatch),'baseline_max_zmp_correction_m':float(np.max(np.linalg.norm(z-zp,axis=1))),'screening':report,'notes':'Nominal rigid contacts and sole geometry; raw URDF inertia not corrected. Orbital-only comparison is not a bound. No torque, friction/contact distribution, collision or actual dynamics validation. No commands published.'},indent=2))
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig,ax=plt.subplots(4,1,figsize=(10,10),sharex=True)
        for j in range(2):
            ax[j].plot(t,zp[:,j],label='Approximate'); ax[j].plot(t,z[:,j],'--',label='Raw inertia'); ax[j].plot(t,zo[:,j],':',label='Orbital only'); ax[j].set_ylabel('ZMP '+'xy'[j]+' [m]'); ax[j].legend()
        ax[2].plot(t,Hd); ax[2].set_ylabel('H dot [Nm]'); ax[2].legend(['x','y','z'])
        ax[3].plot(t,mp,label='Approximate'); ax[3].plot(t,mar,'--',label='Raw inertia'); ax[3].plot(t,mo,':',label='Orbital only'); ax[3].axhline(a.margin,color='gray',ls='--'); ax[3].set_ylabel('Nominal margin [m]'); ax[3].set_xlabel('Time [s]'); ax[3].legend()
        for x in ax: x.grid(alpha=.3); x.fill_between(t,0,1,where=ssp,transform=x.get_xaxis_transform(),alpha=.07)
        fig.tight_layout(); fig.savefig(a.out/'dynamic_analysis.png',dpi=140); plt.close(fig)
    except ImportError: pass
    print('Provisional screening only; no torque/contact/collision validation. No commands published.')

if __name__=='__main__': main()
