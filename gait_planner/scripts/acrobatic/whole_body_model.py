#!/usr/bin/env python3
"""Offline URDF FK and mass-weighted CoM for SURENA V; no ROS commands.
Joint arrays use gazebo_bridge.cpp order (radians), not JointState order.
Transforms map link-local coordinates into the chosen reference frame.
"""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

LEG = ('hip_yaw','hip_roll','hip_pitch','knee','ankle_pitch','ankle_roll')
BRIDGE_ORDER = tuple([s+'_'+j+'_joint' for s in ('r','l') for j in LEG]
    + [s+'_'+j+'_joint' for s in ('r','l') for j in ('arm_pitch','arm_roll','elbow_pitch','forearm_roll')]
    + ['head_'+j+'_joint' for j in ('roll','pitch','yaw')]
    + [s+'_'+j+'_joint' for s in ('r','l') for j in ('forearm_link','hand_roll','hand_pitch')])


def vec(s):
    a = np.array([float(x) for x in s.split()])
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError('Invalid xyz/rpy/axis: '+s)
    return a


def rot(axis, angle):
    x,y,z = axis
    K = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(angle)*K+(1-np.cos(angle))*(K@K)


def transform(R, p):
    T = np.eye(4); T[:3,:3] = R; T[:3,3] = p
    return T


def origin(element):
    e = element.find('origin')
    if e is None: return np.eye(4)
    r,p,y = vec(e.get('rpy','0 0 0'))
    R = rot([0,0,1],y) @ rot([0,1,0],p) @ rot([1,0,0],r)
    return transform(R,vec(e.get('xyz','0 0 0')))


def rigid_inverse(T):
    R=T[:3,:3]; return transform(R.T,-R.T@T[:3,3])


class WholeBodyModel:
    def __init__(self, urdf):
        root = ET.parse(str(urdf)).getroot()
        self.links = {}; self.joints = []; self.limits = {}; children=set()
        for l in root.findall('link'):
            name=l.attrib['name']; inertial=l.find('inertial')
            if inertial is None: raise ValueError('Missing inertial: '+name)
            m=float(inertial.find('mass').attrib['value'])
            if not np.isfinite(m) or m<0: raise ValueError('Invalid mass: '+name)
            self.links[name]=(m,origin(inertial)[:3,3])
        for j in root.findall('joint'):
            name=j.attrib['name']; kind=j.attrib['type']
            parent=j.find('parent').attrib['link']; child=j.find('child').attrib['link']
            if parent not in self.links or child not in self.links or child in children: raise ValueError('Invalid URDF tree')
            children.add(child)
            if kind not in ('fixed','revolute','continuous','prismatic'): raise ValueError('Unsupported joint: '+name)
            axis=np.zeros(3)
            if kind!='fixed':
                a=j.find('axis'); axis=vec(a.get('xyz','1 0 0') if a is not None else '1 0 0')
                n=np.linalg.norm(axis)
                if n<1e-12: raise ValueError('Zero axis: '+name)
                axis/=n
                lim=j.find('limit')
                self.limits[name]=(float(lim.get('lower','-inf')),float(lim.get('upper','inf'))) if lim is not None else (-np.inf,np.inf)
            self.joints.append((name,kind,parent,child,origin(j),axis))
        roots=set(self.links)-children
        if len(roots)!=1: raise ValueError('Expected single root')
        self.root=roots.pop(); self.mass=sum(m for m,_ in self.links.values())
        if self.mass<=0: raise ValueError('Invalid total mass')
        if set(self.limits)!=set(BRIDGE_ORDER): raise ValueError('URDF movable joints do not match SURENA V bridge')
        self.index={name:i for i,name in enumerate(BRIDGE_ORDER)}
        # Topologically order once.
        ordered=[]; pending=self.joints[:]; known={self.root}
        while pending:
            ready=[j for j in pending if j[2] in known]
            if not ready: raise ValueError('Disconnected/cyclic URDF tree')
            for j in ready: ordered.append(j); known.add(j[3]); pending.remove(j)
        self.joints=ordered

    def validate_q(self,q):
        q=np.asarray(q,dtype=float)
        if q.shape!=(29,) or not np.isfinite(q).all(): raise ValueError('Expected 29 finite joint angles')
        for name,i in self.index.items():
            lo,hi=self.limits[name]
            if not lo-1e-10<=q[i]<=hi+1e-10: raise ValueError('Joint limit: '+name)
        return q

    def from_named(self,positions):
        if set(positions)!=set(BRIDGE_ORDER): raise ValueError('Provide exactly all 29 named joints')
        return self.validate_q([positions[n] for n in BRIDGE_ORDER])

    def fk(self,q):
        q=self.validate_q(q); T={self.root:np.eye(4)}
        for name,kind,parent,child,O,a in self.joints:
            M=np.eye(4)
            if kind in ('revolute','continuous'): M[:3,:3]=rot(a,q[self.index[name]])
            elif kind=='prismatic': M[:3,3]=a*q[self.index[name]]
            T[child]=T[parent]@O@M
        return T

    def link_poses(self,q,reference='base_link',reference_pose=None):
        """reference_pose is desired world pose of reference link (4x4).
        Default identity gives coordinates in that link, not ground coordinates.
        A fixed support ankle can be enforced by keeping reference_pose constant.
        """
        T=self.fk(q)
        if reference not in T: raise ValueError('Unknown reference: '+reference)
        W=np.eye(4) if reference_pose is None else np.asarray(reference_pose,dtype=float)
        if W.shape!=(4,4) or not np.isfinite(W).all() or not np.allclose(W[3],[0,0,0,1]) or not np.allclose(W[:3,:3].T@W[:3,:3],np.eye(3)) or not np.isclose(np.linalg.det(W[:3,:3]),1): raise ValueError('Expected rigid reference pose')
        A=W@rigid_inverse(T[reference]); return {n:A@v for n,v in T.items()}

    def com(self,q,reference='base_link',reference_pose=None):
        T=self.link_poses(q,reference,reference_pose)
        return sum(m*(T[n][:3,:3]@c+T[n][:3,3]) for n,(m,c) in self.links.items())/self.mass

    def com_jacobian(self,q,reference='base_link',reference_pose=None,h=1e-6):
        """Numerical Jacobian, fixed chosen reference; one-sided at limits."""
        q=self.validate_q(q); J=np.zeros((3,29))
        for n,i in self.index.items():
            lo,hi=self.limits[n]; a=q.copy(); b=q.copy()
            a[i]=max(lo,q[i]-h); b[i]=min(hi,q[i]+h)
            if b[i]>a[i]: J[:,i]=(self.com(b,reference,reference_pose)-self.com(a,reference,reference_pose))/(b[i]-a[i])
        return J


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--urdf',type=Path,default=Path(__file__).resolve().parents[2]/'simulation/surenaV_description/urdf/surenaV.urdf')
    p.add_argument('--joints-json',type=Path,help='JSON dictionary of all 29 joint names to radians; default zero pose')
    args=p.parse_args(); model=WholeBodyModel(args.urdf)
    q=model.from_named(json.loads(args.joints_json.read_text())) if args.joints_json else np.zeros(29)
    print('Links:',len(model.links),'Movable joints:',len(model.index),'Total mass [kg]:',round(model.mass,6))
    for ref in ('base_link','r_ankle_roll','l_ankle_roll'):
        print('CoM in '+ref+' [m]:',np.round(model.com(q,ref),6))
    T=model.fk(q); print('Ankle separation in base [m]:',np.round(T['l_ankle_roll'][:3,3]-T['r_ankle_roll'][:3,3],6))
    print('Right hand fixed origin [m]:',next(j[4][:3,3] for j in model.joints if j[0]=='r_hand_link_joint'))
    print('Reference frames are link frames, NOT sole/ground frames. No motion published.')

if __name__=='__main__': main()
