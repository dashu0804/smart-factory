"""Single loaded-crate Isaac diagnostic: engage both rims, lift, then withdraw up to 35 cm.
Run from the deployed leisaac root. Keep geometry_replay.py and rim_waypoints.csv next to this file.
"""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import math
import os
import sys

import numpy as np
from geometry_replay import JOINTS, PAD, fk, load_arm, move


def xyz_rotation(q):
    x, y, z, w = q / np.linalg.norm(q)  # Isaac Lab 3.x XYZW
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def read_first(a):
    a = a.torch if hasattr(a, 'torch') else a
    return a[0].detach().cpu().numpy().astype(float)


def metrics(box, quat, fruits):
    rot = xyz_rotation(quat)
    tilt = np.rad2deg(np.arccos(np.clip(rot[2,2], -1, 1)))
    corner_z = box[2] - .15*abs(rot[2,0]) - .10*abs(rot[2,1]) - .08*rot[2,2]
    loc = (fruits-box) @ rot
    inside = np.all(abs(loc[:,:2]) < [.142,.092]) and np.all((loc[:,2]>-.081)&(loc[:,2]<.095))
    return tilt, corner_z, loc, bool(inside)


def run(args, root, env):
    import torch
    from leisaac.utils.chassis import ChassisController
    frames, _ = load_arm(root/'assets/robots/so101_follower.usd', meshes=False)
    with Path(__file__).with_name('rim_waypoints.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    pick = [r for r in rows if r['stage'].startswith('pick') or r['stage']=='lift']
    if not pick or any(r['mesh_hits'] for r in pick if r['stage'].startswith('pick')):
        raise RuntimeError('Invalid approach pose file.')
    ch = ChassisController(env)
    dt = float(env.step_dt if getattr(env,'_physics_handles_decimation',False) else env.physics_dt)
    sides = ('L','R')
    arms = [env.scene[n] for n in ('left_arm','right_arm')]
    indices, bodies = [], []
    for arm in arms:
        names = list(arm.data.joint_names)
        if set(names)!=set(JOINTS):
            raise RuntimeError(f'Unexpected arm joints: {names}')
        indices.append([names.index(n) for n in JOINTS])
        bodies.append(list(arm.data.body_names).index('gripper'))
    def actual():
        return np.array([np.rad2deg(read_first(arm.data.joint_pos)[order]) for arm,order in zip(arms,indices)])
    def refs():
        return np.array([read_first(a.data.body_pos_w)[i]+xyz_rotation(read_first(a.data.body_quat_w)[i])@PAD
                         for a,i in zip(arms,bodies)])
    def step(q):
        for arm,order,v in zip(arms,indices,q):
            ordered = np.empty(6); ordered[order] = np.deg2rad(v)
            arm.set_joint_position_target(torch.as_tensor(ordered[None],device=env.device,dtype=torch.float32))
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt=dt)
    def scene():
        crate = env.scene['crate'].data
        b = read_first(crate.root_pos_w); quat = read_first(crate.root_quat_w)
        f = np.array([read_first(env.scene[n].data.root_pos_w) for n in ('banana','eggplant')])
        return b,quat,metrics(b,quat,f)
    env.reset()
    ch.set_pose(2.70,.85,math.pi)  # isolated experiment reset; no object pose writes during manipulation
    for _ in range(math.ceil(1.5/dt)):
        step(np.zeros((2,6)))
    b0,qu,initial = scene()
    yaw = math.atan2(xyz_rotation(qu)[1,0],xyz_rotation(qu)[0,0])
    if not initial[-1] or initial[0]>3 or abs(yaw-math.pi/2)>math.radians(1.5):
        raise RuntimeError(f'Loaded start invalid: center={b0} tilt={initial[0]:.2f} yaw={math.degrees(yaw):.2f} inside={initial[-1]}')
    if np.any(abs(b0-np.array([2.285,.85,.66]))>[.012,.012,.018]):
        raise RuntimeError(f'Start is outside the checked pose neighborhood: {b0}')
    observed = actual()
    predicted = np.array([move(PAD,fk(frames,v[:5],s,ch.pose[:2])[-1]) for v,s in zip(observed,sides)])
    if np.max(np.linalg.norm(predicted-refs(),axis=1))>.003:
        raise RuntimeError('USD chain and measured gripper frame differ by more than 3 mm; verify asset, joint order and XYZW.')
    nominal = observed.copy(); bias=np.zeros((2,5)); clock=0; phase='start'
    low=np.array([-110,-100,-100,-95,-160,-10]); high=np.array([110,100,90,95,160,100])
    baseline=None
    def tick(goal,jaws,mode,velocity=0.):
        nonlocal nominal,bias,clock
        measured=actual()
        # Bounded gravity compensation. Stop on scene drift; never integrate the jaw contact error.
        nominal[:,:5]=goal
        nominal[:,5]=jaws
        bias=np.clip(bias+np.clip(goal-measured[:,:5],-4,4)*dt*1.8,-6,6)
        command=nominal.copy();command[:,:5]+=bias
        if velocity: ch.step(-velocity,0.,0.,dt)
        step(np.clip(command,low,high));clock+=1
        b,q,(tilt,zmin,goods,inside)=scene()
        dx=ch.pose[0]-2.70
        slip=(float(np.linalg.norm((b[:2]-baseline[:2])-[dx,ch.pose[1]-.85])) if baseline is not None else 0.)
        if clock%5==0:
            writer.writerow([round(clock*dt,4),phase,*ch.pose,*b,*q,tilt,zmin,slip,*goods.ravel(),*actual()[:,5],inside])
        if not np.isfinite(np.r_[b,q,goods.ravel(),tilt,zmin]).all() or not inside or tilt>5:
            raise RuntimeError(f'{phase}: tilt={tilt:.1f} deg, goods-center gate={inside}, zmin={zmin:.4f}')
        if mode=='approach':
            if np.linalg.norm(b[:2]-b0[:2])>.006 or abs(b[2]-b0[2])>.006:
                raise RuntimeError(f'{phase}: box shifted before pickup; delta={b-b0}')
            if np.linalg.norm(goods-initial[2],axis=1).max()>.008:
                raise RuntimeError(f'{phase}: cargo moved over 8 mm relative to the box before pickup.')
        if mode in ('lift','carry') and (np.linalg.norm((b[:2]-b0[:2])-[dx,ch.pose[1]-.85])>.010 or b[2]-b0[2]>.04):
            raise RuntimeError(f'{phase}: unintended displacement / launch; box={b}, chassis dx={dx:.4f}')
        if mode=='carry' and (slip>.010 or zmin<.586 or not -.001<=dx<=args.withdraw_cm/100+.002):
            raise RuntimeError(f'{phase}: slip={slip:.4f}, min bottom z={zmin:.4f}, signed dx={dx:.4f}')
    def goal_for(row):
        nominal_q=np.array([[float(row[s+'_'+j]) for j in JOINTS[:5]] for s in sides])
        ref=[]
        # Preserve the planned orientation while adjusting for the measured settled box pose.
        anchor=b0+[0.,0.,float(row['box_z'])-.66]
        for i,(side,sgn) in enumerate(zip(sides,[-1,1])):
            off=np.array([float(row['offset_x']),sgn*float(row['radial']),float(row['height'])])
            delta_yaw=yaw-math.pi/2
            c,s=math.cos(delta_yaw),math.sin(delta_yaw);off[:2]=[[c,-s],[s,c]]@off[:2]
            target=anchor+off;ref.append(target)
            v=nominal_q[i]
            def hand(w):
                m=fk(frames,w,side,ch.pose[:2])[-1]
                return np.r_[move(PAD,m),.08*m[:3,:3].ravel()]
            des=hand(v);des[:3]=target
            for _ in range(4):
                val=hand(v)
                jac=np.stack([(hand(v+k)-val)/.03 for k in np.eye(5)*.03],axis=1)
                d=np.linalg.solve(jac.T@jac+np.eye(5)*1e-7,jac.T@(des-val))
                v[:]=np.clip(v+np.clip(d,-2,2),low[:5]+1,high[:5]-1)
        return nominal_q,np.array(ref)
    def ramp(goal,jaws,seconds,mode):
        old=nominal.copy()
        n=max(2,math.ceil(seconds/dt))
        for k in range(1,n+1):
            u=k/n; f=u*u*(3-2*u)
            tick(old[:,:5]+(goal-old[:,:5])*f,old[:,5]+(jaws-old[:,5])*f,mode)
    args.log_dir.mkdir(exist_ok=True,parents=True)
    logfile=args.log_dir/f'rim_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
    print(f'TRACE={logfile} physics_dt={float(env.physics_dt):.6f} tick_dt={dt:.6f}',flush=True)
    with logfile.open('x',encoding='utf-8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('sim_s phase chassis_x chassis_y yaw box_x box_y box_z qx qy qz qw tilt_deg bottom_z slip_m banana_lx banana_ly banana_lz egg_lx egg_ly egg_lz left_jaw_deg right_jaw_deg centers_inside'.split())
        for i,row in enumerate(r for r in pick if r['stage'].startswith('pick')):
            phase=row['stage']; goal,target=goal_for(row)
            ramp(goal,np.array([24.,24.]),2.5 if i==0 else .18,'approach')
            if float(row['u'])==1.:
                for _ in range(math.ceil(.8/dt)):tick(goal,[24.,24.],'approach')
                err=refs()-target
                print(phase,'gripper error mm',np.round(err*1000,1).tolist(),flush=True)
                if np.max(np.linalg.norm(err,axis=1))>(.002 if phase=='pick3' else .005):
                    raise RuntimeError(f'{phase}: tracking window missed; correct docking / gravity compensation.')
                if phase=='pick3':
                    north_end=xyz_rotation(qu)[:2,0]
                    radial=(err[:,:2]@north_end)*np.array([-1.,1.])
                    if np.max(np.abs(radial))>.0005:
                        raise RuntimeError(f'{phase}: radial errors in mm={np.round(1000*radial,2)}; positive means outward. Re-register the box before closing.')
        phase='jaw_contact'
        g=np.array([24.,24.]);latched=np.zeros(2,dtype=bool);count=np.zeros(2,int)
        free_error=actual()[:,5]-g
        for _ in range(math.ceil(10/dt)):
            g[~latched]=np.maximum(g[~latched]-4*dt,-4)
            tick(goal,g,'approach');meas=actual()[:,5]
            blocked=(meas-g-free_error)>.9
            count=np.where(blocked,count+1,0)
            new=(~latched)&(count>=math.ceil(.25/dt))
            g[new]=np.clip(meas[new]-.6,-4,24);latched|=new
            if latched.all(): break
        if not latched.all():
            raise RuntimeError(f'Both sides did not latch: {latched} measured={actual()[:,5]}')
        print(phase,'measured angles',actual()[:,5].round(2).tolist(),flush=True)
        for row in (r for r in pick if r['stage']=='lift'):
            phase='lift';goal,target=goal_for(row);ramp(goal,g,.25,'lift')
        phase='static_hold'
        for _ in range(math.ceil(1/dt)):
            tick(goal,g,'lift')
            b,_,(tilt,zmin,_,_)=scene()
            if zmin<.586 or b[2]-b0[2]<.010:
                raise RuntimeError(f'Load did not clear shelf: bottom z={zmin:.4f}, lift={b[2]-b0[2]:.4f}')
        baseline=b.copy();dist=args.withdraw_cm/100; phase='withdraw'
        if dist:
            n=math.ceil(1.5*dist/(.01*dt));prev=0.
            for k in range(1,n+1):
                u=k/n;desired=dist*u*u*(3-2*u)
                tick(goal,g,'carry',(desired-prev)/dt);prev=desired
            if abs(ch.pose[0]-2.70-dist)>.002:
                raise RuntimeError(f'Incorrect signed chassis travel: {ch.pose[0]-2.70:.5f} m')
            phase='withdraw_hold'
            for _ in range(math.ceil(1/dt)):tick(goal,g,'carry')
        last_box=scene()[0]
        print(f'GATE_PASS lift={baseline[2]-b0[2]:.4f}m signed_chassis_dx={ch.pose[0]-2.70:.4f}m signed_box_dx={last_box[0]-baseline[0]:.4f}m; inspect fruit and contact trace.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--withdraw-cm',type=int,choices=(0,5,15,35),default=5)
    p.add_argument('--log-dir',type=Path,default=Path('logs/rim_probe'))
    args=p.parse_args();root=args.root.resolve()
    os.environ['LEISAAC_CRATE_LOADED']='1'
    os.environ['LEISAAC_GRASP_FRICTION']='3.0'
    os.environ['LEISAAC_RANDOMIZE_BANANA']='0'
    sys.path.insert(0,str(root/'source/leisaac'))
    from isaaclab.app import AppLauncher
    app=AppLauncher({'headless':True,'enable_cameras':True}).app
    env=None
    try:
        import gymnasium as gym
        import leisaac  # task registration
        from isaaclab_tasks.utils import parse_env_cfg
        from leisaac.utils.sim_modes import ensure_observations
        cfg=parse_env_cfg('LeIsaac-SmartFactory-v0',device='cuda:0',num_envs=1)
        cfg.use_teleop_device('bi-keyboard')
        ensure_observations(cfg)
        cfg.seed=0; cfg.recorders=None
        env=gym.make('LeIsaac-SmartFactory-v0',cfg=cfg).unwrapped
        run(args,root,env)
    finally:
        if env is not None: env.close()
        app.close()


if __name__=='__main__':
    main()

