"""Loaded-crate diagnostic. Default only evaluates poses; --mode rim also tests lift and withdrawal.
Run from the deployed leisaac root. Keep crate_feedback.py, geometry_replay.py and rim_waypoints.csv nearby.
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import math
import os
import sys

import numpy as np
from geometry_replay import JOINTS, PAD, fk, load_arm, move
from crate_feedback import mounted_fk, box_target, solve_pose, describe_pose, rank_docks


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
    with Path(__file__).with_name('rim_waypoints.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    pick = [r for r in rows if r['stage'].startswith('pick') or r['stage']=='lift']
    if not pick or any(r['mesh_hits'] for r in pick if r['stage'].startswith('pick')):
        raise RuntimeError('Invalid approach pose file.')
    ch = ChassisController(env)
    dt = float(env.step_dt if getattr(env,'_physics_handles_decimation',False) else env.physics_dt)
    sides = ('L','R')
    arms = [env.scene[n] for n in ('left_arm','right_arm')]
    indices, bodies, bases, chains = [], [], [], []
    for arm in arms:
        names = list(arm.data.joint_names)
        if set(names)!=set(JOINTS):
            raise RuntimeError(f'Unexpected arm joints: {names}')
        indices.append([names.index(n) for n in JOINTS])
        bodies.append(list(arm.data.body_names).index('gripper'))
        bases.append(list(arm.data.body_names).index('base'))
        asset = Path(arm.cfg.spawn.usd_path)
        if not asset.is_absolute():
            asset = root / asset
        frames, _ = load_arm(asset, meshes=False)
        chains.append(frames)
    underbar_targets = {}
    if args.strategy == 'underbar':
        # Legacy hypothesis from historical commanded angles, NOT a measured contact.
        # Retained only to reproduce the failed geometric candidate.
        historical_box = np.array([2.285,.85,.66])
        for i,side in enumerate(sides):
            q = np.array([6.,60.,-20.,-65.,90. if side=='L' else -90.])
            pose = fk(chains[i],q,side,(2.64,.85))[-1]
            underbar_targets[side] = (move(PAD,pose)-historical_box,pose[:3,:3])
        pick = []
        for stage,n in (('pick1',13),('pick2',13),('lift',11)):
            for u in np.linspace(0.,1.,n):
                row = {'stage':stage,'u':u}
                for side in sides:
                    q = [6.,60.,-20.,-65.,90. if side=='L' else -90.]
                    row.update({side+'_'+j:v for j,v in zip(JOINTS[:5],q)})
                pick.append(row)
    def mounts():
        result = []
        for arm, index in zip(arms, bases):
            pose = np.eye(4)
            pose[:3, :3] = xyz_rotation(read_first(arm.data.body_quat_w)[index])
            pose[:3, 3] = read_first(arm.data.body_pos_w)[index]
            result.append(pose)
        return result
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
    ch.set_pose(args.start_x,args.start_y,math.radians(args.start_yaw))  # independent diagnostic setup
    start_xy = np.array(ch.pose[:2])
    args.log_dir.mkdir(exist_ok=True,parents=True)
    stamp = f'{datetime.now():%Y%m%d_%H%M%S_%f}'
    report_path = args.log_dir / f'rim_{stamp}_diagnosis.json'
    report = {'mode': args.mode, 'strategy': args.strategy,
              'start_chassis': list(ch.pose), 'settling': [], 'stages': []}
    report['schema_version'] = 2
    report['requested_grasp_friction'] = getattr(args,'grasp_friction',2.)
    report['target_source'] = ('legacy_commanded_joint_angles_unvalidated_contact'
                               if args.strategy=='underbar' else 'rim_waypoints')
    report['tracking_hold'] = []
    def save_report():
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    for k in range(math.ceil(args.settle_seconds/dt)):
        step(np.zeros((2,6)))
        if k % max(1,round(.1/dt)) == 0:
            box, quat, _ = scene()
            report['settling'].append({'seconds': k*dt, 'box': box.tolist(), 'xyzw': quat.tolist()})
    b0,qu,initial = scene()
    yaw = math.atan2(xyz_rotation(qu)[1,0],xyz_rotation(qu)[0,0])
    report['initial'] = {'box': b0.tolist(), 'xyzw': qu.tolist(), 'yaw_deg': math.degrees(yaw)}
    save_report()
    print(f'DIAGNOSIS={report_path}',flush=True)
    yaw_offset = math.atan2(math.sin(yaw-math.pi/2),math.cos(yaw-math.pi/2))
    if args.mode!='diagnose' and (not initial[-1] or initial[0]>3 or abs(yaw_offset)>math.radians(5)):
        raise RuntimeError(f'Loaded start invalid: center={b0} tilt={initial[0]:.2f} yaw={math.degrees(yaw):.2f} inside={initial[-1]}')
    if args.mode!='diagnose' and np.any(abs(b0-np.array([2.285,.85,.66]))>[.012,.012,.018]):
        raise RuntimeError(f'Start is outside the checked pose neighborhood: {b0}')
    observed = actual()
    mount_poses = mounts()
    limits = np.array([np.rad2deg(read_first(a.data.soft_joint_pos_limits)[order])
                       for a,order in zip(arms,indices)])
    low,high = limits[:,:,0],limits[:,:,1]
    predicted = np.array([move(PAD,mounted_fk(f,v[:5],m))
                          for f,v,m in zip(chains,observed,mount_poses)])
    report['arm_mounts'] = [m.tolist() for m in mount_poses]
    report['joint_limits_deg'] = limits.tolist()
    report['initial_frame_error_mm'] = ((predicted-refs())*1000).tolist()
    report['arm_assets'] = [str(a.cfg.spawn.usd_path) for a in arms]
    base_clearance = None
    if 'body_collider' in env.scene.keys():
        collider = env.scene['body_collider']
        half = np.array(collider.cfg.spawn.size) / 2
        rotation = xyz_rotation(read_first(collider.data.root_quat_w))
        west = read_first(collider.data.root_pos_w)[0] - np.abs(rotation[0]) @ half
        base_clearance = float(west - getattr(args,'rack_front_x',2.47))
    report['base_front_clearance_m'] = base_clearance
    report['rack_front_x_assumed_m'] = getattr(args,'rack_front_x',2.47)
    save_report()
    if np.max(np.linalg.norm(predicted-refs(),axis=1))>.003:
        raise RuntimeError('USD chain and measured gripper frame differ by more than 3 mm; verify asset, joint order and XYZW.')
    nominal = observed.copy(); bias=np.zeros((2,5)); clock=0; phase='start'
    baseline=None
    def tick(goal,jaws,mode,velocity=0.):
        nonlocal nominal,bias,clock
        measured=actual()
        # Bounded integral tracking compensation. Its cause may include gravity or contact.
        nominal[:,:5]=goal
        nominal[:,5]=jaws
        bias=np.clip(bias+np.clip(goal-measured[:,:5],-4,4)*dt*1.8,-6,6)
        command=nominal.copy();command[:,:5]+=bias
        if velocity:
            chassis_yaw = ch.pose[2]
            ch.step(velocity*math.cos(chassis_yaw),-velocity*math.sin(chassis_yaw),0.,dt)
        step(np.clip(command,low,high));clock+=1
        b,q,(tilt,zmin,goods,inside)=scene()
        travel = np.array(ch.pose[:2]) - start_xy
        dx=travel[0]
        slip=(float(np.linalg.norm((b[:2]-baseline[:2])-travel)) if baseline is not None else 0.)
        if clock%5==0:
            writer.writerow([round(clock*dt,4),phase,*ch.pose,*b,*q,tilt,zmin,slip,*goods.ravel(),*actual()[:,5],inside])
        if not np.isfinite(np.r_[b,q,goods.ravel(),tilt,zmin]).all() or not inside or tilt>5:
            raise RuntimeError(f'{phase}: tilt={tilt:.1f} deg, goods-center gate={inside}, zmin={zmin:.4f}')
        if mode=='approach':
            if np.linalg.norm(b[:2]-b0[:2])>.006 or abs(b[2]-b0[2])>.006:
                raise RuntimeError(f'{phase}: box shifted before pickup; delta={b-b0}')
        if mode in ('lift','carry') and (np.linalg.norm((b[:2]-b0[:2])-travel)>.010 or b[2]-b0[2]>.04):
            raise RuntimeError(f'{phase}: unintended displacement / launch; box={b}, chassis dx={dx:.4f}')
        if mode=='carry' and (slip>.010 or zmin<.586 or not -.001<=dx<=args.withdraw_cm/100+.002):
            raise RuntimeError(f'{phase}: slip={slip:.4f}, min bottom z={zmin:.4f}, signed dx={dx:.4f}')
    def goal_for(row):
        goals, refs_out = [], []
        for i,side in enumerate(sides):
            target, orientation = target_for(row,side)
            seed = np.array([float(row[side+'_'+j]) for j in JOINTS[:5]])
            goal = solve_pose(chains[i],mount_poses[i],target,orientation,
                              [seed,actual()[i,:5]],low[i,:5],high[i,:5])
            goals.append(goal)
            refs_out.append(target)
        return np.array(goals),np.array(refs_out)
    def target_for(row,side):
        if args.strategy == 'rim':
            return box_target(row,b0,xyz_rotation(qu),side)
        offset, orientation = underbar_targets[side]
        relative = xyz_rotation(qu) @ np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
        target = b0 + relative @ offset
        u = float(row['u'])
        # Retreat first to an east-side staging point, enter below the bar, then lift vertically.
        if row['stage']=='pick1':
            target += [.08*(1-u),0.,-.015]
        elif row['stage']=='pick2':
            target[2] -= .015*(1-u)
        elif row['stage']=='lift':
            target[2] += .020*u
        return target,relative @ orientation
    def diagnose(row,goal,target,store_entry=True):
        measured, observed_refs = actual(), refs()
        entry = {'stage': row['stage'], 'u': float(row['u']), 'sim_s': clock*dt, 'arms': {}}
        for i,side in enumerate(sides):
            _, orientation = target_for(row,side)
            data = describe_pose(chains[i],mounts()[i],goal[i],measured[i,:5],
                                 target[i],orientation,low[i,:5],high[i,:5])
            data['observed_error_mm'] = ((observed_refs[i]-target[i])*1000).tolist()
            data['frame_error_mm'] = ((observed_refs[i]-data['predicted_actual_xyz'])*1000).tolist()
            data['bias_deg'] = bias[i].tolist()
            data['command_deg'] = np.clip(goal[i]+bias[i],low[i,:5],high[i,:5]).tolist()
            data['command_minus_measured_deg'] = (np.array(data['command_deg'])-measured[i,:5]).tolist()
            data['bias_at_limit'] = (np.abs(bias[i])>=5.999).tolist()
            data['radial_error_mm'] = float((observed_refs[i]-target[i]) @ xyz_rotation(qu)[:,0]
                                             * (-1 if side=='L' else 1) * 1000)
            for field in ('applied_torque','computed_torque','joint_effort_limits','joint_stiffness',
                          'joint_damping','joint_vel'):
                values = getattr(arms[i].data,field,None)
                if values is not None:
                    data[field] = read_first(values)[indices[i]].tolist()
            entry['arms'][side] = data
        if store_entry:
            report['stages'].append(entry)
            save_report()
        return entry
    if args.mode == 'diagnose':
        endpoints = [r for r in pick if r['stage'].startswith('pick') and float(r['u'])==1]
        for row in endpoints:
            goal,target = goal_for(row)
            data = diagnose(row,goal,target)
            print(row['stage'], {s: data['arms'][s]['ik_error_mm'] for s in sides},flush=True)
        if args.dock_search:
            report['dock_candidates'] = rank_docks(chains,mount_poses,b0,xyz_rotation(qu),
                                                   endpoints,low,high,target_for,
                                                   observed,base_clearance)
            save_report()
            print('DOCK_CANDIDATES_ONLY: IK ranking, collision and contact remain to be checked.',flush=True)
        print('DIAGNOSIS_ONLY: target reachability evaluated; no approach or lifting commanded.',flush=True)
        return
    def ramp(goal,jaws,seconds,mode):
        old=nominal.copy()
        n=max(2,math.ceil(seconds/dt))
        for k in range(1,n+1):
            u=k/n; f=u*u*(3-2*u)
            tick(old[:,:5]+(goal-old[:,:5])*f,old[:,5]+(jaws-old[:,5])*f,mode)
    args.log_dir.mkdir(exist_ok=True,parents=True)
    logfile=args.log_dir/f'rim_{stamp}.csv'
    print(f'TRACE={logfile} physics_dt={float(env.physics_dt):.6f} tick_dt={dt:.6f}',flush=True)
    with logfile.open('x',encoding='utf-8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('sim_s phase chassis_x chassis_y yaw box_x box_y box_z qx qy qz qw tilt_deg bottom_z slip_m banana_lx banana_ly banana_lz egg_lx egg_ly egg_lz left_jaw_deg right_jaw_deg centers_inside'.split())
        for i,row in enumerate(r for r in pick if r['stage'].startswith('pick')):
            phase=row['stage']; goal,target=goal_for(row)
            predicted_error = [np.linalg.norm(move(PAD,mounted_fk(frames,g,mount))-t)
                               for frames,g,mount,t in zip(chains,goal,mount_poses,target)]
            if max(predicted_error)>.003:
                diagnose(row,goal,target)
                raise RuntimeError(f'{phase}: IK residual exceeds 3 mm; inspect model before moving.')
            ramp(goal,np.array([24.,24.]),2.5 if i==0 else .18,'approach')
            if float(row['u'])==1.:
                hold_steps = math.ceil(getattr(args,'tracking_hold_seconds',.8)/dt)
                for hold_step in range(hold_steps):
                    tick(goal,[24.,24.],'approach')
                    if hold_step % max(1,round(.1/dt))==0 or hold_step==hold_steps-1:
                        sample = diagnose(row,goal,target,store_entry=False)
                        report['tracking_hold'].append(sample)
                        save_report()
                err=refs()-target
                diagnose(row,goal,target)
                print(phase,'gripper error mm',np.round(err*1000,1).tolist(),flush=True)
                if np.max(np.linalg.norm(err,axis=1))>(.002 if phase=='pick3' else .005):
                    raise RuntimeError(f'{phase}: tracking window missed; correct docking / gravity compensation.')
                if phase=='pick3':
                    north_end=xyz_rotation(qu)[:2,0]
                    radial=(err[:,:2]@north_end)*np.array([-1.,1.])
                    if np.max(np.abs(radial))>.0005:
                        raise RuntimeError(f'{phase}: radial errors in mm={np.round(1000*radial,2)}; positive means outward. Re-register the box before closing.')
        if args.mode == 'approach':
            print('APPROACH_DONE: jaws stayed open; inspect diagnosis before testing contact.',flush=True)
            return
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
            if abs(ch.pose[0]-start_xy[0]-dist)>.002:
                raise RuntimeError(f'Incorrect signed chassis travel: {ch.pose[0]-start_xy[0]:.5f} m')
            phase='withdraw_hold'
            for _ in range(math.ceil(1/dt)):tick(goal,g,'carry')
        last_box=scene()[0]
        print(f'GATE_PASS lift={baseline[2]-b0[2]:.4f}m signed_chassis_dx={ch.pose[0]-start_xy[0]:.4f}m signed_box_dx={last_box[0]-baseline[0]:.4f}m; inspect fruit and contact trace.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--withdraw-cm',type=int,choices=(0,5,15,35),default=5)
    p.add_argument('--log-dir',type=Path,default=Path('logs/rim_probe'))
    p.add_argument('--mode',choices=('diagnose','approach','rim'),default='diagnose')
    p.add_argument('--strategy',choices=('rim','underbar'),default='rim')
    p.add_argument('--start-x',type=float,default=2.70)
    p.add_argument('--start-y',type=float,default=.85)
    p.add_argument('--start-yaw',type=float,default=180.)
    p.add_argument('--settle-seconds',type=float,default=5.)
    p.add_argument('--dock-search',action='store_true',help='In diagnose mode rank nine nearby positions without moving there.')
    p.add_argument('--tracking-hold-seconds',type=float,default=.8,
                   help='Fixed-target observation duration per stage, .8 to 3 seconds.')
    p.add_argument('--grasp-friction',type=float,default=2.,
                   help='Confirmed platform friction; explicit override required to change it.')
    p.add_argument('--rack-front-x',type=float,default=2.47,
                   help='Pickup rack east face for a partial chassis clearance screen.')
    args=p.parse_args();root=args.root.resolve()
    if args.strategy=='underbar' and args.mode!='diagnose':
        p.error('Underbar transfer currently supports diagnose only; its new approach has no collision validation.')
    if not (.8<=args.tracking_hold_seconds<=3 and 0<=args.grasp_friction<=5
            and np.isfinite(args.rack_front_x)):
        p.error('Use a finite .8..3 second tracking hold, friction 0..5, and a finite rack front.')
    if not np.isfinite([args.start_x,args.start_y,args.start_yaw,args.settle_seconds]).all():
        p.error('Pose and settling duration must be finite.')
    if args.settle_seconds<1 or args.settle_seconds>15:
        p.error('Use 1 to 15 seconds of settling.')
    if not (2.70<=args.start_x<=2.75 and .81<=args.start_y<=.89 and 178<=args.start_yaw<=182):
        p.error('Probe docking neighborhood is x=2.70..2.75, y=0.81..0.89, yaw=178..182.')
    os.environ['LEISAAC_CRATE_LOADED']='1'
    os.environ['LEISAAC_GRASP_FRICTION']=str(args.grasp_friction)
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

