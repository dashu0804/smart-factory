"""Build a fixed-chassis, lift-only trial from a verified static clamp candidate.
Sampled collision checking is a preflight screen, not a continuous/dynamic proof.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from geometry_replay import fk,move,load_arm,cuboids,rz,PAD,JOINTS,LIMITS
from crate_pinch_audit import fixed_pads
from crate_rim_clamp_model import collision_hits


def build(root,candidates,output):
    data=json.loads(candidates.read_text(encoding='utf-8'))
    asset=root/'assets/robots/so101_follower.usd'
    if hashlib.sha256(asset.read_bytes()).hexdigest()!=data['asset_sha256']:
        raise ValueError('Robot asset differs from contact model.')
    frames,meshes=load_arm(asset);pads=fixed_pads(meshes[5])
    scene=root/'assets/scenes/smart_factory';center=np.array([2.285,.85,.66]);rotation=rz(90)[:3,:3]
    crate={k:(center+rotation@c,abs(rotation)@h) for k,(c,h) in cuboids(scene/'storage_box.usda').items()}
    for sign in (-1,1):crate[f'HandleBarBounds{sign}']=(center+[0,sign*.167,.02],np.array([.05,.006,.006]))
    # Conservative cargo envelope prevents approach through the crate interior.
    crate['LoadedCrateEnvelope']=(center,np.array([.10,.15,.08]))
    rack={k:v for k,v in cuboids(scene/'smart_factory.usda').items() if k.startswith('Pickup')}
    ranked=sorted((r for r in data['candidates'] if r['clamp_gate']),
                  key=lambda r:(-r['robustness_screen_mm'],r['equilibrium']['max_jaw_normal_N']))
    failures=[]
    for candidate in ranked:
        trajectories={};fail=None;checks=0
        for side,sign in (('L',-1),('R',1)):
            pad=pads[candidate['pad']];arm=candidate['arms'][side]
            qcontact=np.array(arm['jaw_contact']['q']);position=move(pad['center'],fk(frames,qcontact,side,(2.70,.85))[5])
            def inverse(target,seed):
                def fun(q):
                    pose=fk(frames,q,side,(2.70,.85))[-1]
                    return np.r_[move(pad['center'],pose)-target,.04*(pose[:3,:3]@pad['normal']-[0,0,1.])]
                solved=least_squares(fun,seed,bounds=LIMITS,max_nfev=150)
                if np.linalg.norm(solved.fun[:3])>.0005 or np.linalg.norm(solved.fun[3:])>.0004:
                    raise ValueError('Approach/lift IK gate failed')
                return solved.x
            def check(q,stage,u,lift=0.,allowed=()):
                nonlocal checks
                obstacles={k:(c+np.array([0.,0.,lift]),h) for k,(c,h) in crate.items()};obstacles.update(rack)
                hits=collision_hits(frames,meshes,q,side,obstacles,allowed)
                checks+=1
                if hits:raise ValueError(stage+':'+','.join(hits))
                pose=fk(frames,q,side,(2.70,.85))[5]
                return {'stage':stage,'u':u,'q_deg':list(q),'offset':(move(PAD,pose)-center-[0,0,lift]).tolist(),
                        'rotation':pose[:3,:3].tolist(),'lift_m':lift}
            try:
                pre=position+[.06,sign*.05,.04]
                out=position+[0,sign*.03,0]
                qpre=inverse(pre,qcontact[:5]);waypoints=[]
                for u in np.linspace(0,1,51):
                    check([*(qpre*u),24.],'home_to_staging',float(u))
                waypoints.append(check([*qpre,24.],'pick1',1.))
                previous=pre;q=qpre
                for stage,end in (('pick2',out),('pick3',position)):
                    for u in np.linspace(0,1,17)[1:]:
                        q=inverse(previous+(end-previous)*u,q)
                        waypoints.append(check([*q,24.],stage,float(u)))
                    previous=end
                if np.max(abs(q-qcontact[:5]))>1.:
                    raise ValueError('Approach ended on a different IK branch; recompute contacts.')
                rim='RimXNeg' if side=='L' else 'RimXPos'
                allowed=(('gripper',rim),('jaw',rim))
                for jaw in np.linspace(24.,qcontact[5],31):
                    check([*q,jaw],'closure',0.,allowed=allowed)
                for u in np.linspace(0,1,11):
                    lift=.02*u;q=inverse(position+[0,0,.0002+lift],q)
                    waypoints.append(check([*q,qcontact[5]],'lift',float(u),lift,allowed))
                trajectories[side]=waypoints
            except ValueError as error:
                fail=side+' '+str(error);break
        if fail:
            failures.append({'x':candidate['x_offset_m'],'radial':candidate['radial_m'],'reason':fail})
            print('PATH_REJECT',fail,flush=True);continue
        plan={'strategy':'rim_clamp','scope':'fixed chassis; 20 mm lift; 3 second hold; return to shelf',
              'asset_sha256':data['asset_sha256'],'configuration_sha256':data['configuration_sha256'],
              'geometry_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (scene/'storage_box.usda',scene/'smart_factory.usda')},
              'repository_actuator_overrides':data['repository_actuator_overrides'],
              'mu':2.,'base':[2.70,.85,180.],'nominal_box':center.tolist(),'nominal_yaw_deg':90.,
              'candidate':candidate,'sampled_mesh_checks':checks,'prior_path_failures':failures,
              'physical_validation':'not_run','waypoints':[]}
        for i,left in enumerate(trajectories['L']):
            right=trajectories['R'][i]
            plan['waypoints'].append({'stage':left['stage'],'u':left['u'],'lift_m':left['lift_m'],
                                      'arms':{'L':left,'R':right}})
        output.write_text(json.dumps(plan,indent=2,allow_nan=False),encoding='utf-8')
        print('PLAN_READY',candidate['x_offset_m'],candidate['radial_m'],checks,flush=True)
        return
    output.write_text(json.dumps({'strategy':'rim_clamp','waypoints':[],
                                 'failure':'No sampled approach/lift path passed','path_failures':failures},indent=2),encoding='utf-8')
    raise RuntimeError('No candidate passed path screening; motion plan not produced.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--candidates',type=Path,default=Path('rim_clamp_candidates.json'))
    p.add_argument('--out',type=Path,default=Path('rim_clamp_plan.json'))
    a=p.parse_args();build(a.root,a.candidates,a.out)
