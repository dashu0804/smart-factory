"""Asset-based screening of opposing fixed-finger pads. No robot commands.

Requires numpy, scipy and usd-core. Re-run against the deployed asset root.
Finite candidate search: not a proof that every grasp is impossible.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import sys
from itertools import product
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from geometry_replay import JOINTS, LINKS, LIMITS, load_arm, cuboids, fk, move, overlaps, rz


def fixed_pads(mesh):
    """Extract distal broad side planes, including the sloped outer face.
    Merge coplanar triangles before applying the distal/area filter.
    """
    mesh=np.asarray(mesh,dtype=float)
    normals=np.cross(mesh[:,1]-mesh[:,0],mesh[:,2]-mesh[:,0])
    lengths=np.linalg.norm(normals,axis=1)
    normals=normals/np.maximum(lengths[:,None],1e-20)
    distal=(mesh[:,:,2].min(1)<-.06)&(np.abs(normals[:,0])>.9)&(np.abs(normals[:,1])<.01)
    pads=[]
    used=np.zeros(len(mesh),dtype=bool)
    for index in np.argsort(-lengths):
        if not distal[index] or used[index]:continue
        n=normals[index];d=n@mesh[index,0]
        selected=(normals@n>.9999)&(np.max(np.abs(mesh@n-d),axis=1)<2e-6)
        used|=selected
        if lengths[selected].sum()*.5e6<20:continue
        points=mesh[selected].reshape(-1,3)
        lo,hi=points.min(0),points.max(0)
        normal=np.average(normals[selected],axis=0,weights=lengths[selected]);normal/=np.linalg.norm(normal)
        centroid=np.average(mesh[selected].mean(1),axis=0,weights=lengths[selected])
        pads.append({'normal':normal,'center':centroid,
                     'bounds':np.array([lo,hi]),'triangles':mesh[selected],
                     'area_mm2':float(lengths[selected].sum()*.5e6)})
    return pads


def joint_loads(frames,q,side,base,contact,force_on_box,masses,coms,arm_gravity,stiffness=35.):
    """Return actuator torques balancing box reaction and optional arm weight, in Nm.
    Analytic revolute Jacobian: axis cross (point - origin), per radian.
    """
    chain=fk(frames,q,side,base)
    axes=[(chain[i]@frames[i])[:3,2] for i in range(6)]
    origins=[(chain[i]@frames[i])[:3,3] for i in range(6)]
    contact_load=np.zeros(6);gravity=np.zeros(6)
    for j in range(5):  # Fixed finger belongs to gripper; jaw actuator is not upstream.
        contact_load[j]=np.cross(axes[j],contact-origins[j])@force_on_box
    if arm_gravity:
        for i in range(1,7):
            point=move(coms[i],chain[i])
            for j in range(i):
                gravity[j]+=np.cross(axes[j],point-origins[j])@np.array([0.,0.,masses[i]*9.81])
    return {'contact_Nm':contact_load.tolist(),'gravity_Nm':gravity.tolist(),
            'total_Nm':(contact_load+gravity).tolist(),
            'stiffness_Nm_per_rad':stiffness,
            'pd_static_error_deg':np.rad2deg((contact_load+gravity)/stiffness).tolist()}


def read_mass(asset):
    from pxr import Usd
    stage=Usd.Stage.Open(str(asset));root=str(stage.GetDefaultPrim().GetPath())
    masses=[];coms=[]
    for name in LINKS:
        prim=stage.GetPrimAtPath(root+'/'+name)
        mass=prim.GetAttribute('physics:mass').Get()
        com=prim.GetAttribute('physics:centerOfMass').Get()
        if mass is None or com is None or not np.isfinite([mass,*com]).all():
            raise ValueError('Missing finite authored mass/COM: '+name)
        masses.append(float(mass));coms.append(np.array(com))
    return masses,coms


def environment_inputs(root,repo):
    relative=Path('source/leisaac/leisaac')
    overlay=repo/'04_平台改动与工具/04_平台改动文件'/relative
    source=overlay if overlay.is_dir() else root/relative
    layout_path=source/'assets/scenes/smart_factory_layout.py'
    config_path=source/'tasks/smart_factory/smart_factory_env_cfg.py'
    if not layout_path.is_file() or not config_path.is_file():
        raise ValueError('Repository/deployed layout and environment config are required.')
    spec=importlib.util.spec_from_file_location('crate_audit_layout',layout_path)
    layout=importlib.util.module_from_spec(spec);sys.modules[spec.name]=layout;spec.loader.exec_module(layout)
    # FK helper currently implements this assembly; refuse silent use after config changes.
    if not (np.allclose(layout.LEFT_ARM_OFFSET_BODY,[.072,.1522,.53]) and
            np.allclose(layout.RIGHT_ARM_OFFSET_BODY,[.067,-.1891,.53]) and
            np.isclose(layout.ARM_REL_YAW_DEG,94.2) and
            np.allclose(layout.CRATE_SIZE,[.30,.20,.16])):
        raise ValueError('Assembly or crate dimensions changed; update the FK/target model first.')
    manifest={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (layout_path,config_path)}
    config_tree=ast.parse(config_path.read_text(encoding='utf-8-sig'))
    drives={}
    for field in ('effort_limit_sim','stiffness','damping','velocity_limit_sim'):
        values={float(node.value.value) for node in ast.walk(config_tree) if isinstance(node,ast.Assign)
                and isinstance(node.value,ast.Constant) and isinstance(node.value.value,(int,float))
                and any(isinstance(t,ast.Attribute) and isinstance(t.value,ast.Name)
                        and t.value.id=='act_cfg' and t.attr==field for t in node.targets)}
        if len(values)!=1:raise ValueError('Ambiguous repository actuator override: '+field)
        drives[field]=values.pop()
    return layout,manifest,drives


def search(root,output,repo=None,family='side',radials=None,tip_only=False):
    repo=repo or Path(__file__).resolve().parents[1]
    layout,config_manifest,drives=environment_inputs(root,repo)
    asset=root/'assets/robots/so101_follower.usd'
    scene=root/'assets/scenes/smart_factory'
    frames,meshes=load_arm(asset)
    pads=fixed_pads(meshes[5]);masses,coms=read_mass(asset)
    center=np.array([*layout.CRATE_XY,layout.TIER_HIGH_Z+layout.CRATE_SIZE[2]/2]);rotation=rz(90)[:3,:3]
    obstacles={k:(center+rotation@c,abs(rotation)@h)
               for k,(c,h) in cuboids(scene/'storage_box.usda').items()}
    obstacles.update({k:v for k,v in cuboids(scene/'smart_factory.usda').items()
                      if k.startswith('Pickup')})
    # Conservative bounds for bars; posts already come from authored box cuboids.
    for sign in (-1,1):
        obstacles[f'HandleBarBounds{sign}']=(center+[0.,sign*.167,.020],np.array([.05,.006,.006]))
    rows=[]
    heights=(.615,.64,.665,.69,.715) if family=='side' else (.7298,)
    offsets=(-.085,-.06,-.03,.004444444,.03,.06,.085)
    radial_values=radials or ([.1502] if family=='side' else [.156])
    if any(not np.isfinite(r) or r<.14 or r>.19 for r in radial_values):
        raise ValueError('Use finite candidate radii between 0.14 and 0.19 m.')
    pad_indices=([min((i for i,p in enumerate(pads) if p['normal'][0]>.99),key=lambda i:pads[i]['center'][2])]
                 if tip_only else range(len(pads)))
    if tip_only:offsets=(.02,.04,.06,.08)
    for pad_index,x,z,radial in product(pad_indices,offsets,heights,radial_values):
        entry={'family':family,'pad':pad_index,'radial_m':radial,'x_offset_m':x,'contact_z_m':z,'arms':{}}
        for side,sign in (('L',-1),('R',1)):
            pad=pads[pad_index]
            normal=np.array([0.,-sign,0.]) if family=='side' else np.array([0.,0.,1.])
            target=np.array([center[0]+x,center[1]+sign*radial,z])
            def residual(q):
                pose=fk(frames,q,side,(2.70,.85))[-1]
                return np.r_[move(pad['center'],pose)-target,.04*(pose[:3,:3]@pad['normal']-normal)]
            seeds=([6,36,-4,22,90*sign],[0,60,-20,-65,90*sign],
                   [0,20,-20,85,90*sign],[0,20,-20,85,-90*sign])
            solutions=[least_squares(residual,seed,bounds=LIMITS,max_nfev=100) for seed in seeds]
            alternatives=[]
            for solved,jaw in product(solutions,(0.,24.,100.)):
                q=solved.x;chain=fk(frames,[*q,jaw],side,(2.70,.85));pose=chain[5]
                point=move(pad['center'],pose)
                error=float(np.linalg.norm(point-target)*1000)
                angle=float(np.rad2deg(np.arccos(np.clip(normal@(pose[:3,:3]@pad['normal']),-1,1))))
                hits=[];gate=error<1. and angle<1.
                if gate:
                    for name,mesh,transform in zip(LINKS,meshes,chain):
                        world=move(mesh,transform);lo=world.min((0,1));hi=world.max((0,1))
                        for obs,(c,h) in obstacles.items():
                            if ((hi>=c-h)&(lo<=c+h)).all() and overlaps(world,c,h):
                                hits.append(name+'/'+obs)
                alternatives.append(((not gate,len(hits) if gate else 1000,error+angle),
                                     q,jaw,pose,point,error,angle,hits))
            _,q,jaw,pose,point,error,angle,hits=min(alternatives,key=lambda item:item[0])
            projected=move(pad['triangles'],pose).reshape(-1,3)
            # Span is only a projection of this planar mesh; no pressure/contact proof.
            span=float(np.ptp(projected[:,0])*1000)
            arm={'q_deg':[*q.tolist(),jaw],'position_error_mm':error,
                 'normal_error_deg':angle,'mesh_hits':hits,'mesh_checked':bool(error<1 and angle<1),'projected_span_mm':span,
                 'pose_gate':bool(error<1 and angle<1),'contact_world':point.tolist()}
            # A clearly labeled load case, not a solved contact distribution.
            force=np.array([0.,-sign*5. if family=='side' else 0.,3.177530461 if side=='L' else 3.885669539])
            arm['load_case_force_on_box_N']=force.tolist()
            for name,gravity_enabled in (('arm_gravity_off',False),('arm_gravity_on',True)):
                data=joint_loads(frames,[*q,jaw],side,(2.70,.85),point,force,masses,coms,
                                 gravity_enabled,drives['stiffness'])
                data['within_configured_effort_limit']=bool(np.max(np.abs(data['total_Nm']))<=drives['effort_limit_sim'])
                arm[name]=data
            entry['arms'][side]=arm
        entry['paired_pose_gate']=all(a['pose_gate'] for a in entry['arms'].values())
        entry['paired_mesh_gate']=entry['paired_pose_gate'] and all(not a['mesh_hits'] for a in entry['arms'].values())
        rows.append(entry)
    report={'asset':str(asset),'asset_sha256':hashlib.sha256(asset.read_bytes()).hexdigest(),
            'configuration_sha256':config_manifest,
            'repository_actuator_overrides':drives,
            'geometry_inputs_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in (scene/'storage_box.usda',scene/'smart_factory.usda')},
            'geometry_scope':'USD assets referenced by the repository configuration; compare hashes on deployment.',
            'mu':2.,'family':family,'base':[2.70,.85,180.],'crate_center':center.tolist(),'crate_yaw_deg':90.,
            'arm_masses_kg':dict(zip(LINKS,masses)),
            'pads':[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in p.items() if k!='triangles'} for p in pads],
            'candidate_pairs':len(rows),'paired_pose_pass':sum(r['paired_pose_gate'] for r in rows),
            'paired_mesh_pass':sum(r['paired_mesh_gate'] for r in rows),
            'search_definition':{'x_offsets_m':list(offsets),'contact_heights_m':list(heights),
                                 'radials_m':list(radial_values),'pad_indices':list(pad_indices),
                                 'ik_seeds_per_arm':4,'jaw_angles_deg':[0.,24.,100.],
                                 'position_gate_mm':1.,'normal_gate_deg':1.},
            'limitations':['Only selected fixed finger side pads, sampled poses, one base and three jaw angles.',
                           'No continuous path, self-collision, fruit collision, cooked PhysX geometry or dynamics validation.',
                           'Torques use a nominal load case (side: 5 N squeeze; rim: upward reaction); no pressure feasibility claim.'],
            'candidates':rows}
    output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('candidate_pairs','paired_pose_pass','paired_mesh_pass')},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--out',type=Path,default=Path('pinch_asset_audit.json'))
    parser.add_argument('--family',choices=('side','rim_under'),default='side')
    parser.add_argument('--radials',type=float,nargs='+')
    parser.add_argument('--tip-only',action='store_true',help='Refine the distal pad at x offsets +20/40/60/80 mm.')
    args=parser.parse_args();search(args.root,args.out,args.repo,args.family,args.radials,args.tip_only)
