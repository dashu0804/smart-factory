"""Finite-patch rim clamp equilibrium with USD-derived joint torque constraints.
No simulator commands. Contact points must come from actual mesh/plane intersections.
"""
import numpy as np
import argparse
import hashlib
import json
from pathlib import Path
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from geometry_replay import fk,move,load_arm,cuboids,overlaps,rz,LINKS
from crate_contact_solver import contact_rays
from crate_pinch_audit import joint_loads,fixed_pads,read_mass,environment_inputs


def clip_polygon(poly,axis,bound,greater):
    out=[]
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        da=(a[axis]-bound)*(1 if greater else -1);db=(b[axis]-bound)*(1 if greater else -1)
        if da>=0:out.append(a)
        if (da>=0)!=(db>=0):out.append(a+(b-a)*da/(da-db))
    return np.array(out)


def mesh_patches(mesh,lo,hi):
    near=mesh[((mesh.max(1)[:,:2]>=lo)&(mesh.min(1)[:,:2]<=hi)).all(1)]
    parts=[]
    for tri in near:
        poly=tri
        for axis in (0,1):
            if len(poly):poly=clip_polygon(poly,axis,lo[axis],True)
            if len(poly):poly=clip_polygon(poly,axis,hi[axis],False)
        if len(poly)>=3:parts.append(poly)
    return parts


def polygon_area(poly):
    return abs(np.sum(poly[:,0]*np.roll(poly[:,1],-1)-poly[:,1]*np.roll(poly[:,0],-1)))/2


def lowest_mesh_point(mesh,lo,hi):
    """Minimum height over an XY rectangle, vectorized triangle clipping vertices."""
    tri=mesh[((mesh.max(1)[:,:2]>=lo)&(mesh.min(1)[:,:2]<=hi)).all(1)]
    if not len(tri):return None
    points=[];verts=tri.reshape(-1,3)
    mask=((verts[:,:2]>=lo-1e-12)&(verts[:,:2]<=hi+1e-12)).all(1)
    points.append(verts[mask])
    a=tri.reshape(-1,3);b=np.roll(tri,-1,axis=1).reshape(-1,3)
    for axis in (0,1):
        for bound in (lo[axis],hi[axis]):
            delta=b[:,axis]-a[:,axis];valid=np.abs(delta)>1e-14
            u=np.zeros(len(a));u[valid]=(bound-a[valid,axis])/delta[valid]
            p=a+(b-a)*u[:,None]
            valid&=(u>=0)&(u<=1)&((p[:,:2]>=lo-1e-12)&(p[:,:2]<=hi+1e-12)).all(1)
            points.append(p[valid])
    ab=tri[:,1,:2]-tri[:,0,:2];ac=tri[:,2,:2]-tri[:,0,:2]
    cross=lambda x,y:x[...,0]*y[...,1]-x[...,1]*y[...,0]
    det=cross(ab,ac);valid=np.abs(det)>1e-16
    for x in (lo[0],hi[0]):
        for y in (lo[1],hi[1]):
            ap=np.array([x,y])-tri[:,0,:2];u=np.zeros(len(tri));v=u.copy()
            u[valid]=cross(ap,ac)[valid]/det[valid];v[valid]=cross(ab,ap)[valid]/det[valid]
            inside=valid&(u>=-1e-10)&(v>=-1e-10)&(u+v<=1+1e-10)
            z=tri[:,0,2]+u*(tri[:,1,2]-tri[:,0,2])+v*(tri[:,2,2]-tri[:,0,2])
            points.append(np.column_stack([np.full(inside.sum(),x),np.full(inside.sum(),y),z[inside]]))
    points=np.concatenate(points)
    return points[points[:,2].argmin()] if len(points) else None


def collision_hits(frames,meshes,q,side,obstacles,allowed=(),inflation=0.):
    hits=[]
    for name,mesh,pose in zip(LINKS,meshes,fk(frames,q,side,(2.70,.85))):
        world=move(mesh,pose);lo=world.min((0,1));hi=world.max((0,1))
        for key,(c,h) in obstacles.items():
            if (name,key) in allowed:continue
            h=h+inflation
            if ((hi>=c-h)&(lo<=c+h)).all() and overlaps(world,c,h):hits.append(name+'/'+key)
    return hits


def measure_clamp(frames,meshes,pads,row,obstacles):
    if not row['paired_mesh_gate']:return False
    for side,sign in (('L',-1),('R',1)):
        arm=row['arms'][side];q=np.array(arm['q_deg']);pose=fk(frames,q,side,(2.70,.85))[5]
        lo=np.array([2.285-.112,.85+sign*.156-.006]);hi=lo+[.224,.012]
        parts=mesh_patches(move(pads[row['pad']]['triangles'],pose),lo,hi)
        if not parts:return False
        points=np.concatenate(parts);area=sum(polygon_area(p) for p in parts)*1e6
        spans=np.ptp(points,axis=0)*1000
        if area<10 or spans[1]<2 or spans[0]<5:return False
        arm['support_vertices']=points[ConvexHull(points[:,:2]).vertices].tolist()
        arm['support_area_mm2']=area;arm['support_spans_mm']=spans.tolist()
        def lower_jaw_point(angle):
            q[5]=angle;pose=fk(frames,q,side,(2.70,.85))[6]
            return lowest_mesh_point(move(meshes[6],pose),lo,hi)
        previous=24.;contact=None
        for jaw in np.arange(24.,-10.01,-.5):
            point=lower_jaw_point(jaw)
            if point is not None and point[2]<=.74:
                if jaw==24:return False
                low,high=jaw,previous
                for _ in range(12):
                    mid=(low+high)/2;p=lower_jaw_point(mid)
                    if p is not None and p[2]<=.74:low=mid
                    else:high=mid
                point=lower_jaw_point(high);q[5]=high
                if point is None:return False
                contact={'jaw':float(high),'point':point.tolist(),'q':q.tolist()};break
            previous=jaw
        if contact is None:return False
        rim='RimXNeg' if side=='L' else 'RimXPos'
        allowed=(('jaw',rim),('gripper',rim))
        hits=collision_hits(frames,meshes,q,side,obstacles,allowed)
        arm['closure_mesh_hits']=hits
        if hits:return False
        clearance=0.
        for inflation in (.0005,.001,.002,.003,.004):
            if collision_hits(frames,meshes,q,side,obstacles,allowed,inflation):break
            clearance=inflation
        arm['noncontact_clearance_screen_mm']=clearance*1000
        arm['jaw_contact']=contact
    return True


def contact_torque_matrix(frames,q,side,point,link,base=(2.70,.85)):
    chain=fk(frames,q,side,base);matrix=np.zeros((6,3))
    for j in range(link):
        joint=chain[j]@frames[j]
        matrix[j]=np.cross(joint[:3,2],point-joint[:3,3])
    return matrix


def solve_clamp(frames,arms,masses,coms,stiffness=35.,effort=50.,mu=2.,friction_utilization=.7):
    """Minimize worst jaw preload; use all six equilibrium equations and both arms.
    Static commands are limited to +/-6 degrees offset and the authored joint range.
    """
    if not 0<friction_utilization<=1 or min(stiffness,effort,mu)<=0:
        raise ValueError('Positive capacities and friction utilization in (0,1] required.')
    design_mu=mu*friction_utilization
    contacts=[];q_arms={};gravity={};bounds={}
    low=np.array([-110.,-100.,-100.,-95.,-160.,-10.])
    high=np.array([110.,100.,90.,95.,160.,100.])
    for side in ('L','R'):
        arm=arms[side];q=np.array(arm['jaw_contact']['q']);q_arms[side]=q
        points=np.unique(np.round(np.asarray(arm['support_vertices']),8),axis=0)
        if len(points)<3:return {'feasible':False,'reason':'insufficient lower contact patch'}
        points=points[ConvexHull(points[:,:2]).vertices]
        points=points.mean(0)+.8*(points-points.mean(0));points[:,2]=.73
        for p in points:contacts.append((side,'lower',5,p,np.array([0,0,1.])))
        upper=np.array(arm['jaw_contact']['point']);upper[2]=.74
        contacts.append((side,'upper',6,upper,np.array([0,0,-1.])))
        gravity[side]=np.array(joint_loads(frames,q,side,(2.70,.85),np.zeros(3),np.zeros(3),masses,coms,True)['gravity_Nm'])
        bounds[side]=(np.minimum(effort,stiffness*np.deg2rad(np.minimum(6.,q-low))),
                      np.minimum(effort,stiffness*np.deg2rad(np.minimum(6.,high-q))))
    com=np.array([2.285+.004444444,.85+.015138889,.64])
    equality=[];torques={s:np.zeros((6,len(contacts)*4+1)) for s in ('L','R')}
    for i,(side,kind,link,point,normal) in enumerate(contacts):
        rays=contact_rays(normal,design_mu)
        equality.append(np.vstack([rays,np.cross(point-com,rays.T).T]))
        torques[side][:,4*i:4*i+4]=contact_torque_matrix(frames,q_arms[side],side,point,link)@rays
    A=np.column_stack([*equality,np.zeros(6)]);b=np.array([0,0,.72*9.81,0,0,0])
    upper=[];rhs=[]
    for side in ('L','R'):
        lower_limit,upper_limit=bounds[side]
        upper.extend(torques[side]);rhs.extend(upper_limit-gravity[side])
        upper.extend(-torques[side]);rhs.extend(lower_limit+gravity[side])
        row=np.zeros(A.shape[1]);row[-1]=-1
        for i,(hand,kind,*_) in enumerate(contacts):
            if hand==side and kind=='upper':row[4*i:4*i+4]=1
        upper.append(row);rhs.append(0.)
    objective=np.zeros(A.shape[1]);objective[-1]=1
    result=linprog(objective,A_ub=upper,b_ub=rhs,A_eq=A,b_eq=b,bounds=(0,None),method='highs')
    if result.status==2:return {'feasible':False,'reason':'contact/torque/command constraints infeasible'}
    if not result.success:raise RuntimeError(result.message)
    residual=float(np.max(np.abs(A@result.x-b)))
    if residual>1e-7 or np.max(np.array(upper)@result.x-rhs)>1e-7:raise RuntimeError('Residual check failed')
    report={'feasible':True,'mu':mu,'friction_utilization':friction_utilization,
            'patch_scale':.8,'max_jaw_normal_N':float(result.x[-1]),'equilibrium_residual':residual,'arms':{},'contacts':[]}
    for side in ('L','R'):
        torque=torques[side]@result.x+gravity[side]
        report['arms'][side]={'q_contact_deg':q_arms[side].tolist(),'torque_Nm':torque.tolist(),
                             'command_bias_deg':np.rad2deg(torque/stiffness).tolist()}
    for i,(side,kind,link,point,normal) in enumerate(contacts):
        force=contact_rays(normal,design_mu)@result.x[4*i:4*i+4]
        fn=force@normal
        if fn< -1e-8 or np.linalg.norm(force-fn*normal)>design_mu*fn+1e-7:
            raise RuntimeError('Friction cone check failed')
        report['contacts'].append({'side':side,'kind':kind,'point':point.tolist(),'force_N':force.tolist()})
    return report


def evaluate_candidates(root,candidates,output,repo=None):
    source=json.loads(candidates.read_text(encoding='utf-8'))
    asset=root/'assets/robots/so101_follower.usd';scene=root/'assets/scenes/smart_factory'
    if hashlib.sha256(asset.read_bytes()).hexdigest()!=source['asset_sha256']:
        raise ValueError('Robot asset changed since geometry search.')
    _,manifest,drives=environment_inputs(root,repo or Path(__file__).resolve().parents[1])
    frames,meshes=load_arm(asset);pads=fixed_pads(meshes[5]);masses,coms=read_mass(asset)
    center=np.array([2.285,.85,.66]);rotation=rz(90)[:3,:3]
    obstacles={k:(center+rotation@c,abs(rotation)@h) for k,(c,h) in cuboids(scene/'storage_box.usda').items()}
    obstacles.update({k:v for k,v in cuboids(scene/'smart_factory.usda').items() if k.startswith('Pickup')})
    for sign in (-1,1):obstacles[f'HandleBarBounds{sign}']=(center+[0,sign*.167,.02],np.array([.05,.006,.006]))
    result={'asset_sha256':source['asset_sha256'],'configuration_sha256':manifest,
            'repository_actuator_overrides':drives,'candidates':[],'selected':None,
            'limitations':'Nominal static mesh and quasi-static contact model; requires approach-path and Isaac validation.'}
    for row in source['candidates']:
        if not row['paired_mesh_gate']:continue
        if not measure_clamp(frames,meshes,pads,row,obstacles):
            row['clamp_gate']=False
        else:
            row['equilibrium']=solve_clamp(frames,row['arms'],masses,coms,drives['stiffness'],drives['effort_limit_sim'])
            row['clamp_gate']=row['equilibrium']['feasible']
            row['robustness_screen_mm']=min(min(a['noncontact_clearance_screen_mm'],a['support_spans_mm'][1]/2)
                                            for a in row['arms'].values())
        result['candidates'].append(row)
        print('CLAMP',row['x_offset_m'],row['radial_m'],row['clamp_gate'],row.get('robustness_screen_mm'),flush=True)
        output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    passed=[r for r in result['candidates'] if r['clamp_gate']]
    if passed:
        best=min(passed,key=lambda r:(-r['robustness_screen_mm'],r['equilibrium']['max_jaw_normal_N']))
        result['selected']={'x_offset_m':best['x_offset_m'],'radial_m':best['radial_m'],'pad':best['pad']}
    output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print('FEASIBLE',len(passed),'SELECTED',result['selected'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--candidates',type=Path,default=Path('pinch_rim_refine.json'))
    parser.add_argument('--out',type=Path,default=Path('rim_clamp_candidates.json'))
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args();evaluate_candidates(args.root,args.candidates,args.out,args.repo)
