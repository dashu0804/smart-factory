"""Recheck a nominal clamp approach at the measured box and arm-base frames."""
import numpy as np
from geometry_replay import LINKS,load_arm,cuboids,move,overlaps
from crate_feedback import mounted_fk


def check_approach(root,assets,chains,mounts,box,rotation,start,rows,goal_function,plan=None):
    meshes=[load_arm(path)[1] for path in assets]
    scene=root/'assets/scenes/smart_factory'
    crate=cuboids(scene/'storage_box.usda')
    # Crate-local coordinates; its long axis becomes world Y after nominal yaw.
    crate['LoadedCrateEnvelope']=(np.zeros(3),np.array([.15,.10,.08]))
    for sign in (-1,1):crate[f'HandleBarBounds{sign}']=(np.array([sign*.167,0.,.02]),np.array([.006,.05,.006]))
    rack={k:v for k,v in cuboids(scene/'smart_factory.usda').items() if k.startswith('Pickup')}
    previous=np.array(start,copy=True);checks=0;cache={}
    def segment(end,stage,lift_start=0.,lift_end=0.,contact=False):
        nonlocal previous,checks
        steps=max(2,int(np.ceil(np.abs(end-previous).max()/2)))
        for u in np.linspace(0,1,steps+1):
            q=previous+(end-previous)*u
            moving_box=box+np.array([0.,0.,lift_start+(lift_end-lift_start)*u])
            for i,side in enumerate(('L','R')):
                rim='RimXNeg' if side=='L' else 'RimXPos'
                for link_index,(name,mesh) in enumerate(zip(LINKS,meshes[i])):
                    pose=mounted_fk(chains[i][:link_index],q[i,:link_index],mounts[i])
                    world=move(mesh,pose)
                    for coordinate_mesh,obstacles in ((world,rack),((world-moving_box)@rotation,crate)):
                        lo=coordinate_mesh.min((0,1));hi=coordinate_mesh.max((0,1))
                        for obstacle,(center,half) in obstacles.items():
                            if contact and obstacle==rim and name in ('gripper','jaw'):continue
                            if ((hi>=center-half)&(lo<=center+half)).all() and overlaps(coordinate_mesh,center,half):
                                raise RuntimeError(f'Measured-pose preflight: {stage} {side}/{name}/{obstacle}; no approach commanded.')
            checks+=1
        previous=end
    for row in rows:
        if not row['stage'].startswith('pick'):continue
        goal,target=goal_function(row);end=np.column_stack([goal,np.full(2,24.)])
        segment(end,row['stage'])
        cache[(row['stage'],float(row['u']))]=(goal,target)
    if plan:
        jaw=np.array([plan['candidate']['arms'][side]['jaw_contact']['jaw'] for side in ('L','R')])
        grasp=previous.copy();grasp[:,5]=jaw
        segment(grasp,'closure',contact=True)
        last_lift=0.
        for row in rows:
            if row['stage']!='lift':continue
            goal,target=goal_function(row);end=np.column_stack([goal,jaw])
            segment(end,'lift',last_lift,row['lift_m'],True)
            cache[(row['stage'],float(row['u']))]=(goal,target)
            last_lift=row['lift_m']
        segment(grasp,'return_to_shelf',last_lift,0.,True)
    return cache,checks
