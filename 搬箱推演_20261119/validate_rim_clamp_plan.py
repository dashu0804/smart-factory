"""Offline actual-pose entry test with real USD meshes and mocked simulator reads.
This checks integration and geometry only. It does not simulate dynamics or lifting.
Usage: python validate_rim_clamp_plan.py /path/to/leisaac --out results.json
"""
import argparse
import contextlib
import io
import json
import tempfile
from pathlib import Path
from types import ModuleType,SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from geometry_replay import load_arm,fk,JOINTS
import crate_rim_probe as probe


def validate(root,plan_path,output,yaws=(90.,92.17)):
    asset=root/'assets/robots/so101_follower.usd';frames,_=load_arm(asset,meshes=False)
    class Sample:
        def __init__(self,value):self.value=np.asarray(value)
        def __getitem__(self,index):return Sample(self.value[index])
        def detach(self):return self
        def cpu(self):return self
        def numpy(self):return self.value
    class Arm:
        def __init__(self,side):
            chain=fk(frames,[0.]*6,side,(2.70,.85));base,gripper=chain[0],chain[5]
            self.cfg=SimpleNamespace(spawn=SimpleNamespace(usd_path=str(asset),rigid_props=SimpleNamespace(disable_gravity=False)))
            self.data=SimpleNamespace(joint_names=list(JOINTS),body_names=['base','gripper'],joint_pos=Sample([np.zeros(6)]),
                soft_joint_pos_limits=Sample([np.deg2rad([[-110,110],[-100,100],[-100,90],[-95,95],[-160,160],[-10,100]])]),
                body_pos_w=Sample([[base[:3,3],gripper[:3,3]]]),
                body_quat_w=Sample([[Rotation.from_matrix(base[:3,:3]).as_quat(),Rotation.from_matrix(gripper[:3,:3]).as_quat()]]))
        def set_joint_position_target(self,goal):pass
    class Scene(dict):
        def write_data_to_sim(self):pass
        def update(self,dt):pass
    class Chassis:
        def __init__(self,env):pass
        def set_pose(self,x,y,yaw):self.pose=(x,y,yaw)
    torch=ModuleType('torch');torch.float32=np.float32;torch.as_tensor=lambda x,**kw:np.asarray(x)
    chassis=ModuleType('leisaac.utils.chassis');chassis.ChassisController=Chassis
    results={'kind':'real USD geometry with mocked Isaac reads; no physical execution','cases':[]}
    for yaw in yaws:
        scene=Scene(left_arm=Arm('L'),right_arm=Arm('R'));quat=Rotation.from_euler('z',yaw,degrees=True).as_quat()
        for name,position in [('crate',[2.285,.85,.66]),('banana',[2.27,.795,.62]),('eggplant',[2.305,.92,.62])]:
            scene[name]=SimpleNamespace(data=SimpleNamespace(root_pos_w=Sample([position]),root_quat_w=Sample([quat])))
        env=SimpleNamespace(scene=scene,reset=lambda:None,physics_dt=1/60,step_dt=1/30,sim=SimpleNamespace(step=lambda render:None),device='cpu')
        case={'box_yaw_deg':yaw,'passed':False};results['cases'].append(case)
        with tempfile.TemporaryDirectory(prefix='rim_clamp_mock_') as tmp:
            args=SimpleNamespace(start_x=2.70,start_y=.85,start_yaw=180.,settle_seconds=1.,log_dir=Path(tmp),mode='diagnose',
                                 strategy='rim_clamp',dock_search=False,withdraw_cm=0,grasp_friction=2.,plan=plan_path)
            try:
                with patch.dict('sys.modules',{'torch':torch,'leisaac.utils.chassis':chassis}),contextlib.redirect_stdout(io.StringIO()):
                    probe.run(args,root,env)
                report=json.loads(next(Path(tmp).glob('*diagnosis.json')).read_text())
                assert report['measured_pose_approach_checks']>0
                assert report['arm_gravity_disabled']==[False,False]
                case.update(passed=True,paired_path_samples=report['measured_pose_approach_checks'],
                            endpoints=[{'stage':r['stage'],'arms':{s:{k:a[k] for k in ('goal_deg','ik_error_mm','ik_orientation_error_deg')}
                                         for s,a in r['arms'].items()}} for r in report['stages']])
            except Exception as error:
                case['error']=str(error)
        output.write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf-8')
        print('MOCK_GEOMETRY',yaw,case['passed'],case.get('paired_path_samples',case.get('error')),flush=True)
    if not all(c['passed'] for c in results['cases']):raise RuntimeError('At least one measured-pose case failed.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--plan',type=Path,default=Path(__file__).with_name('rim_clamp_plan.json'))
    p.add_argument('--out',type=Path,default=Path('rim_clamp_offline_validation.json'))
    p.add_argument('--yaws',type=float,nargs='+',default=[90.,92.17])
    a=p.parse_args();validate(a.root,a.plan,a.out,a.yaws)
