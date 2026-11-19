"""Regression checks for yaw equivariance, residual attribution, and analytical force bounds."""
import unittest
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import numpy as np
from crate_feedback import box_target, mounted_fk, solve_pose, describe_pose
from crate_transport_model import evaluate
from geometry_replay import PAD, move, rz


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(offset_x=.004, radial=.151, height=.054, pitch=45., box_z=.66)
        self.box = np.array([2.285,.85,.66])

    def test_yaw_rotates_position_and_orientation(self):
        for side in ('L','R'):
            p,r = box_target(self.row,self.box,rz(90)[:3,:3],side)
            p2,r2 = box_target(self.row,self.box,rz(92.17)[:3,:3],side)
            delta=rz(2.17)[:3,:3]
            np.testing.assert_allclose(p2-self.box,delta@(p-self.box),atol=1e-12)
            np.testing.assert_allclose(r2,delta@r,atol=1e-12)
            self.assertGreater(np.linalg.norm(r2-r),.01)

    def test_lift_stays_vertical_in_world(self):
        high=dict(self.row,box_z=.68)
        p,_=box_target(self.row,self.box,rz(92.17)[:3,:3],'R')
        p2,_=box_target(high,self.box,rz(92.17)[:3,:3],'R')
        np.testing.assert_allclose(p2-p,[0,0,.02],atol=1e-12)

    def test_measured_mount_translation(self):
        frames=[np.eye(4) for _ in range(5)]
        a=np.eye(4);b=np.eye(4);b[:3,3]=[.01,-.02,.03]
        np.testing.assert_allclose(move(PAD,mounted_fk(frames,[0]*5,b))-
                                   move(PAD,mounted_fk(frames,[0]*5,a)),[.01,-.02,.03])

    def test_solver_and_residual_decomposition(self):
        frames=[]
        turn=np.array([[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]],float)
        for _ in range(5):
            frame=turn.copy();frame[:3,3]=[.04,0,.03];frames.append(frame)
        mount=rz(73);mount[:3,3]=[2,.8,.53]
        original=np.array([10.,-20.,30.,25.,-40.])
        pose=mounted_fk(frames,original,mount)
        target=move(PAD,pose)
        goal=solve_pose(frames,mount,target,pose[:3,:3],[original+2],np.full(5,-120),np.full(5,120))
        data=describe_pose(frames,mount,goal,goal-1,target,pose[:3,:3],np.full(5,-120),np.full(5,120))
        self.assertLess(np.linalg.norm(data['ik_error_mm']),.05)
        np.testing.assert_allclose(data['joint_error_deg'],np.ones(5))

    def test_reaction_balance_and_uncertainty(self):
        result=evaluate()
        self.assertAlmostEqual(sum(result['static_end_reactions_N'].values()),.72*9.81)
        self.assertGreater(result['yaw_point_displacement_mm'],5.8)
        self.assertLess(result['rim_margin_after_uncertainty_mm']['right'],0)
        self.assertIsNone(result['moment_capacity_sufficient'])

    def test_less_friction_requires_more_normal_force(self):
        a=evaluate(grip_mu=.5);b=evaluate(grip_mu=1.)
        self.assertAlmostEqual(a['normal_required_per_end_N'],2*b['normal_required_per_end_N'])

    def test_zero_error_does_not_prove_moment_capacity(self):
        r=evaluate(position_error=0,yaw_error_deg=0,moment_capacity=0)
        self.assertGreater(r['rim_margin_after_uncertainty_mm']['left'],0)
        self.assertFalse(r['moment_capacity_sufficient'])

    def test_invalid_input(self):
        for kwargs in ({'mass':-1},{'grip_mu':float('nan')},{'position_error':-.1}):
            with self.assertRaises(ValueError):
                evaluate(**kwargs)

    def test_diagnostic_entry_with_measured_yaw_and_both_strategies(self):
        import crate_rim_probe as probe
        frames=[np.eye(4) for _ in range(6)]
        for frame in frames:
            frame[2,3]=.03

        class Sample:
            def __init__(self,value): self.value=np.asarray(value)
            def __getitem__(self,index): return Sample(self.value[index])
            def detach(self): return self
            def cpu(self): return self
            def numpy(self): return self.value

        class Arm:
            def __init__(self,y):
                base=np.eye(4);base[:3,3]=[2.63,y,.53]
                gripper=mounted_fk(frames,np.zeros(5),base)
                self.cfg=SimpleNamespace(spawn=SimpleNamespace(usd_path='test_asset.usd'))
                self.data=SimpleNamespace(
                    joint_names=list(probe.JOINTS),body_names=['base','gripper'],
                    joint_pos=Sample([np.zeros(6)]),
                    soft_joint_pos_limits=Sample([np.deg2rad(np.tile([-150.,150.],(6,1)))]),
                    body_pos_w=Sample([[base[:3,3],gripper[:3,3]]]),
                    body_quat_w=Sample([[[0,0,0,1],[0,0,0,1]]]))
            def set_joint_position_target(self,goal): pass

        class Scene(dict):
            def write_data_to_sim(self): pass
            def update(self,dt): pass

        class Chassis:
            def __init__(self,env): pass
            def set_pose(self,x,y,yaw): self.pose=(x,y,yaw)

        scene=Scene(left_arm=Arm(.70),right_arm=Arm(1.04))
        angle=np.deg2rad(92.17)/2
        for name,position in [('crate',[2.285,.85,.66]),('banana',[2.27,.795,.62]),('eggplant',[2.305,.92,.62])]:
            scene[name]=SimpleNamespace(data=SimpleNamespace(
                root_pos_w=Sample([position]),root_quat_w=Sample([[0,0,np.sin(angle),np.cos(angle)]])))
        env=SimpleNamespace(scene=scene,reset=lambda:None,physics_dt=1/60,step_dt=1/30,
                            sim=SimpleNamespace(step=lambda render:None),device='cpu')
        torch=ModuleType('torch')
        torch.float32=np.float32
        torch.as_tensor=lambda values,**kwargs:np.asarray(values)
        chassis=ModuleType('leisaac.utils.chassis');chassis.ChassisController=Chassis
        with tempfile.TemporaryDirectory(prefix='crate_feedback_test_') as temporary:
            for strategy in ('rim','underbar'):
                with self.subTest(strategy=strategy):
                    args=SimpleNamespace(start_x=2.70,start_y=.85,start_yaw=180.,
                        settle_seconds=1.,log_dir=Path(temporary)/strategy,mode='diagnose',
                        strategy=strategy,dock_search=True,withdraw_cm=5)
                    with patch.dict(sys.modules,{'torch':torch,'leisaac.utils.chassis':chassis}), patch.object(probe,'load_arm',return_value=(frames,[])),contextlib.redirect_stdout(io.StringIO()):
                        probe.run(args,Path(temporary),env)
                    data=json.loads(next(args.log_dir.glob('*diagnosis.json')).read_text())
                    self.assertAlmostEqual(data['initial']['yaw_deg'],92.17)
                    self.assertGreaterEqual(len(data['stages']),2)
                    self.assertEqual(data['strategy'],strategy)
                    self.assertEqual(len(data['dock_candidates']),9)


if __name__=='__main__':
    unittest.main()
