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
from crate_feedback import box_target, mounted_fk, solve_pose, describe_pose, summarize_report, tracking_bias_update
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
        result=evaluate(position_error=.004,yaw_error_deg=2.17)
        self.assertAlmostEqual(sum(result['static_end_reactions_N'].values()),.72*9.81)
        self.assertGreater(result['yaw_point_displacement_mm'],5.8)
        self.assertLess(result['rim_margin_after_uncertainty_mm']['right'],0)
        self.assertIsNone(result['moment_capacity_sufficient'])

    def test_normal_only_solver_leaves_tool_tangent_free(self):
        frames=[np.eye(4) for _ in range(5)];mount=np.eye(4)
        q=np.array([10.,20.,-15.,30.,40.]);pose=mounted_fk(frames,q,mount)
        angle=np.deg2rad(35.)
        roll=np.array([[1.,0,0],[0,np.cos(angle),-np.sin(angle)],[0,np.sin(angle),np.cos(angle)]])
        orientation=pose[:3,:3]@roll
        goal=solve_pose(frames,mount,move(PAD,pose),orientation,[q],np.full(5,-120),np.full(5,120),normal_only=True)
        achieved=mounted_fk(frames,goal,mount)
        np.testing.assert_allclose(achieved[:3,0],orientation[:,0],atol=1e-9)
        np.testing.assert_allclose(move(PAD,achieved),move(PAD,pose),atol=1e-9)
        self.assertGreater(np.linalg.norm(achieved[:3,:3]-orientation),.1)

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

    def test_unknown_residual_is_not_total_yaw(self):
        result=evaluate(grip_mu=2.)
        self.assertIsNone(result['worst_position_bound_mm'])
        self.assertIsNone(result['rim_margin_after_uncertainty_mm'])
        corrected=evaluate(position_error=0.,yaw_error_deg=0.)
        self.assertEqual(corrected['yaw_point_displacement_mm'],0.)
        self.assertEqual(corrected['rim_margin_after_uncertainty_mm']['left'],.4)

    def test_existing_report_vector_attribution_and_unknown_radial(self):
        arm={'observed_error_mm':[3.,4.,0.],'frame_error_mm':[1.,0.,0.],
             'ik_error_mm':[0.,1.,0.],'command_deg':[6.,0.],
             'measured_deg':[2.,1.],'bias_deg':[6.,0.]}
        report={'mode':'approach','strategy':'rim',
                'stages':[{'stage':'pick2','arms':{'R':arm}}]}
        row=summarize_report(report)['stages'][0]
        self.assertEqual(row['execution_vector_mm'],[2.,3.,0.])
        self.assertAlmostEqual(row['execution_mm'],np.sqrt(13.))
        self.assertIsNone(row['radial_error_mm'])
        self.assertEqual(row['command_minus_measured_deg'],[4.,-1.])
        self.assertEqual(row['bias_at_limit'],[True,False])
        arm['frame_error_mm'][0]=float('nan')
        with self.assertRaises(ValueError):
            summarize_report(report)

    def test_confirmed_friction_default(self):
        result=evaluate()
        self.assertEqual(result['assumptions']['effective_grip_mu'],2.)
        self.assertAlmostEqual(result['normal_required_per_end_N'],
                               evaluate(grip_mu=1.)['normal_required_per_end_N']/2.)

    def test_measured_feedback_reduces_reachable_error(self):
        frames=[]
        for _ in range(5):
            frame=np.array([[1,0,0,.04],[0,0,-1,0],[0,1,0,.03],[0,0,0,1]],float)
            frames.append(frame)
        measured=np.array([10.,-20.,30.,25.,-40.]);mount=np.eye(4)
        pose=mounted_fk(frames,measured,mount);tip=move(PAD,pose)
        desired=mounted_fk(frames,measured+np.array([.3,0,0,0,0]),mount)
        target=move(PAD,desired)
        bias=tracking_bias_update(frames,mount,measured,tip,target,desired[:3,:3],np.zeros(5))
        corrected=move(PAD,mounted_fk(frames,measured+bias,mount))
        self.assertLess(np.linalg.norm(corrected-target),np.linalg.norm(tip-target))
        self.assertLessEqual(np.abs(bias).max(),.5+1e-12)
        capped=tracking_bias_update(frames,mount,measured,tip,target,desired[:3,:3],np.ones(5)*6)
        self.assertLessEqual(np.abs(capped).max(),6.)

    def test_measured_feedback_rejects_invalid_observation(self):
        with self.assertRaises(ValueError):
            tracking_bias_update([np.eye(4)]*5,np.eye(4),np.zeros(5),
                                 [float('nan'),0,0],[0,0,0],np.eye(3),np.zeros(5))

    def test_tracking_vector_decomposition_and_reach_bound(self):
        frames=[np.eye(4) for _ in range(5)]
        frames[0][:3,3]=[.1,0,0]
        mount=np.eye(4)
        goal=np.zeros(5);measured=np.array([2.,0,0,0,0])
        target=np.array([.1,.002,-.098])
        data=describe_pose(frames,mount,goal,measured,target,np.eye(3),np.full(5,-90),np.full(5,90))
        observed=np.array(data['predicted_actual_xyz'])+[.0001,0,0]
        frame_error=(observed-data['predicted_actual_xyz'])*1000
        parts=frame_error+data['tracking_displacement_mm']+np.array(data['ik_error_mm'])
        np.testing.assert_allclose(parts,(observed-target)*1000,atol=1e-10)
        self.assertAlmostEqual(data['geometric_reach_upper_bound_mm'],198.)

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
                    self.assertEqual(data['requested_grasp_friction'],2.)
                    self.assertEqual(len(data['dock_candidates']),9)
                    self.assertTrue(any(c['world_dx_m']<0 for c in data['dock_candidates']))
                    self.assertTrue(any(c['world_dx_m']>0 for c in data['dock_candidates']))


class ContactSolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import scipy
        except ImportError:
            raise unittest.SkipTest('Optional scipy dependency is required for contact LP checks.')

    def test_two_supports_centered_and_off_axis(self):
        from crate_contact_solver import solve_contacts
        centered=solve_contacts('point_support',0.,1.,[0,0,.04])
        self.assertTrue(centered['within_capacity'])
        self.assertAlmostEqual(centered['peak_normal_N'],.72*9.81/2)
        offset=solve_contacts('point_support',0.,1.,[.004,0,.04])
        self.assertFalse(offset['equilibrium_feasible'])

    def test_pinch_force_scale_and_capacity(self):
        from crate_contact_solver import solve_contacts
        a=solve_contacts('pinch_patch',.01,.5,[0,0,.04])
        b=solve_contacts('pinch_patch',.01,1.,[0,0,.04])
        self.assertAlmostEqual(a['peak_normal_N'],2*b['peak_normal_N'])
        self.assertAlmostEqual(b['peak_normal_N'],.72*9.81/2)
        low=solve_contacts('pinch_patch',.01,1.,[0,0,.04],normal_cap=1.)
        self.assertTrue(low['equilibrium_feasible'])
        self.assertFalse(low['within_capacity'])

    def test_finite_patch_reduces_required_squeeze(self):
        from crate_contact_solver import solve_contacts
        small=solve_contacts('pinch_patch',.001,1.,[.02,0,.04])
        large=solve_contacts('pinch_patch',.02,1.,[.02,0,.04])
        self.assertGreater(small['peak_normal_N'],large['peak_normal_N'])
        supported=solve_contacts('supported_pinch',.01,1.,[0,0,.04])
        self.assertAlmostEqual(supported['peak_normal_N'],0.)


if __name__=='__main__':
    unittest.main()
