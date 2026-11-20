"""Independent virtual-work checks for asset audit torque and pad extraction."""
import unittest
import numpy as np
from geometry_replay import fk,move
from crate_pinch_audit import fixed_pads,joint_loads


class PinchAuditTests(unittest.TestCase):
    def setUp(self):
        self.frames=[np.eye(4) for _ in range(6)]
        for f in self.frames:f[:3,3]=[.03,.01,.02]
        self.q=np.array([10.,20.,-15.,30.,40.,50.])
        self.masses=np.arange(1,8)*.02
        self.coms=[np.array([.01,.02,-.03]) for _ in range(7)]

    def test_contact_torque_matches_virtual_work(self):
        local=np.array([.02,-.01,-.09]);force=np.array([2.,-5.,3.])
        chain=fk(self.frames,self.q,'L',(2.7,.85));point=move(local,chain[5])
        data=joint_loads(self.frames,self.q,'L',(2.7,.85),point,force,self.masses,self.coms,False)
        numerical=[];step=1e-4
        for j in range(6):
            delta=np.eye(6)[j]*step
            p1=move(local,fk(self.frames,self.q+delta,'L',(2.7,.85))[5])
            p0=move(local,fk(self.frames,self.q-delta,'L',(2.7,.85))[5])
            numerical.append((p1-p0)@force/np.deg2rad(2*step))
        np.testing.assert_allclose(data['total_Nm'],numerical,atol=1e-8)
        self.assertEqual(data['total_Nm'][5],0.)

    def test_gravity_torque_is_potential_gradient(self):
        # Tilt axes to ensure a nonzero gravity gradient.
        self.frames[0][:3,:3]=np.array([[1,0,0],[0,0,-1],[0,1,0]])
        def potential(q):
            chain=fk(self.frames,q,'R',(2.7,.85))
            return sum(m*9.81*move(c,t)[2] for m,c,t in zip(self.masses,self.coms,chain))
        data=joint_loads(self.frames,self.q,'R',(2.7,.85),np.zeros(3),np.zeros(3),self.masses,self.coms,True)
        step=1e-4;numerical=[]
        for j in range(6):
            delta=np.eye(6)[j]*step
            numerical.append((potential(self.q+delta)-potential(self.q-delta))/np.deg2rad(2*step))
        np.testing.assert_allclose(data['gravity_Nm'],numerical,atol=1e-8)

    def test_pad_extraction_keeps_whole_coplanar_face(self):
        # 20 x 20 mm rectangle crossing the distal filter at z=-60 mm.
        a=[-.01,-.01,-.05];b=[-.01,.01,-.05];c=[-.01,.01,-.07];d=[-.01,-.01,-.07]
        pads=fixed_pads(np.array([[a,c,b],[a,d,c]]))
        self.assertEqual(len(pads),1)
        self.assertAlmostEqual(pads[0]['area_mm2'],400.)
        np.testing.assert_allclose(pads[0]['normal'],[1,0,0])

    def test_jaw_torque_matrix_matches_virtual_work(self):
        from crate_rim_clamp_model import contact_torque_matrix
        local=np.array([.02,.01,-.08]);force=np.array([1.,2.,-4.])
        point=move(local,fk(self.frames,self.q,'L',(2.7,.85))[6])
        analytic=contact_torque_matrix(self.frames,self.q,'L',point,6)@force
        numerical=[];step=1e-4
        for j in range(6):
            delta=np.eye(6)[j]*step
            p1=move(local,fk(self.frames,self.q+delta,'L',(2.7,.85))[6])
            p0=move(local,fk(self.frames,self.q-delta,'L',(2.7,.85))[6])
            numerical.append((p1-p0)@force/np.deg2rad(2*step))
        np.testing.assert_allclose(analytic,numerical,atol=1e-8)

    def test_vectorized_jaw_contact_matches_polygon_clipping(self):
        from crate_rim_clamp_model import lowest_mesh_point,mesh_patches
        rng=np.random.default_rng(641)
        for _ in range(40):
            mesh=rng.uniform(-1,1,(12,3,3));lo=np.array([-.2,-.3]);hi=np.array([.3,.2])
            parts=mesh_patches(mesh,lo,hi);point=lowest_mesh_point(mesh,lo,hi)
            if parts:
                self.assertIsNotNone(point)
                self.assertAlmostEqual(point[2],np.concatenate(parts)[:,2].min(),places=9)
            else:self.assertIsNone(point)
        vertical=np.array([[[0,-1,0],[0,1,1],[0,0,-1]]],float)
        parts=mesh_patches(vertical,lo,hi)
        self.assertAlmostEqual(lowest_mesh_point(vertical,lo,hi)[2],np.concatenate(parts)[:,2].min(),places=9)


if __name__=='__main__':unittest.main()
