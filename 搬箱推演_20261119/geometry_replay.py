"""Rebuild the sampled poses and mesh checks from LeIsaac's authored USD assets.
Usage: python geometry_replay.py /path/to/leisaac [--out rim_waypoints.csv]
Requires numpy, scipy, usd-core. No Isaac Sim or dynamics engine is used.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
LINKS = ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "jaw")
PAD = np.array([0., 0., -.098])  # reference point on the fixed gripper, not a contact sensor
LIMITS = ([-108, -98, -98, -93, -158], [108, 98, 88, 93, 158])


def rz(degrees):
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def move(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]


def fk(frames, q, side, base):
    mount = rz(274.2)
    mount[:3, 3] = [base[0] - (.072 if side == 'L' else .067),
                    base[1] + (-.1522 if side == 'L' else .1891), .53]
    chain = [mount]
    for frame, angle in zip(frames, q):
        chain.append(chain[-1] @ frame @ rz(angle))
    return chain


def load_arm(path, meshes=True):
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(str(path))
    root = str(stage.GetDefaultPrim().GetPath())
    frames, triangles = [], []
    cache = UsdGeom.XformCache(0)
    def world(prim):
        return np.asarray(cache.GetLocalToWorldTransform(prim)).T
    zero = np.eye(4)
    for joint, child in zip(JOINTS, LINKS[1:]):
        prim = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f'{root}/joints/{joint}'))
        assert prim.GetAxisAttr().Get() == 'Z'
        assert np.allclose(prim.GetLocalPos1Attr().Get(), 0)
        assert np.allclose(prim.GetLocalRot1Attr().Get().GetImaginary(), 0)
        # Gf uses row vectors; transform directions into the column-vector convention.
        from pxr import Gf
        frame = np.eye(4)
        frame[:3, :3] = np.asarray(Gf.Matrix3d(Gf.Quatd(prim.GetLocalRot0Attr().Get()))).T
        frame[:3, 3] = prim.GetLocalPos0Attr().Get()
        frames.append(frame)
        zero = zero @ frame
        assert np.max(abs(zero-world(stage.GetPrimAtPath(f'{root}/{child}')))) < 1e-4
    if meshes:
        for link in LINKS:
            inv = np.linalg.inv(world(stage.GetPrimAtPath(f'{root}/{link}')))
            chunks = []
            for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
                if f'/{link}/collisions/' in str(prim.GetPath()) and prim.IsA(UsdGeom.Mesh):
                    mesh = UsdGeom.Mesh(prim)
                    assert np.all(np.array(mesh.GetFaceVertexCountsAttr().Get()) == 3)
                    verts = move(np.asarray(mesh.GetPointsAttr().Get()), inv @ world(prim))
                    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
                    chunks.append(verts[indices])
            triangles.append(np.concatenate(chunks).astype('float32'))
    return frames, triangles


def cuboids(path):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(path))
    boxes = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Cube) and prim.GetAttribute('physics:collisionEnabled').Get():
            c = np.array(prim.GetAttribute('xformOp:translate').Get())
            h = np.array(prim.GetAttribute('xformOp:scale').Get()) * UsdGeom.Cube(prim).GetSizeAttr().Get()/2
            boxes[prim.GetName()] = (c, h)
    return boxes


def overlaps(mesh, center, half):
    # Triangle vs axis-aligned cuboid by the separating axis theorem.
    v = mesh[(mesh.max(1)>=center-half).all(1) & (mesh.min(1)<=center+half).all(1)]-center
    if not len(v):
        return False
    edges = np.roll(v, -1, axis=1)-v
    normal = np.cross(edges[:, 0], edges[:, 1])
    alive = abs((v[:, 0]*normal).sum(1)) <= abs(normal) @ half + 1e-12
    for edge in edges.transpose(1, 0, 2):
        for axis in np.eye(3):
            n = np.cross(edge, axis)
            projection = (v*n[:, None]).sum(2)
            radius = abs(n) @ half
            alive &= (projection.min(1)<=radius+1e-12) & (projection.max(1)>=-radius-1e-12)
    return bool(alive.any())


def solve(frames, side, base, target, pitch):
    from scipy.optimize import least_squares
    s = -1 if side == 'L' else 1
    z = np.array([np.cos(np.deg2rad(pitch)), 0, np.sin(np.deg2rad(pitch))])
    x = np.array([0, -s, 0])
    goal = np.column_stack([x, np.cross(z,x), z])
    def residual(q):
        pose = fk(frames, q, side, base)[-1]
        return np.r_[100*(move(PAD,pose)-target), .95*(pose[:3,:3]-goal).ravel()]
    return least_squares(residual,[6,36,-4,22,90*s], bounds=LIMITS).x


def run(root, target_file):
    assets = root/'assets'
    scene = assets/'scenes/smart_factory'
    paths = [assets/'robots/so101_follower.usd', scene/'storage_box.usda', scene/'smart_factory.usda']
    for path in paths:
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
    frames, tri = load_arm(paths[0])
    from scipy.spatial import ConvexHull
    hull = []
    for m in tri:
        p = np.unique(m.reshape(-1,3), axis=0)
        hull.append(p[ConvexHull(p).vertices])
    box = cuboids(paths[1])
    shelves = {k:v for k,v in cuboids(paths[2]).items() if k.startswith(('Pickup','Transfer'))}
    stages = []
    far, above, down, seat = map(np.array, [
        [.130,.156,.103,40,24],[.004,.156,.103,40,24],[.004,.156,.054,45,24],[.004,.151,.054,45,24]])
    for name,base,center,pairs in [
        ('pick',(2.70,.85),[2.285,.85,.66],[(far,above),(above,down),(down,seat)]),
        ('release',(1.330,.85),[.915,.85,.38],[(seat,down),(down,above),(above,far)])]:
        for i,(start,end) in enumerate(pairs):
            for u in np.linspace(0,1,13):
                stages.append((name+str(i+1),u,base,np.array(center),start+(end-start)*u))
    hold = np.array([.004,.151,.057,45,6])  # contact angle is individually measured in the simulator
    for u in np.linspace(0,1,11):
        stages.append(('lift',u,(2.70,.85),np.array([2.285,.85,.66+.020*u]),hold))
    for name,n in [('lower',10),('insert',6),('land',5),('deep_insertion_control',1)]:
        for u in np.linspace(0,1,n):
            x,c,z = {'lower':(1.55,1.135,.68-.285*u),'insert':(1.55-.22*u,1.135-.22*u,.395),
                     'land':(1.33,.915,.395-.015*u),'deep_insertion_control':(1.25,.835,.38)}[name]
            stages.append((name,u,(x,.85),np.array([c,.85,z]),hold))
    fields = ['stage','u','base_x','base_y','box_x','box_y','box_z','offset_x','radial','height','pitch','jaw_ref']
    fields += [s+'_'+j for s in ('L','R') for j in JOINTS[:5]] + ['mesh_hits']
    with target_file.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f); writer.writerow(fields)
        for name,u,base,center,ref in stages:
            x,r,h,pitch,g=ref
            obs=dict(shelves)
            b90=rz(90)[:3,:3]
            for key,(bc,bh) in box.items(): obs[key]=(center+b90@bc,abs(b90)@bh)
            for s in [-1,1]: obs[f'HandleBarBounds{s}']=(center+[0,s*.167,.020],np.array([.05,.006,.006]))
            row=[name,u,*base,*center,*ref]; hits=[]
            for side,sign in [('L',-1),('R',1)]:
                q=solve(frames,side,base,center+[x,sign*r,h],pitch); row.extend(q)
                for i,m in enumerate(fk(frames,[*q,g],side,base)):
                    p=move(hull[i],m); lo,hi=p.min(0),p.max(0)
                    near=[k for k,(bc,bh) in obs.items() if ((hi>=bc-bh)&(lo<=bc+bh)).all()]
                    if near:
                        mesh=move(tri[i],m)
                        hits.extend(f'{side}/{LINKS[i]}/{k}' for k in near if overlaps(mesh,*obs[k]))
            writer.writerow([round(float(v),6) if isinstance(v,(float,np.floating)) else v for v in row]+['|'.join(hits)])
    print(target_file, len(stages), 'paired arm poses')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--out',type=Path,default=Path('rim_waypoints.csv'))
    args=parser.parse_args()
    run(args.root,args.out)

