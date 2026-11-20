"""Measured-frame kinematics and diagnostics. Requires NumPy, never writes simulator state."""
import numpy as np
from geometry_replay import PAD, move, rz


def mounted_fk(frames, joint_degrees, mount):
    pose = np.array(mount, dtype=float, copy=True)
    for frame, angle in zip(frames, joint_degrees):
        pose = pose @ frame @ rz(angle)
    return pose


def tracking_bias_update(frames,mount,measured,tip,target,rotation,bias):
    """Bounded measured-pose correction; never changes the geometric target.
    One update requests <=2 mm translation, <=1 degree rotation and <=0.5 deg/joint.
    The cumulative drive bias stays within the existing +/-6 degree limit.
    """
    measured=np.asarray(measured,dtype=float);bias=np.asarray(bias,dtype=float)
    pose=mounted_fk(frames,measured,mount)
    def features(q):
        t=mounted_fk(frames,q,mount)
        return np.r_[move(PAD,t)*1000.,20.*t[:3,:3].ravel()]
    jac=np.column_stack([(features(measured+d)-features(measured-d))/.02
                        for d in np.eye(5)*.01])
    delta=np.asarray(target)-np.asarray(tip)
    delta*=min(1.,.002/max(np.linalg.norm(delta),1e-12))
    angle=np.arccos(np.clip((np.trace(rotation.T@pose[:3,:3])-1)/2,-1,1))
    orient=(rotation-pose[:3,:3])*min(1.,np.deg2rad(1.)/max(angle,1e-12))
    residual=np.r_[delta*1000.,20.*orient.ravel()]
    if not np.isfinite(np.r_[jac.ravel(),residual,bias]).all():
        raise ValueError('Nonfinite feedback state.')
    correction=np.linalg.solve(jac.T@jac+np.eye(5)*.25,jac.T@residual)
    correction*=min(1.,.5/max(np.abs(correction).max(),1e-12))
    return np.clip(bias+correction,-6.,6.)


def box_target(row, box, rotation, side):
    # Old rows describe a crate rotated +90 degrees. Rotate both point and tool.
    relative = rotation @ rz(-90)[:3, :3]
    sign = -1 if side == 'L' else 1
    offset = np.array([float(row['offset_x']), sign * float(row['radial']), float(row['height'])])
    point = box + relative @ offset
    point[2] += float(row['box_z']) - .66
    pitch = np.deg2rad(float(row['pitch']))
    tool_z = np.array([np.cos(pitch), 0., np.sin(pitch)])
    tool_x = np.array([0., -sign, 0.])
    tool_rotation = relative @ np.column_stack([tool_x, np.cross(tool_z, tool_x), tool_z])
    return point, tool_rotation


def solve_pose(frames, mount, point, rotation, seeds, low, high, normal_only=False):
    """Bounded damped least squares with line search; caller inspects all residuals."""
    def residual(joints):
        pose = mounted_fk(frames, joints, mount)
        orientation=(pose[:3,0]-rotation[:,0]) if normal_only else (pose[:3,:3]-rotation).ravel()
        return np.r_[move(PAD, pose) - point, .04 * orientation]

    best = None
    for seed in seeds:
        joints = np.clip(np.array(seed, dtype=float), low, high)
        for _ in range(80):
            error = residual(joints)
            jacobian = np.column_stack([
                (residual(joints + delta) - error) / .05 for delta in np.eye(5) * .05
            ])
            step = np.linalg.solve(jacobian.T @ jacobian + np.eye(5) * 1e-8, -jacobian.T @ error)
            step = np.clip(step, -4., 4.)
            improved = False
            for scale in (1., .5, .25, .1):
                candidate = np.clip(joints + scale * step, low, high)
                if np.linalg.norm(residual(candidate)) < np.linalg.norm(error) - 1e-10:
                    joints = candidate
                    improved = True
                    break
            if not improved:
                break
        score = np.linalg.norm(residual(joints))
        if best is None or score < best[0]:
            best = score, joints
    return best[1]


def describe_pose(frames, mount, goal, measured, target, rotation, low, high):
    predicted_goal = mounted_fk(frames, goal, mount)
    predicted_measured = mounted_fk(frames, measured, mount)
    orientation = np.rad2deg(np.arccos(np.clip(
        (np.trace(rotation.T @ predicted_goal[:3, :3]) - 1.) / 2., -1., 1.
    )))
    goal_point = move(PAD, predicted_goal)
    measured_point = move(PAD, predicted_measured)
    jacobian = np.column_stack([
        (move(PAD, mounted_fk(frames, measured + delta, mount)) - measured_point) / .01
        for delta in np.eye(5) * .01
    ])
    reach_bound = sum(np.linalg.norm(frame[:3, 3]) for frame in frames[:5]) + np.linalg.norm(PAD)
    target_distance = np.linalg.norm(target - mount[:3, 3])
    return {
        'target_xyz': target.tolist(),
        'goal_deg': goal.tolist(),
        'measured_deg': measured.tolist(),
        'joint_error_deg': (goal - measured).tolist(),
        'ik_error_mm': ((move(PAD, predicted_goal) - target) * 1000).tolist(),
        'ik_orientation_error_deg': float(orientation),
        'predicted_actual_xyz': move(PAD, predicted_measured).tolist(),
        'tracking_displacement_mm': ((measured_point - goal_point) * 1000).tolist(),
        'jacobian_mm_per_deg': (jacobian * 1000).tolist(),
        'linearized_tracking_displacement_mm': (jacobian @ (measured - goal) * 1000).tolist(),
        'target_distance_from_base_mm': float(target_distance * 1000),
        'geometric_reach_upper_bound_mm': float(reach_bound * 1000),
        'outside_geometric_reach_bound': bool(target_distance > reach_bound + 1e-6),
        'goal_limit_margin_deg': np.minimum(goal - low, high - goal).tolist(),
    }


def rank_docks(chains, mounts, box, rotation, rows, low, high, target_function=None,
               measured_seeds=None, current_base_clearance=None):
    """Rank nearby translations by IK residual only. No swept collision or contact certification."""
    candidates = []
    for dx in (-.005, 0., .005):
        for dy in (0., -.01, .01):
            maximum_error = 0.
            maximum_angle = 0.
            minimum_margin = float('inf')
            for row in rows:
                for i, side in enumerate(('L','R')):
                    mount = mounts[i].copy()
                    mount[:2,3] += [dx,dy]
                    target, orientation = (box_target(row,box,rotation,side) if target_function is None
                                           else target_function(row,side))
                    seed = np.array([float(row[side+'_'+joint]) for joint in (
                        'shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll')])
                    seeds = [seed]
                    if measured_seeds is not None:
                        seeds.append(measured_seeds[i,:5])
                    goal = solve_pose(chains[i],mount,target,orientation,seeds,low[i,:5],high[i,:5])
                    data = describe_pose(chains[i],mount,goal,goal,target,orientation,low[i,:5],high[i,:5])
                    maximum_error = max(maximum_error,np.linalg.norm(data['ik_error_mm']))
                    maximum_angle = max(maximum_angle,data['ik_orientation_error_deg'])
                    minimum_margin = min(minimum_margin,min(data['goal_limit_margin_deg']))
            clearance = None if current_base_clearance is None else current_base_clearance + dx
            candidates.append({'world_dx_m':dx,'world_dy_m':dy,
                               'base_front_clearance_m':clearance,
                               'passes_base_front_clearance':None if clearance is None else clearance >= .005,
                               'max_ik_error_mm':float(maximum_error),
                               'max_orientation_error_deg':float(maximum_angle),
                               'min_limit_margin_deg':float(minimum_margin)})
    return sorted(candidates,key=lambda v:(v['passes_base_front_clearance'] is False,
                                           v['max_ik_error_mm'],v['max_orientation_error_deg'],
                                           -v['min_limit_margin_deg']))


def summarize_report(report):
    """Analyze an existing on-machine JSON report without launching Isaac."""
    rows = []
    for stage in report.get('stages',[]):
        for side,arm in stage['arms'].items():
            observed = np.asarray(arm['observed_error_mm'],dtype=float)
            frame = np.asarray(arm['frame_error_mm'],dtype=float)
            inverse = np.asarray(arm['ik_error_mm'],dtype=float)
            if any(v.shape!=(3,) or not np.isfinite(v).all() for v in (observed,frame,inverse)):
                raise ValueError('Expected three finite world-coordinate error components.')
            execution = observed-frame-inverse
            row = {'stage':stage['stage'],'side':side,
                   'frame_mm':float(np.linalg.norm(frame)),
                   'ik_mm':float(np.linalg.norm(inverse)),
                   'execution_mm':float(np.linalg.norm(execution)),
                   'observed_mm':float(np.linalg.norm(observed)),
                   'execution_vector_mm':execution.tolist(),
                   'radial_error_mm':arm.get('radial_error_mm')}
            if 'command_deg' in arm and 'measured_deg' in arm:
                row['command_minus_measured_deg'] = (
                    np.asarray(arm['command_deg'])-np.asarray(arm['measured_deg'])).tolist()
            row['bias_at_limit'] = [bool(abs(v)>=5.999) for v in arm.get('bias_deg',[])]
            rows.append(row)
    return {'mode':report.get('mode'),'strategy':report.get('strategy'),'stages':rows,
            'interpretation':'Execution error is meaningful after a commanded approach. A diagnose-only snapshot observes the home pose, not completed tracking.',
            'radial_uncertainty':'A missing radial error cannot be reconstructed from an error norm alone.'}


if __name__=='__main__':
    import argparse
    import json
    from pathlib import Path
    parser=argparse.ArgumentParser(description='Read an existing crate diagnosis JSON without Isaac.')
    parser.add_argument('diagnosis',type=Path)
    args=parser.parse_args()
    report=json.loads(args.diagnosis.read_text(encoding='utf-8-sig'))
    print(json.dumps(summarize_report(report),indent=2,allow_nan=False))
