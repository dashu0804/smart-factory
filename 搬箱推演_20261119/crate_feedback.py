"""Measured-frame kinematics and diagnostics. Requires NumPy, never writes simulator state."""
import numpy as np
from geometry_replay import PAD, move, rz


def mounted_fk(frames, joint_degrees, mount):
    pose = np.array(mount, dtype=float, copy=True)
    for frame, angle in zip(frames, joint_degrees):
        pose = pose @ frame @ rz(angle)
    return pose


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


def solve_pose(frames, mount, point, rotation, seeds, low, high):
    """Bounded damped least squares with line search; caller inspects all residuals."""
    def residual(joints):
        pose = mounted_fk(frames, joints, mount)
        return np.r_[move(PAD, pose) - point, .04 * (pose[:3, :3] - rotation).ravel()]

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
    return {
        'target_xyz': target.tolist(),
        'goal_deg': goal.tolist(),
        'measured_deg': measured.tolist(),
        'joint_error_deg': (goal - measured).tolist(),
        'ik_error_mm': ((move(PAD, predicted_goal) - target) * 1000).tolist(),
        'ik_orientation_error_deg': float(orientation),
        'predicted_actual_xyz': move(PAD, predicted_measured).tolist(),
        'goal_limit_margin_deg': np.minimum(goal - low, high - goal).tolist(),
    }


def rank_docks(chains, mounts, box, rotation, rows, low, high, target_function=None):
    """Rank nearby translations by IK residual only. No swept collision or contact certification."""
    candidates = []
    for dx in (0., .01, .02):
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
                    goal = solve_pose(chains[i],mount,target,orientation,[seed],low[i,:5],high[i,:5])
                    data = describe_pose(chains[i],mount,goal,goal,target,orientation,low[i,:5],high[i,:5])
                    maximum_error = max(maximum_error,np.linalg.norm(data['ik_error_mm']))
                    maximum_angle = max(maximum_angle,data['ik_orientation_error_deg'])
                    minimum_margin = min(minimum_margin,min(data['goal_limit_margin_deg']))
            candidates.append({'world_dx_m':dx,'world_dy_m':dy,
                               'max_ik_error_mm':float(maximum_error),
                               'max_orientation_error_deg':float(maximum_angle),
                               'min_limit_margin_deg':float(minimum_margin)})
    return sorted(candidates,key=lambda v:(v['max_ik_error_mm'],v['max_orientation_error_deg'],
                                           -v['min_limit_margin_deg']))
