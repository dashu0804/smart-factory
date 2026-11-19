"""Conditional 3D contact-wrench feasibility; no simulator or robot commands.
Requires numpy and scipy. Geometry/contact capacities are explicit hypotheses.
"""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np


def contact_rays(normal, mu):
    normal = np.array(normal, dtype=float)
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    tangent = np.cross(normal, axis)
    tangent /= np.linalg.norm(tangent)
    other = np.cross(normal, tangent)
    return np.array([normal + mu*t for t in (tangent, -tangent, other, -other)]).T


def solve_contacts(kind, half_patch, mu, com, acceleration=(0.,0.,0.),
                   mass=.72, normal_cap=8., support_cap=6.):
    """Minimize the larger hand's required normal force with four-ray friction cones.
    For supported pinch, minimize side squeeze while bounding each upward support.
    Acceleration is the desired object acceleration, with world z upward.
    The four rays form an inner approximation of the circular friction cone.
    Capacities refer to the sum of contact normals per hand, not per contact.
    Every solution is rechecked against equilibrium and inequalities.
    """
    from scipy.optimize import linprog
    if kind not in ('point_support','pinch_patch','supported_pinch'):
        raise ValueError('Unknown contact model.')
    values = np.r_[half_patch, mu, com, acceleration, mass, normal_cap, support_cap]
    if not np.isfinite(values).all() or min(half_patch,mu,normal_cap,support_cap)<0 or mass<=0:
        raise ValueError('Use finite inputs and nonnegative dimensions and capacities.')
    com = np.asarray(com, dtype=float)
    acceleration = np.asarray(acceleration, dtype=float)
    contacts = []
    for side in (-1,1):
        if kind in ('point_support','supported_pinch'):
            contacts.append((side,'support',[0.,side*.167,0.],[0.,0.,1.]))
        if kind in ('pinch_patch','supported_pinch'):
            for x in (-half_patch,half_patch):
                contacts.append((side,'pinch',[x,side*.15,0.],[0.,-side,0.]))
    matrix = []
    for _,_,point,normal in contacts:
        force = contact_rays(normal,mu)
        moment = np.cross(np.asarray(point)-com,force.T).T
        matrix.append(np.vstack([force,moment]))
    equality = np.column_stack([*matrix,np.zeros(6)])
    target = np.r_[mass*(acceleration+[0.,0.,9.81]),np.zeros(3)]
    inequalities, bounds = [], []
    for side in (-1,1):
        row = np.zeros(equality.shape[1])
        for index,(hand,mode,_,_) in enumerate(contacts):
            if hand==side and (kind=='point_support' or mode=='pinch'):
                row[index*4:index*4+4] = 1.
        row[-1] = -1.
        inequalities.append(row);bounds.append(0.)
        if kind=='supported_pinch':
            support = np.zeros(equality.shape[1])
            for index,(hand,mode,_,_) in enumerate(contacts):
                if hand==side and mode=='support':
                    support[index*4:index*4+4] = 1.
            inequalities.append(support);bounds.append(support_cap)
    objective = np.zeros(equality.shape[1]);objective[-1] = 1.
    upper = np.array(inequalities)
    result = linprog(objective,A_ub=upper,b_ub=bounds,A_eq=equality,b_eq=target,
                     bounds=(0,None),method='highs')
    if result.status==2:
        return {'equilibrium_feasible':False,'within_capacity':False,
                'peak_normal_N':None,'equilibrium_residual':None,'forces':[]}
    if not result.success:
        raise RuntimeError(f'Contact solver failed: {result.message}')
    residual = float(np.max(np.abs(equality@result.x-target)))
    if residual>1e-7 or np.max(upper@result.x-bounds)>1e-7 or result.x.min() < -1e-8:
        raise RuntimeError('Numerical contact solution did not pass independent residual checks.')
    forces = []
    for index,(side,mode,point,normal) in enumerate(contacts):
        force = contact_rays(normal,mu)@result.x[index*4:index*4+4]
        n = np.asarray(normal)
        fn = float(force@n)
        if fn < -1e-7 or np.linalg.norm(force-fn*n)>mu*fn+1e-7:
            raise RuntimeError('Contact violates the circular friction cone.')
        forces.append({'side':side,'type':mode,'point':point,'force':force.tolist()})
    capacity = support_cap if kind=='point_support' else normal_cap
    return {'equilibrium_feasible':True,'within_capacity':bool(result.x[-1]<=capacity+1e-7),
            'peak_normal_N':float(result.x[-1]),'equilibrium_residual':residual,'forces':forces}


def sweep(output, friction_values=(2.,)):
    if not friction_values or any(not np.isfinite(mu) or mu<0 for mu in friction_values):
        raise ValueError('Specify at least one finite nonnegative friction coefficient.')
    rows = []
    configurations = [('point_support',0.)]
    configurations += [(kind,mm/1000) for kind in ('pinch_patch','supported_pinch')
                       for mm in (1,3,5,10,20)]
    for (kind,half_patch),mu,error in product(configurations,friction_values,(0.,.002,.005,.010,.02155)):
        worst = 0.;feasible = True;within = True;max_residual = 0.
        # These are 8 corner cases, not a proof over arbitrary disturbances or trajectories.
        for sx,sy,ax in product((-1,1),(-1,1),(-.03,.03)):
            com = [.004444444+sx*error,.015138889+sy*error,.04]
            solution = solve_contacts(kind,half_patch,mu,com,(ax,0.,0.))
            feasible &= solution['equilibrium_feasible']
            within &= solution['within_capacity']
            if solution['peak_normal_N'] is not None:
                worst = max(worst,solution['peak_normal_N'])
                max_residual = max(max_residual,solution['equilibrium_residual'])
        rows.append({'model':kind,'half_patch_mm':half_patch*1000,'full_patch_span_mm':half_patch*2000,'mu':mu,
                     'registration_bound_mm':error*1000,'scenarios':8,
                     'all_equilibria_feasible':feasible,'all_within_assumed_capacity':within,
                     'worst_peak_normal_N':worst if feasible else '',
                     'normal_cap_per_hand_N':8.,'support_cap_per_hand_N':6.,
                     'max_equilibrium_residual':max_residual})
    with output.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    print(f'{len(rows)} contact configurations, {len(rows)*8} equilibrium solves; {output}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('contact_sweep.csv'))
    parser.add_argument('--mu',type=float,nargs='+',default=[2.],
                        help='Current platform is 2.0; multiple values are sensitivity studies only.')
    args=parser.parse_args()
    sweep(args.out,args.mu)
