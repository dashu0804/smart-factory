"""Analytic screening for airborne crate handling. No robot commands or trained models.
Values describe a chosen contact model. Default friction 2.0 is user-confirmed;
unmeasured actuator and moment capacities remain unknown.
"""
import argparse
import json
import math


def evaluate(mass=.72, com_x=.004444444, com_y=.015138889, span=.302,
             position_error=None, yaw_error_deg=None, radius=.156,
             acceleration=.03, com_height=.08, vertical_acceleration=0.,
             grip_mu=2., normal_capacity=None, moment_capacity=None):
    values = [mass,com_x,com_y,span,radius,
              acceleration,com_height,vertical_acceleration]
    values += [v for v in (position_error,yaw_error_deg) if v is not None]
    if not all(math.isfinite(v) for v in values):
        raise ValueError('All values must be finite.')
    if mass<=0 or span<=0 or (position_error is not None and position_error<0) or radius<0 or com_height<0 or acceleration<0:
        raise ValueError('Mass/span must be positive; uncertainties/heights/acceleration nonnegative.')
    if 9.81+vertical_acceleration<=0:
        raise ValueError('Vertical contact load must be positive.')
    for value in (grip_mu,normal_capacity,moment_capacity):
        if value is not None and (not math.isfinite(value) or value<0):
            raise ValueError('Contact capacities must be nonnegative and finite.')
    gravity = 9.81+vertical_acceleration
    weight = mass*gravity
    lateral_shift = acceleration*com_height/gravity
    if yaw_error_deg is not None and not 0<=yaw_error_deg<=180:
        raise ValueError('Residual yaw uncertainty must be between 0 and 180 degrees.')
    yaw_displacement = None if yaw_error_deg is None else 2*radius*math.sin(math.radians(yaw_error_deg)/2)
    uncertainty = None if position_error is None or yaw_displacement is None else position_error+yaw_displacement
    # Each end's largest vertical reaction, for either sign of lateral acceleration.
    south = weight*(.5-com_y/span)
    north = weight*(.5+com_y/span)
    max_end_load = weight*(.5+(abs(com_y)+lateral_shift)/span)
    nominal_pitch_moment = weight*(abs(com_x)+lateral_shift)
    pitch_moment = None if uncertainty is None else nominal_pitch_moment+weight*uncertainty
    if grip_mu:
        # Choose equal horizontal load sharing and allocate vertical load by roll equilibrium.
        normal_required = math.hypot(max_end_load,mass*acceleration/2)/grip_mu
    else:
        normal_required = None
    return {
        'assumptions': {
            'contact_span_m':span,'effective_grip_mu':grip_mu,
            'normal_capacity_per_end_N':normal_capacity,'pitch_moment_capacity_Nm':moment_capacity,
            'position_uncertainty_m':position_error,'residual_yaw_uncertainty_deg':yaw_error_deg,
            'uncertainty_scope':'post-registration residual bound; do not enter the already corrected crate yaw',
            'friction_distribution':'equal horizontal shares, vertical shares from roll equilibrium',
        },
        'weight_N':weight,
        'static_end_reactions_N':{'south':south,'north':north},
        'yaw_point_displacement_mm':None if yaw_displacement is None else 1000*yaw_displacement,
        'worst_position_bound_mm':None if uncertainty is None else 1000*uncertainty,
        'effective_com_shift_mm':1000*lateral_shift,
        'pitch_moment_required_Nm':pitch_moment,
        'nominal_pitch_moment_Nm':nominal_pitch_moment,
        'max_end_vertical_load_N':max_end_load,
        'normal_required_per_end_N':normal_required,
        'nonnegative_vertical_support':min(south,north)>=0 and abs(com_y)+lateral_shift<=span/2,
        'normal_capacity_sufficient':False if grip_mu==0 else None if normal_required is None or normal_capacity is None else normal_capacity>=normal_required,
        'moment_capacity_sufficient':None if moment_capacity is None or pitch_moment is None else moment_capacity>=pitch_moment,
        'rim_margin_after_uncertainty_mm':None if uncertainty is None else {'left':.4-1000*uncertainty,'right':.7-1000*uncertainty},
        'note':'Unknown residual uncertainty gives unknown robust margins. Negative margin means no guaranteed overlap under the supplied isotropic bound; it does not establish that every pose fails.',
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--position-error-mm',type=float,help='Post-registration position uncertainty bound.')
    parser.add_argument('--yaw-residual-deg','--yaw-error-deg',dest='yaw_error_deg',type=float,
                        help='Residual yaw uncertainty after applying the observed orientation.')
    parser.add_argument('--grip-mu',type=float,default=2.)
    parser.add_argument('--normal-capacity',type=float)
    parser.add_argument('--moment-capacity',type=float)
    parser.add_argument('--acceleration',type=float,default=.03)
    args=parser.parse_args()
    try:
        result=evaluate(position_error=None if args.position_error_mm is None else args.position_error_mm/1000,
                        yaw_error_deg=args.yaw_error_deg,grip_mu=args.grip_mu,
                        normal_capacity=args.normal_capacity,moment_capacity=args.moment_capacity,
                        acceleration=args.acceleration)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
