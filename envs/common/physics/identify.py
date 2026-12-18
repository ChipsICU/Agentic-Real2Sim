"""Fit shared physical laws to measured observations and evaluate held-out data.

Never creates a dataset-release certificate: visual and coupled robot-contact
validation still have to be supplied. Parameter names refer to resolved model
parameters, so fitted values are reusable by replay and expert config loaders.
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

from envs.common.expert.interface import TASK_CONFIGS, task_config
from .profiles import resolved_model
from .hinge import required_hinge_effort
from .microwave import door_passive
from .insertion import InsertionResistance


def set_parameter(parameters, path, value):
    keys=path.split('.'); target=parameters
    for key in keys[:-1]: target=target[key]
    if keys[-1] not in target or not isinstance(target[keys[-1]],(float,int)):
        raise ValueError(f'Expected existing scalar parameter: {path}')
    target[keys[-1]]=float(value)


def predict(kind, parameters, data):
    if kind=='dry_friction_hinge':
        return required_hinge_effort(data['acceleration_rad_s2'],parameters['hinge_inertia_kg_m2'],
            parameters['effective_even_load_nm']['nominal'],parameters['effective_odd_resistance_nm']['nominal'],
            data['velocity_rad_s'])
    if kind=='latch_hinge':
        # Measured external generalized torque = I*qddot - passive torque.
        link=parameters['links']['door']; com=np.asarray(link['com_m'])
        inertia=link['inertia_diagonal_kg_m2'][2]+link['mass_kg']*np.dot(com[:2],com[:2])
        parameters=copy.deepcopy(parameters)
        parameters['door']['closing_peak_torque_nm']=parameters['door']['closing_peak_n']*parameters['door']['lever_arm_m']
        return np.asarray([inertia*a-door_passive(q,v,False,parameters)
            for q,v,a in zip(data['angle_rad'],data['velocity_rad_s'],data['acceleration_rad_s2'])])
    if kind=='axial_insertion':
        model=InsertionResistance(data['goal_m'],parameters['resistance_n'],parameters['mass_kg'],
                                  parameters['entry_gap_m'],float(data['physics_hz']))
        return np.asarray([model.force(p,v,c,bool(u))[2] for p,v,c,u in zip(
            data['position_m'],data['velocity_m_s'],data['contact_forces_n'],data['upright'])])
    raise ValueError(kind)


def fit(kind, parameters, training, held_out, bounds):
    """Fit explicit bounded scalars; independent trials must have distinct IDs."""
    if str(training['trial_id'])==str(held_out['trial_id']):
        raise ValueError('Training and held-out trial IDs must differ')
    if str(training['observation_source'])!='measured' or str(held_out['observation_source'])!='measured':
        raise ValueError('Fitting requires measured observations, not a supplied peak or simulated force')
    paths=list(bounds); initial=[]
    for path in paths:
        value=parameters
        for key in path.split('.'): value=value[key]
        initial.append(float(value))
    low,high=np.asarray([bounds[p] for p in paths]).T
    def fitted(x):
        values=copy.deepcopy(parameters)
        for path,value in zip(paths,x): set_parameter(values,path,value)
        return values
    result=least_squares(lambda x:predict(kind,fitted(x),training)-training['observed'],
                         initial,bounds=(low,high),loss='soft_l1')
    values=fitted(result.x)
    errors=predict(kind,values,held_out)-held_out['observed']
    rank=int(np.linalg.matrix_rank(result.jac))
    return dict(model=kind,parameters=values,fitted_parameters=dict(zip(paths,result.x.tolist())),
                optimizer_success=bool(result.success),identifiable=rank==len(paths),jacobian_rank=rank,
                held_out_rmse=float(np.sqrt(np.mean(errors**2))),
                held_out_max_error=float(np.max(np.abs(errors))),
                training_trial=str(training['trial_id']),held_out_trial=str(held_out['trial_id']),
                calibration_complete=False,
                remaining=['Coupled robot contact validation','Visual alignment validation'],
                units='newtons' if kind=='axial_insertion' else 'newton metres')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=TASK_CONFIGS,required=True)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--training',type=Path,required=True)
    parser.add_argument('--held-out',type=Path,required=True)
    parser.add_argument('--bounds',type=Path,required=True,help='JSON mapping scalar parameter paths to [min,max]')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); model=resolved_model(task_config(args.task,args.config))
    with np.load(args.training,allow_pickle=False) as training,np.load(args.held_out,allow_pickle=False) as held_out:
        report=fit(model['model'],model['parameters'],training,held_out,json.loads(args.bounds.read_text()))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__': main()
