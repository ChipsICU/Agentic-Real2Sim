"""Plot the selected physical replays using status.json as the single index."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root=Path(__file__).resolve().parents[1]/'data/replays'
    status=json.loads((root/'status.json').read_text())
    fig, axes=plt.subplots(3,2,figsize=(12,10),layout='constrained')
    labels={'close_microwave':'Microwave', 'close_laptop_left':'Laptop / left',
            'close_laptop_right':'Laptop / right', 'peg_insertion':'Insertion'}
    panels={'close_microwave':axes[0,0], 'close_laptop_left':axes[1,0],
            'close_laptop_right':axes[1,1], 'peg_insertion':axes[2,0]}
    for name,case in status['cases'].items():
        folder=root/case['episode']
        with np.load(folder/'trajectory.npz') as sim, np.load(folder/'observations.npz') as obs:
            ax=panels[name]
            if 'angle_rad' in obs:
                ax.plot(obs['time_s'],np.rad2deg(obs['angle_rad']),'--',color='#888',label='Rough annotation (diagnostic)')
                ax.plot(sim['time_s'],np.rad2deg(sim['object_angle_rad']),color='#1261a0',label='Physical replay')
                ax.set_ylabel('Opening angle (degrees)')
            else:
                goal=obs['position_m'][-1,2]
                ax.plot(sim['time_s'],1000*(sim['object_position_m'][:,2]-goal),color='#1261a0',label='Physical replay')
                ax.set_ylabel('Height above seated (mm)')
            ax.set_title(f'{labels[name]} / {case["status"]}')
            ax.legend(fontsize=8)
            if name in ('close_microwave','peg_insertion'):
                report=json.loads((folder/'report.json').read_text())
                settings=report['config']['replay']['force_calibration']
                signal=sim['robot_contact_torque_world_nm'][:,2]/settings['lever_arm_m'] if name=='close_microwave' else -sim['robot_contact_force_world_n'][:,2]
                ax=axes[0,1] if name=='close_microwave' else axes[2,1]
                ax.plot(sim['time_s'],np.maximum(signal,0),color='#1261a0')
                target=settings['peak_n'];tol=target*settings.get('relative_tolerance',.1)
                ax.axhline(target,color='#b74729',ls='--',label=f'Target peak {target:g} N')
                ax.axhspan(target-tol,target+tol,alpha=.12,color='#4b7f52')
                ax.set(title=labels[name]+' / contact force',ylabel='Force (N)')
                ax.legend(fontsize=8)
    for ax in axes.ravel():
        ax.set_xlabel('HDF5 source time (s)');ax.grid(alpha=.2)
    fig.suptitle('HDF5-timed physical replay; visual annotations are diagnostic',fontsize=13)
    fig.savefig(root/'validation_summary.png',dpi=160)
    fig.savefig(root/'validation_summary.pdf')
    plt.close(fig)


if __name__=='__main__':
    main()
