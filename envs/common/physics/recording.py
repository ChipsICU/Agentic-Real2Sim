"""Robot inverse dynamics and observation-model fits for recorded motion.

These fits retain explicit peak priors and are not independent calibration.
"""
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter
from robots.split_aloha.paths import PIPER_XML as XML
from .contact import MODEL_NAME, contact_force


def kinematics(q, fps):
    model = mj.MjModel.from_xml_path(str(XML))
    # The supplied Menagerie model enables perfect gravity compensation. Disable
    # it for identification, otherwise inverse dynamics would miss the load.
    model.body_gravcomp[:] = 0
    model.geom_contype[:] = 0
    model.geom_conaffinity[:] = 0
    model.dof_frictionloss[:] = 0
    data = mj.MjData(model)
    tool = model.body("link6").id
    n = len(q)
    velocity = savgol_filter(q[:, :6], 15, 3, deriv=1, delta=1/fps, axis=0)
    acceleration = savgol_filter(q[:, :6], 15, 3, deriv=2, delta=1/fps, axis=0)
    pose = np.zeros((n, model.nbody, 4, 4))
    tip, jac, inv, gravity = [], [], [], []
    for i in range(n):
        data.qpos[:] = np.r_[q[i, :6], q[i, 6]/2, -q[i, 6]/2]
        data.qvel[:] = 0
        data.qacc[:] = 0
        mj.mj_forward(model, data)
        pose[i, :, :3, :3] = data.xmat.reshape(-1, 3, 3)
        pose[i, :, :3, 3] = data.xpos
        pose[i, :, 3, 3] = 1
        p = data.xpos[tool] + data.xmat[tool].reshape(3, 3) @ [0, 0, .13503]
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mj.mj_jac(model, data, jp, jr, p, tool)
        tip.append(p); jac.append(jp[:, :6]); gravity.append(data.qfrc_bias[:6].copy())
        data.qvel[:6] = velocity[i]
        data.qacc[:6] = acceleration[i]
        mj.mj_inverse(model, data)
        inv.append(data.qfrc_inverse[:6].copy())
    return dict(tip=np.asarray(tip), jac=np.asarray(jac), inverse=np.asarray(inv),
                gravity=np.asarray(gravity), velocity=velocity, acceleration=acceleration,
                joint_q=np.asarray(q[:, :6]).copy(),
                poses=pose, body_names=[model.body(i).name for i in range(model.nbody)])


def free_effort_fit(kin, effort, free):
    """Low dimensional physical regressors; alternating held-out free samples."""
    n = len(effort)
    prediction = np.empty_like(effort[:, :6])
    coefficients = []
    holdout = free & (np.arange(n) % 5 == 0)
    train = free & ~holdout
    for j in range(6):
        # Dahl friction memory persists at zero velocity, unlike sign(qdot).
        # Integrating dq avoids frame-rate-dependent relaxation at rest.
        memory=np.zeros(n)
        displacement=np.diff(kin["joint_q"][:,j],prepend=kin["joint_q"][0,j])
        for i,dq in enumerate(displacement):
            old=memory[i-1] if i else 0.
            memory[i]=np.sign(dq)+(old-np.sign(dq))*np.exp(-abs(dq)/.015)
        X = np.column_stack([kin["inverse"][:, j], kin["velocity"][:, j],
                             np.tanh(kin["velocity"][:, j]/.04), np.ones(n),memory])
        fit = least_squares(lambda b: (X[train]@b-effort[train,j]),
                            [.25, .02, .02, 0,.02], loss="soft_l1", f_scale=.08,
                            bounds=([0, -2, -2, -2,-2], [3, 2, 2, 2,2]))
        prediction[:, j] = X @ fit.x
        coefficients.append(fit.x)
    return prediction, coefficients, holdout


def fit_contact(tip, jac, effort, baseline, fps, press, peak):
    """Kelvin--Voigt normal contact; positive compression and optional damping.

    The scale to the source effort is identified independently per joint. No
    force-sensor trace exists: `peak` fixes the stiffness scale, not a validation.
    """
    z = savgol_filter(tip[:, 2], 11, 3)
    zdot = savgol_filter(tip[:, 2], 11, 3, deriv=1, delta=1/fps)
    target = effort[:, :6] - baseline
    # Upward environment force reduces required motor torque by J^T F.
    J = -jac[:, 2, :]
    active = np.arange(len(z))
    mask = (active >= press[0]) & (active <= press[1])
    def waveform(params):
        z0, damping_ratio = params
        raw = contact_force(z0, z, zdot, 1., damping_ratio) * mask
        return raw / max(raw.max(), 1e-12) * peak
    def regress(force):
        A = J*force[:, None]
        gain = np.sum(A[mask]*target[mask], axis=0)/(np.sum(A[mask]**2,axis=0)+.05)
        gain = np.clip(gain, 0, 2)
        return A*gain, gain
    # q1 and q6 cannot observe a vertical load; do not divide by tiny Jacobians.
    selected = np.array([1, 2, 4])
    def residual(params):
        pred, gain = regress(waveform(params))
        return (pred[mask][:, selected]-target[mask][:, selected]).ravel()
    fit = least_squares(residual, [z[press[0]], .01],
                        bounds=([z[mask].min()+.001,0], [z[mask].max()+.01,.2]),
                        loss="soft_l1", f_scale=.15)
    force = waveform(fit.x)
    delta, gain = regress(force)
    raw_peak = np.max(contact_force(fit.x[0], z, zdot, 1., fit.x[1]) * mask)
    return force, baseline+delta, dict(
        model=MODEL_NAME,
        contact_plane_tool_tip_base_z_m=float(fit.x[0]),
        stiffness_n_m=peak/raw_peak, damping_ns_m=peak/raw_peak*fit.x[1],
        effort_per_joint_output_nm=gain,
        force_peak_source="user-provided calibration constraint; not independent measurement",
        force_peak_n=float(force.max()), peak_frame=int(force.argmax()),
        onset_frame=int(np.flatnonzero(force>0)[0]),
        press_window_frames=press,
    )

