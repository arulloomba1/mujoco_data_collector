"""
Inverse Kinematics for SO100 Arm (MuJoCo)
=========================================
Requirements:
    - mujoco
    - numpy
    - scipy
    - Pillow

Usage:
    python so100_ik.py

This script provides a function to solve IK for the SO100 arm, given a target position and orientation.
"""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
import copy

# --- Arm joint names in order (from your so_arm100.xml) ---
SO100_JOINT_NAMES = [
    "so100_Rotation",    # 0
    "so100_Pitch",       # 1
    "so100_Elbow",       # 2
    "so100_Wrist_Pitch", # 3
    "so100_Wrist_Roll",  # 4
    "so100_Jaw"          # 5 (gripper, optional for IK)
]

# The end effector for IK is the moving part of the gripper:
#   'so100_Moving_Jaw' (the tip of the arm)
# All IK targets and Jacobians are computed for this body.

# --- User-specified joint limits for SO100 arm (first 5 joints) ---
JOINT_LIMITS_LOW = np.array([-2.2, -3.14, 0.0, -2.0, -3.14])
JOINT_LIMITS_UP  = np.array([ 2.2,  0.20, 3.14,  1.8,  3.14])

def get_arm_joint_indices(model):
    """Return the qpos indices for the SO100 arm joints (excluding free joints)."""
    indices = []
    for jname in SO100_JOINT_NAMES:
        j_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        indices.append(model.jnt_qposadr[j_id])
    return indices

def quat_error(target, current):
    """Quaternion error for orientation (returns 3-vector)."""
    # Both should be [w, x, y, z]
    # Convert to [x, y, z, w] for scipy if needed
    r_target = R.from_quat([target[1], target[2], target[3], target[0]])
    r_current = R.from_quat([current[1], current[2], current[3], current[0]])
    r_err = r_target * r_current.inv()
    return r_err.as_rotvec()

def so100_ik(
    model, data, 
    target_pos, 
    ee_body_name="so100_Moving_Jaw",
    max_steps=10000, tol=1e-4, damping=1e-2, step_size=0.2,
    point_down=True
):
    """
    IK for SO100 arm (arm joints only).
    If point_down is True, only constrain the EE z-axis to point down (not full orientation).
    """
    arm_joint_indices = get_arm_joint_indices(model)[:5]
    n_arm = len(arm_joint_indices)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    ee_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ee_body_name)

    qpos = data.qpos.copy()
    step = 0
    while True:
        mujoco.mj_forward(model, data)
        curr_pos = data.xpos[ee_body_id]
        pos_err = target_pos - curr_pos

        # Compute z-axis of EE in world frame
        ee_rot = data.xmat[ee_body_id].reshape(3, 3)
        ee_z = ee_rot[:, 2]  # third column is z-axis

        # Desired z-axis (down)
        z_down = np.array([0, 0, -1])
        orient_err = np.cross(ee_z, z_down)

        err = np.concatenate([pos_err, orient_err])

        if np.linalg.norm(err) < tol:
            # print(f"[IK] Converged in {step} steps. Final error norm: {np.linalg.norm(err):.6f}")
            break

        mujoco.mj_jacBody(model, data, jacp, jacr, ee_body_id)
        J = np.vstack([jacp, jacr])[:, arm_joint_indices]
        JTJ = J.T @ J + damping * np.eye(n_arm)
        dq = step_size * np.linalg.solve(JTJ, J.T @ err)

        qpos[arm_joint_indices] += dq
        # Clamp all arm joints
        for i, idx in enumerate(arm_joint_indices):
            qpos[idx] = np.clip(qpos[idx], model.jnt_range[idx, 0], model.jnt_range[idx, 1])
        data.qpos[:] = qpos
        step += 1
        if step >= max_steps:
            print(f"[IK] Did not converge after {max_steps} steps. Final error norm: {np.linalg.norm(err):.6f}")
            break
    return qpos.copy()

def get_above_cube_pose(
    model, data, cube_body='block_a', z_offset=0.20, ee_body_name="so100_Moving_Jaw",
    use_reference_orientation=True, target_quat=None, use_orientation=False
):
    """
    Returns a qpos that puts the end-effector (the moving jaw) directly above the cube, for any cube placement.
    z_offset: height above the top of the cube (meters)
    use_reference_orientation: if True, use the orientation from the reference qpos
    The end effector is the 'so100_Moving_Jaw' body (the moving part of the gripper).
    """
    # Get cube center
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cube_body)
    cube_center = data.xpos[cube_id]
    # Find the geom for the cube to get its size
    cube_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, cube_body)
    cube_size = model.geom_size[cube_geom_id][2]  # z half-extent

    # Target position: directly above the cube
    target_pos = cube_center + np.array([0, 0, cube_size + z_offset])

    # Target orientation
    if target_quat is not None:
        # Use the provided orientation
        pass  # already set
    elif use_reference_orientation:
        # Extract orientation from reference qpos
        arm_joint_indices = get_arm_joint_indices(model)[:5]
        ref_qpos = np.array([.53, -1.2, 1.1, 1.80, -.45])
        data.qpos[arm_joint_indices] = ref_qpos
        mujoco.mj_forward(model, data)
        ee_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ee_body_name)
        target_quat = data.xquat[ee_body_id].copy()
    else:
        # Use z-down orientation
        target_quat = np.array([0, 1, 0, 0])

    print("Target position above cube:", target_pos)
    print("Target orientation (quat):", target_quat)

    # Run IK
    qpos_result = so100_ik(
        model, data, target_pos, point_down=True
    )

    # Clamp to joint limits
    arm_joint_indices = get_arm_joint_indices(model)[:5]
    for i, idx in enumerate(arm_joint_indices):
        qpos_result[idx] = np.clip(qpos_result[idx], model.jnt_range[idx, 0], model.jnt_range[idx, 1])
    data.qpos[:] = qpos_result
    mujoco.mj_forward(model, data)

    # Debug: print resulting EE position
    ee_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ee_body_name)
    ee_pos = data.xpos[ee_body_id]
    pos_error = np.linalg.norm(ee_pos - target_pos)
    print("Resulting EE pos after IK:", ee_pos)
    print("Cube center:", cube_center)
    print(f"EE position error: {pos_error:.5f}")
    if pos_error > 0.02:
        print("[WARNING] IK solution is not close to the target position above the cube!")

    # Set the wrist pitch joint (index 3) to 1.8 and update simulation
    qpos_result[3] = 1.8
    data.qpos[arm_joint_indices] = qpos_result[arm_joint_indices]
    mujoco.mj_forward(model, data)
    print(data.qpos)

    return qpos_result

class SO100Robot:
    # DH parameters: [theta, d, a, alpha]
    DH_TABLE = [
        [0, 0.0542, 0.0304, np.pi / 2],
        [0, 0.0, 0.116, 0.0],
        [0, 0.0, 0.1347, 0.0],
        [0, 0.0, 0.0, -np.pi / 2],
        [0, 0.0609, 0.0, 0.0],
    ]
    # Use user-specified joint limits
    JOINT_LIMITS_LOW = JOINT_LIMITS_LOW
    JOINT_LIMITS_UP = JOINT_LIMITS_UP

    # World to base and n to tool transforms (from your code)
    WORLD_T_BASE = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, -0.0453],
        [0.0, 0.0, 1.0, 0.0647],
        [0.0, 0.0, 0.0, 1.0]
    ])
    N_T_TOOL = np.array([
        [0.0, 0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ])

    @staticmethod
    def from_dh_to_mech(q_dh):
        beta = np.deg2rad(14.45)
        q_mech = np.zeros_like(q_dh)
        q_mech[0] = q_dh[0]
        q_mech[1] = -q_dh[1] - beta
        q_mech[2] = -q_dh[2] + beta
        q_mech[3] = -q_dh[3] - np.pi / 2
        q_mech[4] = -q_dh[4] - np.pi / 2
        return q_mech

    @staticmethod
    def from_mech_to_dh(q_mech):
        beta = np.deg2rad(14.45)
        q_dh = np.zeros_like(q_mech)
        q_dh[0] = q_mech[0]
        q_dh[1] = -q_mech[1] - beta
        q_dh[2] = -q_mech[2] + beta
        q_dh[3] = -q_mech[3] - np.pi / 2
        q_dh[4] = -q_mech[4] - np.pi / 2
        return q_dh

    @staticmethod
    def check_joint_limits(q_mech):
        for i, q in enumerate(q_mech):
            if not (JOINT_LIMITS_LOW[i] <= q <= JOINT_LIMITS_UP[i]):
                raise ValueError(f"Joint {i+1} out of limits: {q} (limits: {JOINT_LIMITS_LOW[i]}, {JOINT_LIMITS_UP[i]})")

class SO100Kinematics:
    def __init__(self):
        self.robot = SO100Robot()

    def dh_matrix(self, dh, theta):
        _, d, a, alpha = dh
        ct, st = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(alpha), np.sin(alpha)
        return np.array([
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0, sa, ca, d],
            [0, 0, 0, 1]
        ])

    def forward_kinematics(self, q_dh):
        T = np.eye(4)
        for i in range(len(q_dh)):
            T = T @ self.dh_matrix(self.robot.DH_TABLE[i], q_dh[i])
        return self.robot.WORLD_T_BASE @ T @ self.robot.N_T_TOOL

    def inverse_kinematics(self, T_desired, q_init=None, use_orientation=True, k=0.8, n_iter=100):
        if q_init is None:
            q_init = np.zeros(5)
        q = copy.deepcopy(q_init)
        for _ in range(n_iter):
            T_current = self.forward_kinematics(q)
            err_lin = T_desired[:3, 3] - T_current[:3, 3]
            if use_orientation:
                R_current = T_current[:3, :3]
                R_desired = T_desired[:3, :3]
                err_ang = 0.5 * (
                    np.cross(R_current[:, 0], R_desired[:, 0]) +
                    np.cross(R_current[:, 1], R_desired[:, 1]) +
                    np.cross(R_current[:, 2], R_desired[:, 2])
                )
                error = np.concatenate((err_lin, err_ang))
            else:
                error = err_lin
            if np.linalg.norm(error) < 1e-5:
                break
            # Numerical Jacobian
            J = self.numerical_jacobian(q, T_current, use_orientation)
            J_pinv = np.linalg.pinv(J)
            q += k * (J_pinv @ error)
        return q

    def numerical_jacobian(self, q, T_current, use_orientation):
        eps = 1e-6
        J = []
        for i in range(len(q)):
            dq = np.zeros_like(q)
            dq[i] = eps
            T_eps = self.forward_kinematics(q + dq)
            d_lin = (T_eps[:3, 3] - T_current[:3, 3]) / eps
            if use_orientation:
                dR = T_eps[:3, :3] @ T_current[:3, :3].T
                d_ang = R.from_matrix(dR).as_rotvec() / eps
                J.append(np.concatenate([d_lin, d_ang]))
            else:
                J.append(d_lin)
        return np.array(J).T

def pose_to_homog(pos, quat):
    T = np.eye(4)
    T[:3, :3] = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
    T[:3, 3] = pos
    return T

# --- Example usage ---
if __name__ == "__main__":
    import pathlib

    # Load your environment
    model = mujoco.MjModel.from_xml_path(str(pathlib.Path(__file__).parent.joinpath('xml/sim_scene.xml')))
    data = mujoco.MjData(model)

    # Set a good reference qpos (your desired configuration)
    ref_qpos = np.array([.53, -1.2, 1.1, 1.80, -.45])
    arm_joint_indices = get_arm_joint_indices(model)[:5]
    data.qpos[arm_joint_indices] = ref_qpos
    mujoco.mj_forward(model, data)
    ee_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "so100_Moving_Jaw")
    ref_pos = data.xpos[ee_body_id].copy()
    ref_quat = data.xquat[ee_body_id].copy()
    print("Reference EE pos:", ref_pos)
    print("Reference EE quat:", ref_quat)

    # Reset to home before IK
    home_qpos = np.array([0, -3.14, 3.14, .87, 0])
    data.qpos[arm_joint_indices] = home_qpos
    mujoco.mj_forward(model, data)

    # Example: above the cube
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'block_a')
    print(cube_id)
    cube_center = data.xpos[cube_id]
    print("CENTER", cube_center)
    cube_center = np.array([-.0, -0.32 , 0.02])  # replace with your cube's center
    z_offset = 0.20  # <-- LIFT HIGHER
    z_offset_bin = 0.27
    target_pos = cube_center + np.array([0, 0, z_offset])

    qpos_phases = []  # Store qpos for each phase

    # Run IK from home pose, ignore orientation
    qpos_result = so100_ik(model, data, target_pos, point_down=True)
    data.qpos[arm_joint_indices] = qpos_result[arm_joint_indices]
    data.qpos[3] = 1
    data.qpos[4] = -1.7
    data.qpos[5] = .7
    mujoco.mj_forward(model, data)
    print(data.qpos)
    qpos_phases.append(data.qpos.copy())  # store qpos here

    # Show result
    renderer = mujoco.Renderer(model, 480, 640)
    renderer.update_scene(data, camera=3)
    import PIL.Image
    img = renderer.render()
    PIL.Image.fromarray(img).show()
    print("EE position after IK:", data.xpos[ee_body_id])
    print("Target position:", target_pos)
    print("Error:", np.linalg.norm(data.xpos[ee_body_id] - target_pos))
    

    curr_xpos = data.xpos[ee_body_id]

    target_xpos = cube_center + np.array([0.02, -0.02, 0.145])
    qpos_result = so100_ik(model, data, target_xpos, point_down=True)
    data.qpos[arm_joint_indices] = qpos_result[arm_joint_indices]
    data.qpos[3] = 1
    data.qpos[4] = -2
    data.qpos[5] = 1
    mujoco.mj_forward(model, data)
    print("EE position after IK:", data.xpos[ee_body_id])
    print(data.qpos)
    qpos_phases.append(data.qpos.copy())  # store qpos here
    renderer = mujoco.Renderer(model, 480, 640)
    renderer.update_scene(data, camera=2)
    img = renderer.render()
    PIL.Image.fromarray(img).show()

    data.qpos[5] = -.1
    mujoco.mj_forward(model, data)
    print("EE position after IK:", data.xpos[ee_body_id])
    print(data.qpos)
    qpos_phases.append(data.qpos.copy())  # store qpos here
    # renderer = mujoco.Renderer(model, 480, 640)
    # renderer.update_scene(data, camera=5)
    # img = renderer.render()
    # PIL.Image.fromarray(img).show()

    target_xpos = cube_center + np.array([0, 0, z_offset])
    qpos_result = so100_ik(model, data, target_xpos, point_down=True)
    data.qpos[arm_joint_indices] = qpos_result[arm_joint_indices]
    data.qpos[3] = 1
    data.qpos[5] = -.1
    mujoco.mj_forward(model, data)
    print("EE position after IK:", data.xpos[ee_body_id])
    print(data.qpos)
    qpos_phases.append(data.qpos.copy())  # store qpos here

    bin_center = np.array([.2, -0.25, 0.0])
    target_xpos = bin_center + np.array([0.03, -.04, z_offset_bin])
    qpos_result = so100_ik(model, data, target_xpos, point_down=True)
    data.qpos[arm_joint_indices] = qpos_result[arm_joint_indices]
    data.qpos[3] = 1.3
    data.qpos[5] = -.1
    mujoco.mj_forward(model, data)
    print("EE position after IK:", data.xpos[ee_body_id])
    print(data.qpos)
    qpos_phases.append(data.qpos.copy())  # store qpos here
    # renderer = mujoco.Renderer(model, 480, 640)
    # renderer.update_scene(data, camera=2)
    # img = renderer.render()
    # PIL.Image.fromarray(img).show()

    data.qpos[5] = .45
    mujoco.mj_forward(model, data)
    print("EE position after IK:", data.xpos[ee_body_id])
    print(data.qpos)
    qpos_phases.append(data.qpos.copy())  # store qpos here
    # renderer = mujoco.Renderer(model, 480, 640)
    # renderer.update_scene(data, camera=0)
    # img = renderer.render()
    # PIL.Image.fromarray(img).show()


    

    # Save all qpos phases to a txt file
    qpos_filename = "so100_phases_qpos.txt"
    np.savetxt(qpos_filename, np.array(qpos_phases), fmt='%.8f')
    print(f"Saved qpos for all phases to {qpos_filename}")



