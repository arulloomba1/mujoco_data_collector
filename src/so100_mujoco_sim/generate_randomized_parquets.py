import os
import pathlib
import time
import numpy as np
import mujoco
import pandas as pd
from huggingface_hub import upload_file, upload_folder
from so100_mujoco_sim.so100_ik import so100_ik, get_arm_joint_indices
import mediapy as media

# --- Config ---
N_EPISODES = 50
STEPS_PER_PHASE = 75
HF_REPO_ID = "arulloomba/so100_evaluation_new"  # Change if needed

# --- Paths ---
SCRIPT_DIR = pathlib.Path(__file__).parent
MODEL_PATH = SCRIPT_DIR / "xml/sim_scene.xml"
PARQUET_OUT_DIR = SCRIPT_DIR / "randomized_parquets"
PARQUET_OUT_DIR.mkdir(exist_ok=True)
VIDEO_ROOT = SCRIPT_DIR / "video_data"
VIDEO_ROOT.mkdir(exist_ok=True)

# --- Randomization bounds (meters) ---
CUBE_X_CENTER = .15
CUBE_Y_CENTER = -0.2
CUBE_Z = 0.013
CUBE_X_RANGE = (CUBE_X_CENTER - 0.1, CUBE_X_CENTER + 0.1)
CUBE_Y_RANGE = (CUBE_Y_CENTER - 0.1, CUBE_Y_CENTER + 0.1)
# BIN_X_CENTER = 0.02
# BIN_Y_CENTER = -0.25
# BIN_Z = 0.0
# BIN_X_RANGE = (BIN_X_CENTER - 0.14, BIN_X_CENTER + 0.14)
# BIN_Y_RANGE = (BIN_Y_CENTER - 0.1, BIN_Y_CENTER + 0.1)

# --- Names ---
CUBE_BODY = "block_a"
# BIN_BODY = "bin"

# --- Helper: set free joint pose ---
def set_body_pos(model, data, body_name, pos):
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    jnt_id = model.body_jntadr[body_id]
    if model.jnt_type[jnt_id] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"Body {body_name} does not have a free joint!")
    qpos_adr = model.jnt_qposadr[jnt_id]
    data.qpos[qpos_adr:qpos_adr+3] = pos
    mujoco.mj_forward(model, data)

def set_bin_pos(model, data, bin_body_name, pos):
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bin_body_name)
    model.body_pos[body_id][:3] = pos
    mujoco.mj_forward(model, data)

# --- Main loop ---
for ep in range(N_EPISODES):
    # Unique episode folder for video, use time-based name
    import datetime
    episode_name = f"episode_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{ep:03d}"
    video_out_dir = VIDEO_ROOT / "random_generated" / episode_name
    video_out_dir.mkdir(parents=True, exist_ok=True)

    # Load fresh model/data each time (to avoid side effects)
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    arm_joint_indices = get_arm_joint_indices(model)

    # Randomize cube position (on table)
    cube_x = np.random.uniform(*CUBE_X_RANGE)
    cube_y = np.random.uniform(*CUBE_Y_RANGE)
    cube_z = CUBE_Z # Table height for cube
    set_body_pos(model, data, CUBE_BODY, [cube_x, cube_y, cube_z])

    # Randomize bin position (fixed body, so update model.body_pos)
    # bin_x = np.random.uniform(*BIN_X_RANGE)
    # bin_y = np.random.uniform(*BIN_Y_RANGE)
    # bin_z = BIN_Z
    # set_bin_pos(model, data, BIN_BODY, [bin_x, bin_y, bin_z])

    # Get cube size from model (see so100_ik.py)
    cube_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, CUBE_BODY)
    cube_size = model.geom_size[cube_geom_id][2]  # z half-extent

    # Compute adjusted cube center for IK
    cube_center = np.array([cube_x, cube_y - .02, cube_z + .02])
    # bin_center = np.array([bin_x, bin_y, bin_z])

    # --- Always start at the specified initial joint angle state ---
    # mujoco.mj_resetData(model, data)
    initial_qpos = np.array([0, -3.14, 3.14, .87, 0, -0.20])
    data.qpos[:6] = initial_qpos
    mujoco.mj_forward(model, data)
    initial_qpos_full = data.qpos.copy()  # full-length qpos for interpolation

    # --- PHASES: above, grasp, closed, lift, bin, drop ---
    z_offset = 0.20
    # z_offset_bin = 0.27

    # 1. Above cube
    qpos_above = so100_ik(model, data, cube_center + np.array([0, 0, z_offset]), point_down=True)
    # qpos_above[3] = 1
    # qpos_above[4] = -2
    # qpos_above[5] = 1

    # 2. Grasp
    qpos_grasp = so100_ik(model, data, cube_center + np.array([0.04, -0.03, 0.145]), point_down=True)
    # qpos_grasp[3] = 1
    # qpos_grasp[4] = -2
    # qpos_grasp[5] = 1

    # 3. Close gripper (same as grasp, gripper closed)
    qpos_closed = qpos_grasp.copy()
    # qpos_closed[5] = -0.1

    # 4. Lift
    qpos_lift = so100_ik(model, data, cube_center + np.array([0, 0, z_offset]), point_down=True)
    # qpos_lift[3] = 1
    # qpos_lift[4] = -1.5
    # qpos_lift[5] = -0.1

    # 5. Move above bin (gripper closed)
    # qpos_bin = so100_ik(model, data, bin_center + np.array([0.01, -0.02, z_offset_bin]), point_down=True)
    # qpos_bin[3] = 1.3
    # qpos_bin[4] = -1.5
    # qpos_bin[5] = -0.1

    # 6. Drop (same position, gripper open)
    # qpos_drop = qpos_bin.copy()
    # qpos_drop[5] = 0.45

    # --- Sequence ---
    def make_full_qpos(arm_q):
        q = data.qpos.copy()
        q[:6] = arm_q[:6]
        return q

    phase_qpos = [
        make_full_qpos(qpos_above),
        make_full_qpos(qpos_grasp),
        make_full_qpos(qpos_closed),
        make_full_qpos(qpos_lift),
        # make_full_qpos(qpos_bin),
        # make_full_qpos(qpos_drop),
    ]
    phase_names = ["above", "grasp", "closed", "lift"]

    records = []
    sim_time = 0.0
    dt = 0.01
    frame_index = 0

    # Video recording setup
    frames = []
    renderer = mujoco.Renderer(model, 480, 640)
    # Select a random camera for this episode
    camera_id = np.random.randint(0, model.ncam)
    print(f"[Episode {ep+1}/{N_EPISODES}] Using camera {1}")
    factor = 1.75

    # Interpolate from initial_qpos_full to first phase
    current_qpos = initial_qpos_full.copy()
    for i, target_qpos in enumerate(phase_qpos):
        for t in range(STEPS_PER_PHASE):
            interp = factor*(t + 1) / STEPS_PER_PHASE
            target = current_qpos + (target_qpos - current_qpos) * interp
            data.ctrl[:6] = target[:6]
            mujoco.mj_step(model, data)
            renderer.update_scene(data, camera=1)
            frame = renderer.render()
            frames.append(frame)
            records.append({
                "sequence.observation.state": data.qpos[arm_joint_indices].copy(),
                "sequence.timestamp": float(sim_time),
                "frame_index": frame_index,
                "episode_index": ep,
                "index": frame_index,
                "task_index": 0,
                "action": target[arm_joint_indices].copy(),
                # "cube_pos": [cube_x, cube_y, cube_z],
                # "bin_pos": [bin_x, bin_y, bin_z],
            })
            frame_index += 1
            sim_time += dt
        current_qpos = target_qpos.copy()

    # Optionally: interpolate back to initial_qpos_full (return to home)
    # for t in range(STEPS_PER_PHASE):
    #     interp = factor*(t + 1) / STEPS_PER_PHASE
    #     target = current_qpos + (initial_qpos_full - current_qpos) * interp
    #     data.ctrl[:6] = target[:6]
    #     mujoco.mj_step(model, data)
    #     renderer.update_scene(data, camera=camera_id)
    #     frame = renderer.render()
    #     frames.append(frame)
    #     records.append({
    #         "sequence.observation.state": data.qpos[arm_joint_indices].copy(),
    #         "sequence.timestamp": float(sim_time),
    #         "frame_index": frame_index,
    #         "episode_index": ep,
    #         "index": frame_index,
    #         "task_index": 0,
    #         "action": target[arm_joint_indices].copy(),
    #         "cube_pos": [cube_x, cube_y, cube_z],
    #         "bin_pos": [bin_x, bin_y, bin_z],
    #     })
    #     frame_index += 1
    #     sim_time += dt

    # Save video
    video_path = video_out_dir / "arm_move_cam0.mp4"
    media.write_video(str(video_path), frames, fps=30)
    print(f"[Episode {ep+1}/{N_EPISODES}] Saved video to {video_path}")

    # Save parquet
    df = pd.DataFrame(records)
    df["sequence.observation.state"] = df["sequence.observation.state"].apply(lambda x: x.tolist())
    df["action"] = df["action"].apply(lambda x: x.tolist())
    parquet_out_dir = PARQUET_OUT_DIR / "randomized_parquets"
    parquet_out_dir.mkdir(exist_ok=True)
    parquet_path = parquet_out_dir / f"{episode_name}.parquet"
    df.to_parquet(parquet_path, index=False)
    print(f"[Episode {ep+1}/{N_EPISODES}] Saved {parquet_path}")

    # Accumulate for matching, but do not upload yet
    # (No upload logic here)

print(f"[Episode {ep+1}/{N_EPISODES}] Saved {parquet_path}")

# --- Upload all videos and parquets to Hugging Face at the end as a single commit ---
print("\nUploading all episodes and parquets as a single commit to Hugging Face...")
# The parent directory should contain both 'random_generated' and 'randomized_parquets' folders
parent_dir = SCRIPT_DIR
upload_folder(
    repo_id=HF_REPO_ID,
    folder_path=str(parent_dir),
    repo_type="dataset",
    path_in_repo="",  # Upload to repo root
    commit_message=f"Upload {N_EPISODES} episodes and parquets ({time.strftime('%Y-%m-%d %H:%M:%S')})"
)
print(f"All episodes and parquets uploaded as a single commit to https://huggingface.co/datasets/{HF_REPO_ID}/tree/main/")

print("All episodes complete.") 