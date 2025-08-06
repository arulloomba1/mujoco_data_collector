import pathlib
import os
import datetime
import mujoco
import numpy as np
import qtawesome as qta
from PySide6.QtCore import QSettings, Qt, Signal, Slot, QSize
from PySide6.QtGui import QGuiApplication, QFont
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QGroupBox,
    QHBoxLayout, QLabel, QLayout, QLineEdit,
    QMainWindow, QMessageBox, QPushButton,
    QSlider, QVBoxLayout, QWidget
)
import pandas as pd
import pyarrow as pa
from huggingface_hub import upload_folder, upload_file

from so100_mujoco_sim.arm_control import (
    Joint,
    joints_from_model,
    PlaybackRecordState
)
from so100_mujoco_sim.mujoco_viewport import Viewport
from so100_mujoco_sim.update_thread import UpdateThread


class JointWidget(QWidget):
    """
    Wraps up the joint name and slider in a single widget.
    Two position values are displayed, the set position and
    the actual position from the simulation.
    """

    joint_position_changed = Signal(Joint, float)

    def __init__(self, joint: Joint) -> None:
        super().__init__()
        self.joint = joint
        self.actual_position: float = 0.0
        layout = QVBoxLayout()
        layout.setContentsMargins(0,0,0,0)
        layout.setSpacing(0)
        name_label = QLabel(self.joint.name)
        self.actual_value_label = QLabel("0.0")
        self.actual_value_label.setStyleSheet("color: #888")
        self.actual_value_label.setMinimumWidth(40)
        self.value_label = QLabel("0.0")
        self.value_label.setStyleSheet("color: #cccccc")
        self.value_label.setMinimumWidth(40)
        label_layout = QHBoxLayout()
        label_layout.addWidget(name_label)
        label_layout.addStretch()
        
        label_layout.addWidget(self.value_label)
        label_layout.addWidget(self.actual_value_label)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(self.joint.range[0] * 1000)
        self.slider.setMaximum(self.joint.range[1] * 1000)
        self.slider.setValue(0)
        self.slider.valueChanged.connect(self._changed)
        layout.addLayout(label_layout)
        layout.addWidget(self.slider)
        self.setLayout(layout)

    def setValue(self, val: float):
        self.slider.setValue(val * 1000)

    def _changed(self, value: int) -> None:
        self.value_label.setText("{:.2f}".format(value / 1000.0))
        self.joint_position_changed.emit(self.joint, value / 1000.0)

    def set_actual_position(self, position: float) -> None:
        self.actual_value_label.setText("{:.2f}".format(position))


class Window(QMainWindow):
    """
    Main window for the application
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        super().__init__()

        # Initialize QSettings for saving and restoring values
        self.settings = QSettings("lh", "So100MujocoSim")

        self.model = model
        self.data = data
        from so100_mujoco_sim.arm_control import joints_from_model
        self.joints = joints_from_model(self.model)
        self.cam = self.create_free_camera()
        self.opt = mujoco.MjvOption()
        self.scn = mujoco.MjvScene(self.model, maxgeom=10000)
        self.scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
        self.scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = True
        self.viewport = Viewport(self.model, self.data, self.cam, self.opt, self.scn)
        self.viewport.setScreenScale(QGuiApplication.instance().primaryScreen().devicePixelRatio())

        layout = QHBoxLayout()
        layout.setSpacing(0)
        w = QWidget()
        w.setLayout(layout)
        self.setCentralWidget(w)

        self.th = UpdateThread(self.model, self.data, self)
        self.th.update_ui_joint_values.connect(self._update_ui_joint_values)
        self.th.update_controller_enabled_states.connect(self._update_controllers_enabled)
        self.th.update_primary_controller.connect(self._primary_controller_changed)
        self.th.update_ui_recorded_steps.connect(self._update_playback_recorded_steps)
        self.th.warning.connect(self.show_warning_dialog)

        layout_right_side = QVBoxLayout()
        layout_right_side.setSpacing(8)
        layout_robot_controls = QVBoxLayout()
        self.joint_widgets: list[JointWidget] = []
        layout_robot_controls.addLayout(self.create_right_side_control())
        layout_right_side.addLayout(layout_robot_controls)
        layout_right_side.setContentsMargins(8,8,8,8)
        layout.addWidget(QWidget.createWindowContainer(self.viewport))
        layout.addLayout(layout_right_side)
        layout.setContentsMargins(0,0,0,0)
        layout.setStretch(0,1)

        self.resize(900, 600)

        self.th.start()

        # Restore saved settings
        self.restore_settings()

        self.statusBar().showMessage(
            f"Ready",
            1000
        )

    @Slot(list)
    def _update_ui_joint_values(self, joint_vals: list):
        for i, jw in enumerate(self.joint_widgets):
            jw.setValue(joint_vals[i])

    def _set_enable_ui_joint_controls(self, enabled: bool):
        for jw in self.joint_widgets:
            jw.slider.setEnabled(enabled)

    @Slot(str)
    def _primary_controller_changed(self, name: str):
        # disable or enable the joint controls depending on if the UI controller
        # is primary
        # should probably get this name from the controller itself
        self._set_enable_ui_joint_controls(name == "User Interface")

        self.statusBar().showMessage(
            f"Now controlling with {name}",
            2000
        )

    def _create_config_group(self) -> QGroupBox:
        # Add the Config group box
        config_layout = QVBoxLayout()
        config_layout.setSpacing(8)

        # Calibration folder selection
        calibration_layout_v = QVBoxLayout()
        calibration_layout_v.setSpacing(0)
        calibration_layout_v.addWidget(QLabel("LeRobot Calibration Folder:"))
        calibration_layout = QHBoxLayout()
        calibration_layout.setSpacing(4)
        self.calibration_folder_edit = QLineEdit()
        self.calibration_folder_edit.setPlaceholderText("Select folder...")
        calibration_folder_open_icon = qta.icon("fa6.folder-open")
        calibration_button = QPushButton(calibration_folder_open_icon, "")
        calibration_button.clicked.connect(self._select_calibration_folder)
        calibration_layout.addWidget(self.calibration_folder_edit)
        calibration_layout.addWidget(calibration_button)
        calibration_layout_v.addLayout(calibration_layout)

        # USB port field
        usb_port_layout = QVBoxLayout()
        usb_port_layout.setSpacing(0)
        usb_port_label = QLabel("USB Port:")
        usb_port_layout.addWidget(usb_port_label)
        self.usb_port_edit = QLineEdit()
        self.usb_port_edit.setPlaceholderText("Enter USB port...")
        usb_port_layout.addWidget(self.usb_port_edit)
        config_layout.addLayout(usb_port_layout)
        config_layout.addLayout(calibration_layout_v)

        config_group = QGroupBox("Config")
        config_group.setLayout(config_layout)
        return config_group

    def _create_robot_control_group(self) -> QGroupBox:
        control_layout = QVBoxLayout()
        # Add the Robot Control group box
        for joint in self.joints:
            widget = JointWidget(joint)
            widget.joint_position_changed.connect(self._joint_position_changed)
            control_layout.addWidget(widget)
            self.joint_widgets.append(widget)
        control_layout.addStretch()

        # reset_button = QPushButton("Reset")
        # reset_button.clicked.connect(self.reset_simulation)
        # control_layout.addWidget(reset_button)

        robot_control_group = QGroupBox("Robot Control")
        robot_control_group.setLayout(control_layout)
        robot_control_group.setMinimumWidth(300)

        return robot_control_group

    def _create_playback_and_record_group(self) -> QGroupBox:
        # Add the Playback and Record group box
        layout = QVBoxLayout()
        layout.setSpacing(8)

        controls_layout = QHBoxLayout()
        controls_layout.setSpacing(4)
        record_icon = qta.icon('mdi.record', options=[{'color': 'red'}])
        self.record_button = QPushButton(record_icon, "")
        self.record_button.setIconSize(QSize(38, 38))
        self.record_button.clicked.connect(
            lambda: self._playback_record_button_clicked(PlaybackRecordState.RECORDING)
        )

        play_icon = qta.icon('mdi.play', options=[{'color': 'green'}])
        self.play_button = QPushButton(play_icon,"")
        self.play_button.setIconSize(QSize(38, 38))
        self.play_button.clicked.connect(
            lambda: self._playback_record_button_clicked(PlaybackRecordState.PLAYING)
        )

        stop_icon = qta.icon('mdi.stop')
        self.stop_button = QPushButton(stop_icon, "")
        self.stop_button.setIconSize(QSize(38, 38))
        self.stop_button.clicked.connect(
            lambda: self._playback_record_button_clicked(PlaybackRecordState.STOPPED)
        )

        steps_layout = QVBoxLayout()
        steps_layout.setSpacing(0)
        steps_layout.addWidget(QLabel("Step:"))
        self.playback_steps_edit = QLineEdit()
        self.playback_steps_edit.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.playback_steps_edit.setMaximumWidth(100)
        self.playback_steps_edit.setEnabled(False)
        self.playback_steps_edit.setText("0/0")
        text_font = QFont("monospace")
        text_font.setStyleHint(QFont.StyleHint.Monospace) 
        self.playback_steps_edit.setFont(text_font)
        steps_layout.addWidget(self.playback_steps_edit)

        controls_layout.addWidget(self.record_button)
        controls_layout.addWidget(self.play_button)
        controls_layout.addWidget(self.stop_button)
        controls_layout.addStretch()
        controls_layout.addLayout(steps_layout)
        layout.addLayout(controls_layout)

        playback_file_layout = QVBoxLayout()
        playback_file_layout.setSpacing(0)
        playback_file_layout.addWidget(QLabel("Playback File:"))
        playback_file_edit_layout = QHBoxLayout()
        playback_file_edit_layout.setSpacing(4)

        self.playback_file_load = QPushButton("Load")
        self.playback_file_load.setMaximumWidth(50)
        self.playback_file_load.clicked.connect(self._load_playback_file)
        self.playback_file_save = QPushButton("Save")
        self.playback_file_save.setMaximumWidth(50)
        self.playback_file_save.clicked.connect(self._save_playback_file)

        self.playback_file_edit = QLineEdit()
        self.playback_file_edit.setPlaceholderText("Select file...")
        playback_file_open_icon = qta.icon("fa6.folder-open")
        playback_file_button = QPushButton(playback_file_open_icon, "")
        playback_file_button.clicked.connect(self._select_playback_file)
        
        playback_file_edit_layout.addWidget(self.playback_file_load)
        playback_file_edit_layout.addWidget(self.playback_file_save)
        playback_file_edit_layout.addWidget(self.playback_file_edit)
        playback_file_edit_layout.addWidget(playback_file_button)
        playback_file_edit_layout.setStretch(2,1)
        playback_file_layout.addLayout(playback_file_edit_layout)
        layout.addLayout(playback_file_layout)

        self._update_playback_record_buttons(PlaybackRecordState.STOPPED)

        group = QGroupBox("Playback and Record")
        group.setLayout(layout)
        return group

    def _save_playback_file(self):
        file_path = self.playback_file_edit.text()
        if file_path:
            self.th.save_playback_file(file_path)

            self.statusBar().showMessage(
                f"Playback file '{os.path.basename(file_path)}' saved successfully.",
                2000
            )

    def _load_playback_file(self):
        file_path = self.playback_file_edit.text()
        if file_path:
            if not pathlib.Path(file_path).is_file():
                self.show_warning_dialog(
                    "File Not Found",
                    f"The file '{file_path}' does not exist. Please select a valid file."
                )
                return
            self.th.load_playback_file(file_path)
            self.statusBar().showMessage(
                f"Playback file '{os.path.basename(file_path)}' loaded successfully.",
                2000
            )
        self.th.set_playback_record_state(PlaybackRecordState.STOPPED)

    def _update_playback_record_buttons(self, state: PlaybackRecordState) -> None:
        if state == PlaybackRecordState.RECORDING:
            self.record_button.setEnabled(False)
            self.play_button.setEnabled(False)
            self.stop_button.setEnabled(True)
        elif state == PlaybackRecordState.PLAYING:
            self.record_button.setEnabled(False)
            self.play_button.setEnabled(False)
            self.stop_button.setEnabled(True)
        else:
            self.record_button.setEnabled(True)
            self.play_button.setEnabled(True)
            self.stop_button.setEnabled(False)

    def _playback_record_button_clicked(self, state: PlaybackRecordState) -> None:
        self._update_playback_record_buttons(state)
        self.th.set_playback_record_state(state)
        if state == PlaybackRecordState.PLAYING:
            playback_record_controller_index = self.controller_dropdown.findText("Playback/Record")
            self.controller_dropdown.setCurrentIndex(playback_record_controller_index)

    def _update_playback_recorded_steps(self, steps: int, current_step: int) -> None:
        self.playback_steps_edit.setText(f"{current_step}/{steps}")

    def _select_playback_file(self):
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Select or Create Playback File",
            "",
            "CSV Files (*.csv);;All Files (*)"
        )
        if file_path:
            self.playback_file_edit.setText(file_path)

    def create_right_side_control(self) -> QLayout:
        self.connect_button = QPushButton("Connect")
        self.connect_button.clicked.connect(self._connect_robot)

        # --- Camera selection dropdown ---
        camera_layout = QHBoxLayout()
        camera_layout.setSpacing(4)
        camera_layout.addWidget(QLabel("Camera view:"))
        self.camera_names = ["Free"] + [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(self.model.ncam)]
        self.camera_dropdown = QComboBox()
        self.camera_dropdown.addItems(self.camera_names)
        self.camera_dropdown.setCurrentIndex(0)
        self.selected_camera_id = 0
        self.camera_dropdown.currentIndexChanged.connect(self._set_camera_view)
        camera_layout.addWidget(self.camera_dropdown)
        camera_layout.setStretch(1,1)

        # --- Camera parameter sliders ---
        self.camera_param_group = QGroupBox("Camera Parameters")
        camera_param_layout = QVBoxLayout()
        self.camera_param_group.setLayout(camera_param_layout)
        self.camera_param_group.setVisible(False)

        # Position sliders
        self.cam_pos_sliders = []
        for i, label in enumerate(["X", "Y", "Z"]):
            hl = QHBoxLayout()
            hl.addWidget(QLabel(label))
            slider = QSlider(Qt.Horizontal)
            slider.setMinimum(-200)
            slider.setMaximum(200)
            slider.setSingleStep(1)
            slider.setValue(0)
            slider.valueChanged.connect(lambda val, idx=i: self._on_cam_pos_slider(idx, val))
            hl.addWidget(slider)
            self.cam_pos_sliders.append(slider)
            camera_param_layout.addLayout(hl)

        # Orientation sliders (Euler angles in degrees)
        self.cam_euler_sliders = []
        for i, label in enumerate(["Yaw", "Pitch", "Roll"]):
            hl = QHBoxLayout()
            hl.addWidget(QLabel(label))
            slider = QSlider(Qt.Horizontal)
            slider.setMinimum(-180)
            slider.setMaximum(180)
            slider.setSingleStep(1)
            slider.setValue(0)
            slider.valueChanged.connect(lambda val, idx=i: self._on_cam_euler_slider(idx, val))
            hl.addWidget(slider)
            self.cam_euler_sliders.append(slider)
            camera_param_layout.addLayout(hl)

        # Print button
        self.print_cam_btn = QPushButton("Print Camera Params")
        self.print_cam_btn.clicked.connect(self._print_current_camera_params)
        camera_param_layout.addWidget(self.print_cam_btn)

        # Dropdown for selecting the primary controller
        controller_layout = QHBoxLayout()
        controller_layout.setSpacing(4)
        controller_layout.addWidget(QLabel("Control with:"))
        self.controller_dropdown = QComboBox()
        self.controller_dropdown.addItems(self.th.get_controller_names())
        self.controller_dropdown.setCurrentIndex(self.th.get_primary_controller_index())
        self.controller_dropdown.currentIndexChanged.connect(self._set_primary_controller)
        self._update_controllers_enabled()
        controller_layout.addWidget(self.controller_dropdown)
        controller_layout.setStretch(1,1)

        robot_control_layout = QVBoxLayout()
        robot_control_layout.setContentsMargins(0,0,0,0)
        robot_control_layout.addWidget(self._create_robot_control_group())

        layout = QVBoxLayout()
        layout.setSpacing(12)
        layout.addWidget(self._create_config_group())
        layout.addWidget(self.connect_button)
        layout.addLayout(camera_layout)
        layout.addWidget(self.camera_param_group)
        layout.addLayout(controller_layout)
        layout.addLayout(robot_control_layout)
        layout.addWidget(self._create_playback_and_record_group())
        return layout

    def _update_controllers_enabled(self):
        controllable_controllers = self.th.get_controllable_controllers()
        for i, c in enumerate(controllable_controllers):
            self.controller_dropdown.model().item(i).setEnabled(c)

        for i, c in enumerate(self.th.get_controller_names()):
            if c == "Robot" and controllable_controllers[i]:
                # the robot controller is enabled, therefore the robot is connected
                # and we should disable the connect button (connecting twice breaks
                # things)
                self.connect_button.setText("Connected")
                self.connect_button.setEnabled(False)

                self.statusBar().showMessage(
                    f"so100 connected",
                    2000
                )

    def _select_calibration_folder(self):
        folder_path = QFileDialog.getExistingDirectory(self, "Select Calibration Folder")
        if folder_path:
            self.calibration_folder_edit.setText(folder_path)

    def _set_primary_controller(self, index: int):
        """
        Sets the selected ArmController as the primary controller.
        """
        self.th.set_primary_controller_index(index)

    def restore_settings(self):
        """Restore saved settings for calibration folder and USB port."""
        calibration_folder = self.settings.value("calibration_folder", "")
        usb_port = self.settings.value("usb_port", "")
        playback_file = self.settings.value("playback_file", "")

        self.calibration_folder_edit.setText(calibration_folder)
        self.usb_port_edit.setText(usb_port)
        self.playback_file_edit.setText(playback_file)

    def closeEvent(self, event):
        """Save settings when the application is closed."""
        self.settings.setValue("calibration_folder", self.calibration_folder_edit.text())
        self.settings.setValue("usb_port", self.usb_port_edit.text())
        self.settings.setValue("playback_file", self.playback_file_edit.text())
        super().closeEvent(event)

    def _joint_position_changed(self, joint: Joint, position: float) -> None:
        self.th.set_joint_position(joint.name, position)

    def show_warning_dialog(self, title: str, message: str) -> None:
        """
        Displays a warning dialog with the given title and message.

        :param title: The title of the warning dialog.
        :param message: The warning message to display.
        """
        warning_dialog = QMessageBox(self)
        warning_dialog.setIcon(QMessageBox.Icon.Warning)
        warning_dialog.setWindowTitle(title)
        warning_dialog.setText(message)
        warning_dialog.setStandardButtons(QMessageBox.Ok)
        warning_dialog.exec()

    def _connect_robot(self):
        calibration_folder = self.calibration_folder_edit.text()
        usb_port = self.usb_port_edit.text()

        if calibration_folder.strip() == "":
            self.show_warning_dialog(
                "Calibration File Error",
                "Please select a calibration file."
            )
            return
        if usb_port.strip() == "":
            self.show_warning_dialog(
                "USB Port Error",
                "Please enter a USB port."
            )
            return
        # Check if the calibration file exists
        if not pathlib.Path(calibration_folder).exists():
            self.show_warning_dialog(
                "Calibration File Error",
                f"Calibration file '{calibration_folder}' does not exist."
            )
            return

        self.th.connect_real_robot(usb_port, calibration_folder)

    def create_free_camera(self):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.fixedcamid = -1
        cam.lookat = np.array([ 0.0 , 0.0 , 0.0 ])
        cam.distance = self.model.stat.extent * 1.5
        cam.elevation = -25
        cam.azimuth = 45
        return cam

    def reset_simulation(self):
        for jw in self.joint_widgets:
            jw.slider.setValue(0)
        # Reset state and time.
        mujoco.mj_resetData(self.model, self.data)
        self.th.reset()

    def _set_camera_view(self, index: int):
        self.selected_camera_id = index
        if hasattr(self, 'viewport'):
            self.viewport.set_camera(index)
        # Show/hide camera param group
        if index == 0:
            self.camera_param_group.setVisible(False)
        else:
            self.camera_param_group.setVisible(True)
            self._update_camera_param_sliders()

    def _update_camera_param_sliders(self):
        cam_idx = self.selected_camera_id - 1
        pos = self.model.cam_pos[cam_idx]
        for i in range(3):
            self.cam_pos_sliders[i].blockSignals(True)
            self.cam_pos_sliders[i].setValue(int(pos[i]*100))
            self.cam_pos_sliders[i].blockSignals(False)
        # Convert quaternion to euler angles (degrees)
        quat = self.model.cam_quat[cam_idx]
        euler = self._quat_to_euler(quat)
        for i in range(3):
            self.cam_euler_sliders[i].blockSignals(True)
            self.cam_euler_sliders[i].setValue(int(np.degrees(euler[i])))
            self.cam_euler_sliders[i].blockSignals(False)

    def _on_cam_pos_slider(self, idx, val):
        cam_idx = self.selected_camera_id - 1
        self.model.cam_pos[cam_idx][idx] = val / 100.0
        if hasattr(self, 'viewport'):
            self.viewport.update()

    def _on_cam_euler_slider(self, idx, val):
        cam_idx = self.selected_camera_id - 1
        # Get current euler, update idx, convert to quat
        quat = self.model.cam_quat[cam_idx]
        euler = list(self._quat_to_euler(quat))
        euler[idx] = np.radians(val)
        new_quat = self._euler_to_quat(*euler)
        self.model.cam_quat[cam_idx][:] = new_quat
        if hasattr(self, 'viewport'):
            self.viewport.update()

    def _print_current_camera_params(self):
        if self.selected_camera_id == 0:
            print("Free camera selected.")
            return
        cam_idx = self.selected_camera_id - 1
        pos = self.model.cam_pos[cam_idx]
        quat = self.model.cam_quat[cam_idx]
        print(f"Camera {self.camera_names[self.selected_camera_id]} pos={list(pos)}, quat={list(quat)}")

    def _quat_to_euler(self, quat):
        # Returns (yaw, pitch, roll) in radians
        import scipy.spatial.transform
        r = scipy.spatial.transform.Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]])
        return r.as_euler('zyx', degrees=False)

    def _euler_to_quat(self, yaw, pitch, roll):
        import scipy.spatial.transform
        r = scipy.spatial.transform.Rotation.from_euler('zyx', [yaw, pitch, roll], degrees=False)
        q = r.as_quat()  # x, y, z, w
        return [q[3], q[0], q[1], q[2]]


if __name__ == "__main__":
    app = QApplication()
    app.setStyle('fusion')
    app.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs, True)

    # Create model and data
    model_path = str(pathlib.Path(__file__).parent.joinpath('xml/sim_scene.xml'))
    qpos_phases_path = str(pathlib.Path(__file__).parent.joinpath('so100_phases_qpos.txt'))
    qpos_phases = np.loadtxt(qpos_phases_path)

    # --- Color schemes for environments ---
    color_schemes = [
        None,  # Default environment (no color changes)
        # (cube_rgba, bin_rgba, floor_rgba)
        (np.array([1, 0, 0, 1]), np.array([0.7, 0.7, 0.7, 1]), np.array([0.2, 0.3, 0.4, 1])),  # Red cube
        (np.array([0, 1, 0, 1]), np.array([0.3, 0.3, 0.8, 1]), np.array([0.1, 0.2, 0.3, 1])),  # Green cube, blue bin
        (np.array([0, 0, 1, 1]), np.array([0.8, 0.5, 0.2, 1]), np.array([0.3, 0.2, 0.1, 1])),  # Blue cube, orange bin
        (np.array([1, 1, 0, 1]), np.array([0.2, 0.8, 0.2, 1]), np.array([0.4, 0.2, 0.4, 1])),  # Yellow cube, green bin
        (np.array([1, 0, 1, 1]), np.array([0.2, 0.2, 0.2, 1]), np.array([0.8, 0.8, 0.8, 1])),  # Magenta cube, dark bin, light floor
    ]

    # --- Save all videos in a unique episode folder ---
    import mediapy as media
    video_root = os.path.join(os.path.dirname(__file__), 'video_data')
    os.makedirs(video_root, exist_ok=True)
    episode_name = 'episode_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    episode_dir = os.path.join(video_root, episode_name)
    os.makedirs(episode_dir, exist_ok=True)

    # --- Parquet recording setup ---
    parquet_records = []
    episode_index = int(datetime.datetime.now().strftime('%Y%m%d%H%M%S'))  # unique per episode
    task_index = 0  # set to 0 for now
    global_frame_index = 0
    sim_time = 0.0
    dt = 0.01  # or use model.opt.timestep if available

    # --- Hugging Face config ---
    HF_REPO_ID = "arulloomba/so100_simulation_trash"  # <-- CHANGE THIS to your actual repo

    for env_idx, color_scheme in enumerate(color_schemes):
        # Reload model and data for each environment to reset colors
        model = mujoco.MjModel.from_xml_path(model_path)
        data = mujoco.MjData(model)

        # Only set colors if not the default environment
        if color_scheme is not None:
            cube_rgba, bin_rgba, floor_rgba = color_scheme
            # Cube
            try:
                cube_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "block_a")
                model.geom_rgba[cube_geom_id] = cube_rgba
            except Exception:
                pass
            # Bin walls
            for wall in ["bin_wall1", "bin_wall2", "bin_wall3", "bin_wall4"]:
                try:
                    wall_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, wall)
                    model.geom_rgba[wall_id] = bin_rgba
                except Exception:
                    pass
            # Bin floor
            try:
                bin_floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bin_floor")
                model.geom_rgba[bin_floor_id] = floor_rgba
            except Exception:
                pass
            # Main floor
            try:
                floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
                model.geom_rgba[floor_id] = floor_rgba
            except Exception:
                pass

        # --- Record from all fixed cameras ---
        num_cams = model.ncam
        # num_cams = 1
        all_frames = [[] for _ in range(num_cams)]
        renderer = mujoco.Renderer(model, 480, 640)

        def record_all_cameras():
            for cam_id in range(num_cams):
                renderer.update_scene(data, camera=cam_id)
                frame = renderer.render()
                all_frames[cam_id].append(frame)

        # Set initial qpos
        initial_qpos = np.array([0, -3.14, 3.14, .87, 0, -0.20])
        data.qpos[:6] = initial_qpos
        mujoco.mj_forward(model, data)

        # --- Use qpos_phases for each phase ---
        arm_joint_indices = [0, 1, 2, 3, 4, 5]
        steps = 75
        factor = 1.75
        current_qpos = data.qpos[arm_joint_indices].copy()
        frame_index = 0
        for phase_idx, phase_qpos in enumerate(qpos_phases):
            target_qpos = phase_qpos[:6]
            for t in range(steps):
                interp = factor*(t + 1) / steps
                target = current_qpos + (target_qpos - current_qpos) * interp
                data.ctrl[:len(arm_joint_indices)] = target
                mujoco.mj_step(model, data)
                record_all_cameras()
                # Record parquet row only for the first environment (env_idx == 0)
                if env_idx == 0:
                    parquet_records.append({
                        "sequence.observation.state": data.qpos[:6].copy(),
                        "sequence.timestamp": float(sim_time),
                        "frame_index": frame_index,
                        "episode_index": episode_index,
                        "index": frame_index,
                        "task_index": task_index,
                        "action": target.copy(),
                    })
                    frame_index += 1
                    sim_time += dt
                    global_frame_index += 1
            current_qpos = target_qpos.copy()
        # Final return to home
        target_qpos = np.array([0, -3.14, 3.14, .87, 0, -0.20])
        current_qpos = data.qpos[arm_joint_indices].copy()
        for t in range(steps):
            interp = 2*(t + 1) / steps
            target = current_qpos + (target_qpos - current_qpos) * interp
            data.ctrl[:len(arm_joint_indices)] = target
            mujoco.mj_step(model, data)
            record_all_cameras()
            if env_idx == 0:
                parquet_records.append({
                    "sequence.observation.state": data.qpos[:6].copy(),
                    "sequence.timestamp": float(sim_time),
                    "frame_index": frame_index,
                    "episode_index": episode_index,
                    "index": frame_index,
                    "task_index": task_index,
                    "action": target.copy(),
                })
                frame_index += 1
                sim_time += dt
                global_frame_index += 1

        # Save all videos for this environment
        env_dir = os.path.join(episode_dir, f'env_{env_idx}')
        os.makedirs(env_dir, exist_ok=True)
        for cam_id, frames in enumerate(all_frames):
            video_path = os.path.join(env_dir, f'arm_move_cam{cam_id}.mp4')
            media.write_video(video_path, frames, fps=30)
            print(f'Saved video to {video_path}')
        print(f'All videos for environment {env_idx} saved in: {env_dir}')

    # Save parquet for the episode (only once, for the default env)
    if parquet_records:
        df = pd.DataFrame(parquet_records)
        # Convert arrays to lists for parquet compatibility
        df["sequence.observation.state"] = df["sequence.observation.state"].apply(lambda x: x.tolist())
        df["action"] = df["action"].apply(lambda x: x.tolist())
        parquet_path = os.path.join(episode_dir, "episode.parquet")
        df.to_parquet(parquet_path, index=False)
        print(f'Saved episode data to {parquet_path}')

    # --- Upload episode videos and parquet to Hugging Face ---
    print(f"Uploading videos to Hugging Face dataset repo {HF_REPO_ID} ...")
    # Upload all env video folders under episodes/{episode_name}
    upload_folder(
        repo_id=HF_REPO_ID,
        folder_path=episode_dir,
        repo_type="dataset",
        path_in_repo=f"episodes/{os.path.basename(episode_dir)}"
    )
    print(f"Uploaded videos to https://huggingface.co/datasets/{HF_REPO_ID}/tree/main/episodes/{os.path.basename(episode_dir)}")

    # Upload parquet to parquets/{episode_name}.parquet
    print(f"Uploading parquet to Hugging Face dataset repo {HF_REPO_ID} ...")
    upload_file(
        repo_id=HF_REPO_ID,
        path_or_fileobj=parquet_path,
        path_in_repo=f"parquets/{os.path.basename(episode_dir)}.parquet",
        repo_type="dataset"
    )
    print(f"Uploaded parquet to https://huggingface.co/datasets/{HF_REPO_ID}/blob/main/parquets/{os.path.basename(episode_dir)}.parquet")

    w = Window(model, data)
    w.show()

    app.exec()
    w.th.stop()
