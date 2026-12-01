# Implementation log

## 2026-12-01 — Slower M0609 motion for initial physical grasp validation

- Reduced the shared joint velocity and acceleration from 24 deg/s and 24 deg/s^2 to 5 deg/s and 5 deg/s^2. This applies to home/scan moves, category observation, actual pre-grasp, grasp entry, 10mm lift and extraction through the same synchronous `MoveJoint` request. These are joint limits, not a fixed TCP linear speed.
- Confirmed that `ros2 run vision_project pick --instruction "Spam can" --headless` enables scan, grasp planning, pre-grasp re-observation and pick execution without a separate detection process. The real M0609 controller and aligned RealSense ROS streams must already be running; RG2 Modbus must be reachable. The operation stops holding the object at the lifted pre-grasp position.
- Validation: Python syntax and a hardware-free mock of the actual `ObservationRobot.move` method confirmed both 5.0 values reach the service request with synchronous execution and zero blend radius; `git diff --check` passed. No image/package build or physical robot operation was performed.

## 2026-12-01 — M0609/RG2 DINOv3 grasp port to the package branch

- Target: `package` branch of `vision_project`, starting at `88f2137`. Port the working `vision_with_ur5e` grasp behavior into the ROS package, including execution. Existing M0609 home/scan joint presets, real `T_gripper2camera.npy`, `GripperDA_v1` and `Tool Weight` remain the operator's calibrated resources.
- Defaults: M0609/RG2, SAM2.1-small with 32x32 automatic prompts, DINOv3 grasp heatmaps, structural background mask rejection OFF, depth merging OFF. `--background-filter` remains an explicit opt-in. All measured surroundings still enter the collision scene.
- `perception.py`: preserve individual tracked objects using previous measured 3D support reprojected into each fresh view. SAM box prompts recover flat packages missed by automatic ROI masks, and compatible automatic masks restore rims without preferring proposals that join stacked objects. Camera/base transforms stay in meters internally.
- `grasp.py`, `planning.py` and `model/DINOv3/affordance.py`: DINO body/middle/side heatmaps, five-frame TSDF fusion, horizontal cross-section centers, fitted circular/flat geometry, observed width plus 10mm opening, inward shelf-front-normal entry with horizontal jaws, target ownership separate from other measured objects, full hand/arm collision and IK checks. Thin objects use the center section. Validated round-section ownership recovers measured silhouette points missed by segmentation while preserving lower/lateral neighbors as obstacles. No OrbitGrasp/e3nn dependency is required.
- Observation-only plans check only the transit to actual pre-grasp, contain no executable reach/leave paths and have `pick_allowed=False`. At pre-grasp, fresh settled RGB-D is captured again and the final grasp, closure geometry, lift and extraction are checked. Pre-grasp is 150mm before grasp; lift is 10mm in base +z; extraction returns 150mm at that height. The operation stops at the lifted pre-grasp position, without an unplanned return home while holding the object.
- `robot.py`: explicit planning-pinch ↔ controller TCP conversion. The planning pinch axes differ from the controller flange-oriented `GripperDA_v1`; both refer to the 237.5mm tool. Calibrated camera collision geometry uses the installed real hand-eye transform. Controller FK validates the live pose and planned joint samples before motion. Internal radians become controller degrees at the service boundary. The checked waypoint sequence is executed through synchronous `MoveJoint` services.
- `detection.py`: `scan 1 -> category scan 2 -> actual pre-grasp -> fresh RGB-D refinement -> grasp_ready -> optional pick`. `--grasp` enables planning/re-observation; `--pick` implies `--grasp --scan` and executes one pick. `/get_grasp_positions` now returns checked grasp poses/openings/paths in grasp mode, while preserving the old detection-coordinate contract in detection-only mode. Service refresh waits through intermediate planning publications instead of returning them as final plans.
- `pick.py` now runs the same complete flow, replacing fixed 100mm opening/50mm insertion and import-time DRL initialization. RG2 opening is derived from geometry. Motion completion, grip detection and safety bits are checked; no detected object prevents lift, and lost grip is reported. `detect_obj` remains camera-only and rejects robot scan/grasp options.
- `resource/robot`: package-local collision-only M0609 and RG2 MJCF/meshes with their source licenses, approximately 3.1MB. Camera visual meshes, simulator scenes, checkpoints and simulated grocery assets are not added. `setup.py` installs the model and collision resources identically into source/installed space.
- Dependencies: `requirements.txt` adds `mujoco==4.0.1`; NumPy <2 and OpenCV <4.12 remain for ROS Jazzy cv_bridge ABI compatibility. Dockerfile installs the same requirements file, retaining separate CPU/CUDA Torch selection and its cache layer. `docker/build.sh` uses the repository root as context with an explicit Dockerfile path. `.dockerignore` sends only dependency metadata and the Dockerfile, excluding source/checkpoints from image context; runtime source is still mounted by `docker/run.sh`.
- **Docker image builds were not run.** The user will build the image. Existing-image isolated-container verification and the earlier colcon package build are distinct from an image build. No further builds were started after the user's instruction to stop building.

### Validation

- `Agent_util/validate_grasp.py`: 4 geometry tests pass for calibrated camera/controller frame conversion (including camera collision geometry), thin-object center, round-section target-only ownership, width+10mm without clipping, fixed horizontal approach and lift/retreat endpoints.
- `Agent_util/validate_ros.py`: 7 tests pass in ROS Jazzy using real `dsr_msgs2` request/response types and fake controller/Modbus operations. Covers service units/TCP consistency, fresh RGB-D before final planning, plan-only versus pick, approach-before-close-before-lift/retreat, motion-during-capture rejection, observation-only execution rejection, waiting past intermediate service publications, and no-object grip rejection.
- Before the user's no-build instruction, an isolated ROS Jazzy container completed `colcon build --packages-select vision_project`. Installed-space execution passed the same 11 tests and both `ros2 run vision_project detection --help` and `pick --help`. Package share/model/collision paths resolve inside the installed prefix without the source layout.
- Installed-space CPU DINOv3 inference with NumPy 1.x/cv_bridge and the local checkpoint replayed spam2, tuna2 and pepero1 RGB-D successfully (1/1/3 valid plans). Checkpoints were supplied only to the disposable test prefix, never added to Git.
- The ROS package's own planner, not the old simulation planner, generated those 5 final grasp poses. Each was then executed independently in MuJoCo from the recorded SAM observation state: **5/5 passed** with bilateral pad contact and no recorded non-target/environment extraction contacts. Ground truth was used only to identify/evaluate recorded instances, not as masks or dimensions supplied to the planner. Exact measured results and production-file hashes are in `Agent_util/validation_results.json`.
- No physical robot or live controller/Modbus device was operated. Full physical English-instruction routing and camera/motion calibration remain deployment validation, not claimed by these offline tests. Legacy repository-wide ament style/copyright tests were not part of these functional checks.
- Generated replay states/images/logs stay under ignored `Agent_util/artifacts/`; checkpoints and generated MuJoCo logs are excluded. README was not modified.

### Operator commands (build/run by the user)

```bash
./docker/build.sh
# In the configured ROS container/workspace:
colcon build --packages-select vision_project
source install/setup.bash
ros2 run vision_project detection --scan --grasp --instruction "Spam can" --headless
ros2 run vision_project pick --instruction "Spam can" --headless
```

`detection --pick` is equivalent to the pick executable. The first command with `--grasp` moves and opens the gripper for pre-grasp observation but does not close on the object. The pick command performs closure, 10mm lift and 150mm extraction. Use `--robot-namespace`, `--gripper-ip` and `--gripper-port` for the real cell's configured endpoints.

## 2026-12-01 — Noble psutil RECORD installation failure

- User reported `Cannot uninstall psutil 5.9.8, RECORD file not found` during the requirements layer on an amd64 Ubuntu 24.04 build machine. The error concerns pip uninstall metadata, rather than CPU instructions or M0609/grasp inference.
- Confirmed the same Noble distro package layout in an existing cached ROS image: psutil5.9.8 under `/usr/lib/python3/dist-packages` with no `RECORD`. The existing `PIP_BREAK_SYSTEM_PACKAGES=1` permits a system-environment install but does not supply a missing uninstall manifest.
- Dockerfile now bootstraps only `psutil` using `python3 -m pip install --ignore-installed --no-deps psutil`, then installs the shared requirements normally. This installs a wheel under `/usr/local` without uninstalling the apt-owned copy. The exception is not applied to all requirements, preserving the selected Torch wheel and NumPy/OpenCV ABI constraints and retaining the existing Torch cache layer.
- Validation used a disposable existing-image Noble container, not an image build: local psutil7.2.2 imported from `/usr/local/lib/python3.12/dist-packages`, its wheel `RECORD` existed, the apt5.9.8 metadata remained unchanged, and a subsequent normal pip install reported the requirement already satisfied. This check ran on local arm64; a full amd64 requirements/image build was not performed. `git diff --check` and build-script syntax checks passed. The user remains responsible for the image build.
- References: [pip install options](https://pip.pypa.io/en/stable/cli/pip_install/#cmdoption-ignore-installed), [distro/local directory separation](https://packaging.python.org/en/latest/specifications/externally-managed-environments/#create-separate-distro-and-local-directories).
