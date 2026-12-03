# LOG

## 2026-12-03 — `sim_robot`: mock M0609 / RG2 / D435i on the real ROS interfaces, backed by the MuJoCo simulation

- New ROS 2 package `ros2_ws/src/sim_robot` (ament_python, branch `simulation`). `ros2 launch sim_robot sim.launch.py` starts `launch/launch.sh --robot m0609` (MuJoCo viewer + wrist color/depth windows, keyboard teleop off without a terminal) and the `sim_robot` node, so robot code (vision_project) runs unchanged as on the real cell. Target: Ubuntu, native ROS 2 Jazzy, same host as the simulation (shared memory).
- Robot: dsr_msgs2 services under `/dsr01/dsr_controller2/` that vision_project uses (get_current_posx/posj, get/set_robot_mode, check_motion, fkin, ikin, move_joint, move_line, move_spline_joint, move_stop, get/set_current_tool, get/set_current_tcp) + `/dsr01/joint_states`. Moves go to the simulation through `ur_vision_arm` (ArmShm) and block for the time the simulation plays them (`move_duration` at 0.5 rad/s, at least 1 s, + 0.2 s), like sync moves; after a move the reported joints are the commanded ones (controller view), during a move the simulated ones. `move_line`: straight TCP path every 5 mm / 2 deg with damped least-squares IK on link_6; splines with more than 64 waypoints are resampled. Controller TCP `GripperDA_v1` = link_6 + 237.5 mm (posx in mm / ZYZ deg); tool `Tool Weight`, auto mode.
- RG2: Modbus TCP server (pymodbus 3.6, slave 65, Compute Box registers 0-2 write, 258/267/268/275 read) on `127.0.0.1:502`; a move (control 16) sets the simulated gripper command 255*(1 - width/110 mm), busy bit for the move time, grip bit after closing. Port 502 on Ubuntu needs `sudo sysctl -w net.ipv4.ip_unprivileged_port_start=0` (or `gripper_port:=` and the same port on the robot side).
- Camera: `ur_vision_rgbd` (RgbdShm) -> `/camera/color/image_raw` (rgb8), `/camera/aligned_depth_to_color/image_raw` (16UC1 mm), `/camera/color/camera_info`, stamped with ROS time at publication.
- Known difference: the simulated wrist camera mount (configs/m0609/calibration.json) is 26 mm / 1.4 deg away from vision_project's real `T_gripper2camera.npy`, so unchanged vision_project perception is offset by about that much in simulation.
- Validation: `Agent_util/check_sim_robot.py` (fake shared-memory simulation, stubbed rclpy/dsr_msgs2): controller TCP FK equals vision_project `ModelKinematics` (0.000 mm, 0.000 deg over 50 random poses), IK round trip, straight line, timed blocking moves, posj/posx/fkin/ikin, spline resampling, move_stop, RG2 Modbus width/busy/grip, camera encodings. Not built with colcon or run with ROS or the real simulation.

## 2026-12-02 — Ubuntu native simulation and repeated segmentation benchmark

- Created `benchmark` from `origin/package` (`9be6052521da6592a7233801fd2ab8ab5197b39d`) in a separate worktree. The package worktree and its pending changes are kept separate. This branch contains the simulation/benchmark tree, without the ROS application tree or model source/checkpoints. The existing `package` branch is the source of the user-supplied `model/` directory.
- Preserved the current M0609 scene, scan_pose/homepose, eight inventory items and sixteen object instances from `vision_with_ur5e`. Included the dependency closure of the scene: 64 MJCF/mesh/texture files, approximately 150 MiB uncompressed, plus the original asset attribution/license files. M0609, RG2 and D435i geometry is included. Unreferenced assets, source GLBs, prior captures, results, ROS workspaces and real-robot control code are excluded.
- Added native `sim/simulation.py`, retaining physics, wrist RGB-D display and keyboard teleop through the existing sim/camera.py and sim/teleop.py. Starts at scan_pose; supports --pose, --no-camera and --no-teleop. No ROS or real robot is needed.
- Added `benchmark/requirements-ubuntu.txt` for Ubuntu 24.04/Python 3.12 and `benchmark/ubuntu.sh`: setup, check, capture, run, all, graphs and view. setup creates a venv and installs the selected PyTorch CUDA wheels separately from other dependencies. Default CUDA wheel index cu128; TORCH_INDEX_URL can select the index for the PC's driver or cpu. Capture defaults to EGL, with MUJOCO_GL=osmesa as a software rendering option. The local viewer uses GLFW. Official installation references are linked in the script comments. README files were not created or changed.
- `model/` is Git-ignored and is copied from package with its source and checkpoints. The check command verifies source/required checkpoints, imports the DINO/CLIP and SAM3.1 runtime, loads the scene, and reports CUDA availability without model inference. SAM2/CLIP/FastSAM checkpoints absent from the copied tree are reported as downloadable on first use by their existing loaders. package currently has SAM2-small but not tiny weights; the existing SAM2 evaluator handles tiny's first-use download.
- Replaced --repeats with `--step` (positive integer, default 10). Each item receives N full-scene independent detection/evaluation requests per captured view. Same-item instances share a request but are each scored N times. Warmups are additional/excluded. SAM2/FastSAM retain DINOv3 grouping and CLIP matching; SAM3.1 retains the production multiplex runtime and clears image/prompt caches before every measured request. No upper categories, ROI, approach motion, depth merging or ground-truth prompts are used.
- Every step saves step_000001.json etc immediately, including object metrics, request counts and measured timings. Item result.json and model results.json retain all step records. settings.json snapshots configuration, inventory, checkpoint information and source hashes. Final masks.npz and overlay images represent the last step to avoid duplicating large masks per iteration. CSV/HTML summaries aggregate every evaluated step, rather than scoring only the final prediction. Both unique instance counts and evaluated instance-step counts are recorded.
- draw_graph.py reads step, item and model JSON. Deduplication uses experiment/model/frame/item/step, preferring step JSON over the corresponding item/model rows. Interrupted experiments can be plotted from finished step files alone. Old JSON without step identifiers remains supported as a single record per item. Quality, detection, latency and instance heatmaps aggregate all steps; latency is counted per request, not duplicated per instance.
- Validation: 7 synthetic checks passed. An alternating first-step failure/second-step success produces recall .50 and mean IoU .50, with two requests and four visible instance-step observations. Step/item/model JSON overlapping inputs do not multiply observations; partial step-only results still load. Six graph files and graph_data.json were generated with synthetic data under Agent_util, then temporary files removed. Python AST, shell syntax, positive --step validation, model/asset import check and Git whitespace checks passed.
- Linux validation: Python 3.12.3, MuJoCo 4.0.1, Linux aarch64/glibc 2.39, OSMesa in a temporary Ubuntu-based container. The packaged scene rendered 640x480 RGB and instance GT with all sixteen objects visible. Native simulator state initialization at scan_pose and one physics step passed. Validation output remains ignored under Agent_util/artifacts/linux_scene_verified. Model inference, the full benchmark, a GUI session and NVIDIA CUDA execution on the experiment PC were not run.
- Ubuntu commands (after clone and model copy): `bash benchmark/ubuntu.sh setup`; `bash benchmark/ubuntu.sh check`; `bash benchmark/ubuntu.sh capture`; `bash benchmark/ubuntu.sh run --step 100 --device cuda`; `bash benchmark/ubuntu.sh graphs --input benchmark/results`. View the scene with `bash benchmark/ubuntu.sh view --pose scan_pose`. Fresh capture+run is `bash benchmark/ubuntu.sh all --step 100 --device cuda` (dataset path must be new).

## 2026-12-02 — 환경 설치 문서

- 사용자 요청에 따라 루트 `requirements.md` 추가. Ubuntu 24.04/Python 3.12 설치, PyTorch 인덱스 선택과 CPU 설치, package 모델 소스·가중치 복사, 환경 점검, native viewer, EGL/OSMesa 촬영, --step 반복 검출 및 JSON/그래프 사용법을 정리.
- 실제 설치 목록인 benchmark/requirements-ubuntu.txt와 설치 스크립트 benchmark/ubuntu.sh를 기준으로 명령과 경로를 대조. README 및 실행 코드는 변경하지 않음. 문서 변경이므로 환경 재설치나 벤치마크는 실행하지 않음.

## 2026-12-02 — requirements를 txt 형식으로 변경

- 사용자 요청에 따라 requirements.md를 제거하고 루트 requirements.txt를 pip 설치 가능한 형식으로 추가. 기존 benchmark/requirements-ubuntu.txt를 참조하여 의존성 목록의 중복을 피함.
- 기존 설치 설명은 Markdown 표시를 제거해 benchmark/installation.txt에 보관. 환경 설치나 벤치마크는 실행하지 않음.

## 2026-12-02 — GT 기반 잘못된 마스크 분석 옵션

- 사용자 요청: 맥에서 간단히 실행해 잘못 씌운 마스크를 객관적 지표로 분석할 수 있도록 segmentation.py 옵션 추가. Mac의 vision_with_ur5e/benchmark에도 같은 코드 반영.
- --analyze-errors: 매 step 최종 선택 마스크의 IoU50 일대일 매칭 FP 수·오검출률, 다른 품목/배경/요청 품목의 픽셀 수·비율, best target/any GT instance 및 IoU·precision·coverage, 모든 GT와의 겹침을 저장. 픽셀 precision/recall/F1/IoU와 잘못 덮거나 누락한 비율은 예측 합집합으로 계산하여 중복 마스크 면적의 중복 집계를 막음. 분모 0인 비율은 null/N/A.
- FP primary status: duplicate / wrong_item / background / localization / unassigned. IoU .50 및 majority .50 기준을 명시한 진단 규칙이며 실제 원인을 단정하지 않음. matched true_positive도 별도 저장해 분모 확인 가능. merged는 두 개 이상의 GT가 마스크·GT 양쪽에서 --error-overlap(기본 .10) 이상의 겹침을 가질 때, fragmented는 단일 IoU50에는 미달하지만 유의미한 majority-pure 조각 둘 이상의 합집합 IoU가 .50 이상일 때 표시. 병합/조각화 flag는 primary status와 독립.
- 개체 미검출을 proposal_miss / selection_miss / assignment_conflict로 나누고 개체별 union-of-pieces IoU·조각 수 저장. 픽셀 지표는 요청 품목의 모든 보이는 GT, 개체 검출 지표는 기존 min-visible-pixels 기준을 따름.
- --save-error-images는 분석도 켜며, 각 step의 FP/merged 마스크에 원본·선택 마스크·픽셀 비교 이미지를 생성. 초록=요청 품목, 빨강=다른 품목, 주황=배경, 파랑=해당 마스크가 덮지 않은 요청 품목. 파랑은 마스크 단독 기준이며 전체 예측의 FN과 구별. 분석·이미지 저장은 추론 타이머 밖에서 실행하고 GT를 모델에 전달하지 않음.
- 출력: step JSON error_analysis에 상세/판정 기준, 품목·모델 JSON mask_errors와 error_summary, 전체 error_analysis.json 및 mask_errors.csv, CSV/HTML 모델·품목별 합산 지표. draw_graph.py는 분석이 있을 때 FP 유형별 비율 및 union-pixel 지표를 비교하는 error_analysis.png를 추가. 기존/분석 없는 결과도 지원.
- 검증: 기존 합성 7개 및 Agent_util/test_mask_error_analysis.py의 새 합성 4개 통과. 순수 중복·오품목·배경·부분 분할·두 개체 병합·세 조각 합집합·선택 단계 누락·후보 단계 누락·빈 출력·분모 가중 합산, JSON/CSV/비교 이미지 및 일곱 번째 그래프 생성 검증. 설치 안내와 CLI help 갱신. 실제 모델 추론/본 벤치마크는 실행하지 않음.


## 2026-12-02 — Sprite 프롬프트를 cider로 변경

- 사용자 요청에 따라 configs/inventory.json의 sprite 품목 CLIP prompts를 cider can / green cider lemon lime soda can으로, sam3_prompts를 cider can으로 변경. 품목 key, scene instance 및 다른 품목 설정은 유지. JSON 파싱과 변경 범위 확인. 실제 추론은 실행하지 않음.

## 2026-12-02 — launch.sh 검출·집기·담기 파이프라인 반영 (vision_with_ur5e 동기화)

- 사용자 요청: Mac vision_with_ur5e에서 구현한 모델 로직과 launch.sh 옵션을 실험 PC에서도 확인할 수 있도록 benchmark 브랜치에 반영.
- 추가: `vision/` 전체(원본과 동일), `configs/upper_categories.json`, `configs/m0609/{calibration.json, gripper_mask.json, gripper_mask.png, grasp_pose.json}`, `Agent_util/run_live_headless.py`(viewer 없이 같은 물리·카메라 공유메모리·ArmShm으로 파이프라인 구동, 최종 물체 위치 저장), `Agent_util/check_sam3_prompts.py`(scan RGB에서 프롬프트별 SAM3 원본 점수).
- `sim/simulation.py`: 기존 `--pose/--no-camera/--no-teleop`을 유지하고 `--detect`(=`--launch`, 나머지 인자는 vision/detect_obj.py로)와 `--inventory` 추가. teleop `i`로 detector에 instruction 전달. `--detect`의 기본 시작 자세는 homepose. ROS가 필요한 `--dual_shock/--real`은 제외.
- `assets/scene/scene.mjcf`: 테이블 위 위가 뚫린 박스 `place_box`(내부 300×240 mm, 높이 80 mm, 중심 (0, 0.55)) 추가 — Mac scene과 동일.
- `launch/launch.sh`: 실행부는 그대로(venv python, MUJOCO_GL=glfw), 옵션 설명 추가. 예: `bash launch/launch.sh --detect --place --model sam3 --instruction "coke, pepero, cup noodle"`.
  - `--model sam3`: 상위 범주 없이 scan_pose에서 instruction을 SAM3 텍스트 프롬프트로 직접 검출 → 해당 물품 위치로 접근 → 2차 재검출 → pre-grasp 재관측 → 파지. configs/inventory.json 품목명은 그 sam3_prompts 사용.
  - `--place`: `--grasp --pick` 포함, 집은 뒤 박스 위로 운반해 테두리 30 mm 위에서 놓고 scan_pose 복귀. `--place-at X Y Z`로 박스 개구부 상단 중심 변경.
  - instruction 리스트(`"a, b, c"` 또는 `"[a, b]"`, 실행 인자·teleop `i` 모두)는 순서대로, 항목마다 scan_pose 재검출부터 실행.
- `benchmark/requirements-ubuntu.txt`: open3d(vision 점군), e3nn(기본 dino grasp 백엔드가 import하는 OrbitGrasp 유틸리티). `ubuntu.sh check`는 open3d와 `vision.bridge` import도 확인, help에 launch 예시 추가.
- model/은 이 브랜치에 포함하지 않음(기존 원칙). 기본 `--grasp-backend dino`는 시뮬레이션용 `model/DINOv3/affordance.py`와 `model/orbitgrasp/`(vision_with_ur5e의 model/)가 필요 — package의 DINOv3/affordance.py는 ROS 패키지를 import하고 package에는 orbitgrasp가 없음.
- `assets/object/<품목>/<품목>.mjcf` 8개 추가: `--grasp-backend mesh`가 configs/m0609/grasp_pose.json의 asset으로 로드(8개 모두 로드 확인).
- 박스 안 배치: 놓을 때마다 박스(300×240 mm) 사분면 중심을 차례로 사용(`bridge.SLOTS`). 모두 중심에 놓던 첫 시험에서 컵이 선 콜라 위에 얹혀 테두리보다 높게 멈춘 문제 수정.
- 검증(Mac, ur_vision 환경, 이 브랜치 파일 + 별도 model/(vision_with_ur5e)로 구성한 임시 복사본, headless 실제 물리): `--place --model sam3 --instruction "coke, cup noodle"` → coca_cola_1이 사분면 1 바닥에 선 채로(-0.074, 0.494), nongshim_claypot_cup_1이 사분면 2(0.063, 0.481)에 들어감, 다른 물체 불변. `python -m sim.simulation --help` 확인. Ubuntu/CUDA·GUI 실행은 하지 않음.
