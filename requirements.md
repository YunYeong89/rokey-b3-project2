# Ubuntu 벤치마크 환경 설치

M0609·RG2·D435i와 현재 선반 scene에서 SAM2.1-tiny, SAM2.1-small, SAM3.1, FastSAM을 비교하기 위한 설치 안내입니다. ROS와 Docker 없이 Ubuntu 로컬에서 실행합니다.

이 파일은 설명 문서입니다. 실제 Python 패키지 목록은 [benchmark/requirements-ubuntu.txt](benchmark/requirements-ubuntu.txt), 설치·실행 스크립트는 [benchmark/ubuntu.sh](benchmark/ubuntu.sh)에 있습니다.

## 1. 준비 사항

- 기준 환경: Ubuntu 24.04, Python 3.12.
- GPU 실험: NVIDIA 드라이버가 설치되어 있고 `nvidia-smi`로 GPU가 확인되는 환경.
- 설치 및 누락된 가중치의 최초 다운로드에는 인터넷 연결이 필요합니다.
- `package` 브랜치에서 사용하던 `model/`의 **소스와 가중치**를 준비합니다. 가중치는 Git에 포함되어 있지 않습니다.

```bash
python3 --version
nvidia-smi
```

GPU 없이 설치할 때는 아래 CPU 설치 명령을 사용합니다.

## 2. 소스 받기

기존 `package` 작업 폴더와 별도로 받습니다.

```bash
git clone --branch benchmark --single-branch \
  https://github.com/YunYeong89/rokey-b3-project2.git vision_benchmark
cd vision_benchmark
```

이후 명령은 모두 이 저장소의 루트에서 실행합니다.

## 3. 환경 설치

```bash
bash benchmark/ubuntu.sh setup
```

설치 스크립트는 시스템 라이브러리를 설치할 때 `sudo`를 사용하고, 저장소의 `.venv/`에 Python 가상환경을 생성합니다. PyTorch·TorchVision을 먼저 설치한 다음 `benchmark/requirements-ubuntu.txt`의 나머지 패키지를 설치합니다.

기본 PyTorch 설치 인덱스는 `cu128`입니다. 다른 인덱스가 필요하면 [PyTorch 공식 설치 안내](https://pytorch.org/get-started/locally/)에서 실험 PC에 맞는 값을 확인해 지정합니다.

```bash
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 \
  bash benchmark/ubuntu.sh setup
```

CPU용 설치는 다음과 같습니다.

```bash
TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu \
  bash benchmark/ubuntu.sh setup
```

`ubuntu.sh`는 `.venv/bin/python`을 직접 사용하므로 실행할 때 가상환경을 별도로 활성화할 필요가 없습니다. Python 명령을 직접 사용하려면 활성화합니다.

```bash
source .venv/bin/activate
```

주요 의존성은 다음과 같습니다. 전체 목록과 버전 조건은 requirements 파일을 기준으로 합니다.

| 용도 | 패키지 / 조건 |
| --- | --- |
| 모델 추론 | `torch>=2.7`, `torchvision>=0.22` |
| 시뮬레이션 | `mujoco==4.0.1` |
| 배열·이미지 | `numpy>=1.26.4,<2`, `opencv-python>=4.8,<4.12`, `pillow>=10` |
| 그래프 | `matplotlib>=3.5` |
| SAM2·DINOv3·CLIP·SAM3.1 | `hydra-core`, `iopath`, `timm`, `einops`, `ftfy`, `regex`, `pycocotools` 등 |
| FastSAM | `ultralytics` |

## 4. model 디렉터리 복사

`package`에서 실제로 사용하던 모델 소스와 가중치를 저장소 루트의 `model/`로 복사합니다. 아래 원본 경로를 실제 위치로 바꿉니다.

```bash
mkdir -p model
cp -a "/path/to/package/model/." ./model/
```

기본 실험에서 사용하는 가중치 위치입니다.

```text
model/
├── sam2/checkpoints/sam2.1_hiera_tiny.pt
├── sam2/checkpoints/sam2.1_hiera_small.pt
├── sam3/checkpoints/sam3.1_multiplex.pt
├── fastsam/checkpoints/FastSAM-s.pt
├── DINOv3/checkpoints/dinov3_vits16_pretrain_lvd1689m-08c60483.pth
└── CLIP/checkpoints/ViT-B-32.pt
```

`checkpoints/`뿐 아니라 `model/CLIP/instruction.py`, `model/DINOv3/group.py`, `model/sam2/eval.py`, `model/sam3/runtime.py`와 각 모델의 내부 소스도 필요합니다. 모델 코드를 따로 `pip install -e` 할 필요는 없습니다.

SAM3.1과 DINOv3 가중치는 직접 준비합니다. SAM2·CLIP·FastSAM의 기본 가중치가 없으면 기존 로더가 첫 사용 시 다운로드합니다. 다운로드 시간을 실험에 앞서 분리하려면 필요한 가중치를 미리 복사해 둡니다.

`model/`, `.venv/`, 촬영 데이터와 실험 결과는 Git에서 제외됩니다.

## 5. 환경 점검

```bash
bash benchmark/ubuntu.sh check
```

이 명령은 필요한 모델 파일, Python 모듈 import, scene 로딩과 CUDA 사용 가능 여부를 확인합니다. 모델 추론은 수행하지 않습니다. GPU 실험에서는 출력의 `CUDA available: True`와 GPU 이름을 확인합니다.

가상환경에서 설치된 실제 패키지 버전을 기록할 수 있습니다.

```bash
mkdir -p benchmark/results
.venv/bin/python -m pip freeze > benchmark/results/environment-freeze.txt
```

## 6. scene 확인과 데이터 촬영

화면이 있는 Ubuntu 로컬 세션에서 시뮬레이터를 확인합니다.

```bash
bash benchmark/ubuntu.sh view --pose scan_pose
```

동일한 전체 scene의 RGB와 정답 인스턴스 마스크를 저장합니다.

```bash
bash benchmark/ubuntu.sh capture
```

기본 데이터 경로는 `benchmark/data/m0609_scan/`입니다. 기존 디렉터리는 덮어쓰지 않으므로 다시 촬영하려면 새 경로를 지정합니다.

```bash
bash benchmark/ubuntu.sh capture --dataset benchmark/data/m0609_scan_02
```

촬영 스크립트의 기본 렌더링 backend는 EGL입니다. EGL 환경에서 렌더링되지 않으면 OSMesa를 지정해 촬영할 수 있습니다. 이는 렌더링 backend 설정이며 모델 추론 장치는 `--device`로 따로 지정합니다.

```bash
MUJOCO_GL=osmesa bash benchmark/ubuntu.sh capture \
  --dataset benchmark/data/m0609_scan_osmesa
```

## 7. 반복 검출 실험

```bash
bash benchmark/ubuntu.sh run --step 100 --device cuda
```

- `--step 100`: 각 품목 instruction에 대해 전체 scene 추론과 채점을 100회 수행합니다.
- 같은 품목의 여러 인스턴스는 한 요청에서 검출되며, 각 인스턴스를 매회 채점합니다. 추론 시간은 해당 품목 요청이 공유합니다.
- 기본 warmup은 품목당 1회이며, step 횟수와 평가 결과에서 제외합니다. 추가 warmup 없이 정확히 N회만 추론하려면 `--warmup 0`을 지정합니다.
- 고정된 촬영 장면을 반복 검출합니다. `--step`은 장면의 물리 배치나 카메라를 바꾸는 옵션이 아닙니다.
- SAM2·FastSAM은 현행 DINOv3 그룹화와 CLIP 매칭을 사용합니다. SAM3.1은 native 텍스트 검출을 사용합니다. 상위 범주와 ROI는 사용하지 않습니다.

새로 촬영한 데이터나 특정 모델만 사용하려면 다음과 같이 실행합니다.

```bash
bash benchmark/ubuntu.sh run \
  --dataset benchmark/data/m0609_scan_02 \
  --models sam2.1-tiny sam2.1-small sam3.1 fastsam \
  --step 100 --device cuda
```

CPU 실험은 `--device cpu`를 사용합니다. 새 경로에 촬영부터 실험까지 한 번에 실행할 수도 있습니다.

```bash
bash benchmark/ubuntu.sh all \
  --dataset benchmark/data/m0609_scan_03 \
  --step 100 --device cuda
```

## 8. 결과와 그래프

결과는 기본적으로 `benchmark/results/<실험시간>/`에 저장됩니다.

```text
<실험시간>/
├── settings.json
├── report.html
├── objects.csv, items.csv, models.csv, requests.csv, timings.csv
└── <모델>/
    ├── results.json
    ├── worker.log
    └── <scene>/<품목>/
        ├── step_000001.json, step_000002.json, ...
        ├── result.json
        ├── masks.npz
        └── 마스크 비교 이미지
```

모든 step의 지표를 JSON에 저장하고, 대표 마스크와 이미지는 마지막 step의 결과를 저장합니다. 완료된 step JSON은 실행 도중 중단되어도 읽을 수 있습니다.

전체 실험을 비교합니다.

```bash
bash benchmark/ubuntu.sh graphs --input benchmark/results
```

특정 실험 하나만 그리려면 `<실험시간>`을 실제 디렉터리 이름으로 바꿉니다.

```bash
bash benchmark/ubuntu.sh graphs \
  --input benchmark/results/<실험시간> \
  --output benchmark/graphs/experiment_01
```

그래프는 IoU·Dice·검출률, 품목·인스턴스별 성능, 품목별·단계별 추론 시간을 비교합니다. step·품목·모델 종합 JSON이 함께 있어도 동일 회차를 중복 집계하지 않습니다. SVG나 PDF 출력은 `--format svg` 또는 `--format pdf`로 지정합니다.

## 검증 범위

Linux ARM64·Python 3.12.3·MuJoCo 4.0.1·OSMesa에서 현재 scene의 RGB/GT 렌더링, 16개체 확인, 시뮬레이터 상태 초기화와 물리 1스텝을 검증했습니다. 반복 채점·JSON 집계·그래프 생성은 합성 검증 7개를 통과했습니다. 실제 실험 PC의 NVIDIA CUDA 추론과 GUI 실행은 해당 PC에서 확인해야 합니다.
