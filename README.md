# NeuralDriveView

nuScenes mini의 카메라 6대가 촬영한 영상을 재생하면서 차량 주변을 3D로 구성하는 연구용 뷰어입니다. 마우스로 자차 주위를 360° 회전하거나 시점의 높이와 거리를 바꿀 수 있습니다. 실제 차량 제어나 운전 판단에는 사용하지 않습니다.

| 실행 방식 | 필요한 입력 | 결과 |
|---|---|---|
| [실시간 주행 Orbit](#실시간-주행-orbit) | 카메라 영상, 보정값, 차량 자세, DA3-Small | 새 영상으로 갱신되는 Vulkan 화면 |
| [오프라인 장면 생성](#오프라인-장면-생성) | nuScenes 키프레임, DA3Metric-Large, 선택적 LiDAR | 고정 장면, 주행 재생 목록, MP4 |
| [Vulkan 단독 실행](#vulkan-단독-실행) | C++ 빌드 환경과 Vulkan GPU | 합성 장면 또는 미리 생성한 장면을 보는 Orbit 뷰어 |

## 다른 PC에서 시작하기

Windows x64 PowerShell에서 아래 명령으로 소스를 받습니다. 소스 배포본 `NeuralDriveView-source.zip`이나 GitHub의 **Code → Download ZIP**을 받았다면 빈 폴더에 압축을 풉니다. 이후 명령은 모두 `CMakeLists.txt`가 보이는 프로젝트 루트에서 실행하세요.

```powershell
git clone https://github.com/twoo0220/NeuralDriveView.git
Set-Location NeuralDriveView
```

- **그래픽 환경만 확인**하려면 [Vulkan 단독 실행](#vulkan-단독-실행)으로 이동하세요. 합성 도로와 차량을 마우스로 회전할 수 있습니다. 데이터셋, CUDA, TensorRT, 모델 가중치가 필요 없습니다.
- **녹화 주행을 재생**하려면 [실시간 주행 Orbit](#실시간-주행-orbit)의 1~4절을 순서대로 진행하세요. 첫 빌드에서 모델을 변환한 뒤에는 C++ 실행 파일로 재생합니다. 5절과 오프라인 경로는 선택 사항입니다.
- [처리 구조](#처리-구조), [성능 목표와 한계](#성능-목표와-한계), [주요 파일](#주요-파일)에서 구현 범위를 확인할 수 있습니다.

### 소스 ZIP 확인

`NeuralDriveView-source.zip.sha256`을 함께 받았다면 압축을 풀기 전에 두 파일이 있는 폴더에서 아래 명령으로 무결성을 확인하세요. GitHub가 자동으로 만든 ZIP은 파일 구성이 달라 이 체크섬을 적용할 수 없습니다.

```powershell
$archive = "NeuralDriveView-source.zip"
$expected = ((Get-Content -LiteralPath "$archive.sha256" -Raw) -split '\s+')[0]
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expected) { throw "ZIP checksum mismatch" }
```

## 라이선스와 별도 준비 자료

이 저장소의 프로젝트 소스에는 [Apache License 2.0](LICENSE)이 적용됩니다. 아래 자료는 저장소에서 제외했습니다. 각 제공처에서 이용 조건을 확인하고 직접 준비하세요.

| 자료 | 준비 방법과 사용 범위 |
|---|---|
| nuScenes mini | [공식 다운로드](https://www.nuscenes.org/download)에서 가입 및 로그인 후 v1.0-mini를 받습니다. [제공자 안내](https://www.nuscenes.org/data-format)에 따라 무료 이용은 비상업용이며 상업적 사용은 별도 라이선스를 확인하세요. 영상, 센서 기록, 메타데이터와 이를 이용한 렌더링 결과는 로컬에서만 관리합니다. |
| Depth Anything 3 | [공식 코드](https://github.com/ByteDance-Seed/Depth-Anything-3), [DA3-Small](https://huggingface.co/depth-anything/DA3-SMALL), [DA3Metric-Large](https://huggingface.co/depth-anything/DA3METRIC-LARGE)는 각 제공 페이지에서 Apache 2.0으로 표시됩니다. 필요한 가중치만 내려받고 ONNX와 추론 엔진은 로컬에서 생성합니다. 다른 체크포인트는 해당 모델 카드의 조건을 확인하세요. |
| NVIDIA CUDA 및 TensorRT | [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit-archive)과 [TensorRT SDK](https://developer.nvidia.com/tensorrt/download/10x)를 직접 설치하세요. 소스 ZIP에서는 SDK, 헤더, 라이브러리와 런타임 DLL을 모두 제외합니다. 바이너리를 별도로 배포할 때는 [CUDA 12.8 약관](https://docs.nvidia.com/cuda/archive/12.8.0/eula/index.html)과 [TensorRT 약관](https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/sla.html)을 참고하고 사용한 버전에서 허용하는 파일과 조건을 확인하세요. |
| 빌드 도구 | [Visual Studio 2022](https://visualstudio.microsoft.com/vs/older-downloads/), [CMake](https://cmake.org/download/), [Vulkan SDK](https://vulkan.lunarg.com/sdk/home#windows), 모델 변환용 [Python 3.12](https://www.python.org/downloads/windows/)를 각 제공처에서 설치합니다. |

**배포 시 주의** — `build/NeuralDriveView`에 `LocalRuntime`, `LocalFP16`, `LocalData`를 설치하면 외부 런타임, 엔진 또는 주행 데이터가 들어갑니다. 이 폴더는 로컬 실행용입니다. 다른 PC에는 [소스 배포본](#소스-배포본-만들기)을 전달하고 해당 PC에서 필요한 자료를 준비하세요.

## 실시간 주행 Orbit

입력은 nuScenes mini의 녹화 영상입니다. 현재 데모의 지원 범위에서 임의의 녹화 형식, 실제 센서 연결, 실시간 LiDAR 보정과 차량 플랫폼 이식은 제외합니다. LiDAR 거리 보정은 [오프라인 장면 생성](#오프라인-장면-생성)에서 선택할 수 있습니다.

### 실행 환경

Windows x64에서 프로젝트 루트를 기준으로 **PowerShell** 명령을 실행합니다. TensorRT 빌드에서는 C++가 nuScenes 메타데이터 처리부터 JPEG 디코딩, 깊이 추론, CUDA 버퍼 관리와 Vulkan 표시까지 담당합니다. 준비된 엔진으로 재생할 때 Python과 PyTorch는 필요하지 않습니다.

- RTX 3060 Ti 기준으로 CUDA Toolkit 12.8, TensorRT 10.16.1.11과 Vulkan 1.1 이상을 지원하는 NVIDIA 드라이버를 사용합니다. CUDA와 Vulkan이 같은 GPU를 사용해야 합니다.
- 빌드에는 Visual Studio 2022의 C++ 데스크톱 개발 도구, C++/WinRT 헤더를 포함한 Windows SDK, CUDA 빌드 통합, Visual Studio 17 2022 생성기를 제공하는 CMake(확인 버전 4.3.4), Vulkan SDK의 Vulkan-Hpp와 `glslc`가 필요합니다.
- CUDA Toolkit의 `bin` 디렉터리를 `PATH`에 추가하세요. Intel GPU는 장치 목록에서 제외합니다.

### 1. 데이터와 가중치 준비

[nuScenes 다운로드 페이지](https://www.nuscenes.org/download)에서 이용 조건을 확인하고 **v1.0-mini**를 받으세요. 압축 파일을 `data/v1.0-mini.tgz`에 두고 다음 명령으로 풉니다. 이미 압축을 풀었다면 건너뛰세요.

```powershell
New-Item -ItemType Directory -Force data\nuscenes | Out-Null
tar -xzf data\v1.0-mini.tgz -C data\nuscenes
```

[DA3-Small 가중치](https://huggingface.co/depth-anything/DA3-SMALL/tree/main)에서 `config.json`과 `model.safetensors`를 받아 아래와 같이 배치합니다. 데이터와 모델 가중치는 저장소에 포함되지 않습니다.

```text
data/nuscenes/
├── samples/          # 키프레임
├── sweeps/           # 키프레임 사이의 영상
└── v1.0-mini/        # 장면, 센서, 보정값, 촬영 시각과 차량 자세를 담은 JSON
weights/da3-small/
├── config.json
└── model.safetensors
```

각 장면은 독립된 주행 구간입니다. 같은 주행 기록에 속해도 장면 사이의 이동을 보간하지 않습니다. 실시간 경로는 LiDAR 스캔이나 객체 주석을 읽지 않습니다.

### 2. 모델 변환 환경 준비

[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) 가중치를 ONNX로 내보낼 때 Python 3.12와 CUDA용 PyTorch를 사용합니다. 이미 대상 GPU용 `build/depth/da3-small.engine`이 있다면 이 절을 건너뛰고 3절에서 뷰어만 빌드할 수 있습니다. Python 기반 비교 빌드도 사용한다면 CPython 3.12의 개발 헤더와 라이브러리를 함께 설치하세요.

```powershell
python --version  # 3.12.x (x64)
python -m venv .venv-da3
$python = ".\.venv-da3\Scripts\python.exe"
& $python -m pip install --upgrade pip
& $python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 numpy==1.26.4 opencv-python==4.10.0.84 addict==2.4.0 xformers==0.0.36 --only-binary=xformers https://github.com/ByteDance-Seed/Depth-Anything-3/archive/refs/heads/main.zip
```

### 3. C++ TensorRT 뷰어 빌드

[NVIDIA TensorRT 10 다운로드](https://developer.nvidia.com/tensorrt/download/10x)에서 Windows x64용 CUDA 12.0~12.9 ZIP 패키지를 받아 `build/TensorRT` 바로 아래에 `include`, `bin`, `lib`가 오도록 압축을 푸세요. SDK와 GPU별 엔진은 저장소에 포함되지 않습니다. 다른 위치를 사용한다면 `TENSORRT_ROOT`를 변경하세요. 아래의 CUDA 아키텍처 값 `86`은 RTX 3060 Ti 기준입니다. 다른 GPU에서는 [NVIDIA GPU 목록](https://developer.nvidia.com/cuda-gpus)에서 Compute Capability를 찾아 소수점을 뺀 값으로 바꾸세요. 예를 들어 8.9이면 `89`입니다.

```powershell
$env:TENSORRT_ROOT = (Resolve-Path .\build\TensorRT).Path
$env:Path = "$env:TENSORRT_ROOT\bin;$env:TENSORRT_ROOT\lib;$env:Path"
cmake -S . -B build/trt -G "Visual Studio 17 2022" -A x64 -DNDV_CUDA_INTEROP=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DNDV_BUILD_DEMO=ON -DNDV_DEPTH_TRT=ON "-DTENSORRT_ROOT=$env:TENSORRT_ROOT"
cmake --build build/trt --config Release --target ndv_demo
```

대상 GPU용 엔진이 없다면 다음 명령을 한 번 실행하세요. `ndv_engine`은 모델을 `build/depth/da3-small.onnx`로 내보내고 `trtexec`로 엔진을 만듭니다. 모델 변환 환경을 다른 위치에 설치했다면 위 CMake 구성 명령에 `"-DNDV_EXPORT_PYTHON=D:/envs/da3/Scripts/python.exe"`처럼 실제 인터프리터 경로를 지정하세요. GPU나 TensorRT 버전이 달라지면 엔진을 다시 생성하세요. 직접 생성한 신뢰할 수 있는 모델과 엔진만 불러오세요.

```powershell
cmake --build build/trt --config Release --target ndv_engine
```

#### FP16 혼합 정밀도 엔진

TensorRT 10에서 아래 명령은 같은 ONNX 모델로 `build/depth/da3-small-fp16.engine`을 별도로 생성합니다. 기본 엔진 `da3-small.engine`은 유지됩니다. `trtexec --fp16`으로 내부 연산에 FP16을 허용하며 이미지, 카메라 자세, 깊이, 카메라 중심의 입출력 형식은 FP32로 유지합니다.

```powershell
cmake --build build/trt --config Release --target ndv_engine_fp16
.\build\trt\Release\ndv_demo.exe --engine build/depth/da3-small-fp16.engine
```

엔진은 실행할 GPU와 TensorRT 버전에 맞춰 각각 생성하세요. 혼합 정밀도에서는 깊이 추정 결과가 달라질 수 있습니다. 이 빌드 명령은 TensorRT 10용이며 10.16.1에서는 `--fp16` 방식의 지원 중단 예정 경고가 표시됩니다.

### 4. 주행 시작과 로컬 데모 설치

빌드 폴더의 뷰어는 실행 파일 옆의 `ndv.build.json`에서 개발용 경로를 읽습니다. TensorRT 런타임을 다른 위치에 두었다면 `TENSORRT_ROOT` 환경 변수를 설정하세요.

```text
build/trt/Release/ndv_demo.exe
build/trt/Release/ndv_depth_trt.dll
build/depth/da3-small.engine
build/TensorRT/bin/       # NVIDIA TensorRT 런타임
data/nuscenes/            # --root로 변경 가능
```

첫 실행에서는 `--check`로 입력과 GPU 구성을 확인합니다. 오류가 없다면 옵션 없이 실행하세요. 장면 이름 순서로 한 번씩 재생하고 마지막 장면이 끝나면 창이 닫힙니다.

```powershell
.\build\trt\Release\ndv_demo.exe --check
.\build\trt\Release\ndv_demo.exe
```

#### 첫 실행에서 문제가 생기면

| 증상 | 확인할 내용 |
|---|---|
| CMake가 Vulkan 또는 `glslc`를 찾지 못함 | Vulkan SDK 설치 후 PowerShell을 다시 열고 `Test-Path "$env:VULKAN_SDK\Bin\glslc.exe"`가 `True`인지 확인합니다. |
| CUDA 도구 집합을 찾지 못함 | VS 2022의 C++ 워크로드와 Windows SDK를 먼저 설치하고 CUDA 설치 프로그램에서 Visual Studio Integration을 추가합니다. |
| `trtexec`, `NvInfer.h` 또는 `nvinfer_10.dll`을 찾지 못함 | `TENSORRT_ROOT`가 버전 폴더의 바로 위를 가리키지 않는지 확인합니다. 해당 경로 아래에 `bin/trtexec.exe`, `include/NvInfer.h`, `bin/nvinfer_10.dll`이 있어야 합니다. |
| 모델 변환 중 Python 또는 가중치가 없음 | 루트의 `.venv-da3/Scripts/python.exe`와 `weights/da3-small/`의 두 파일을 확인합니다. 생성된 ONNX가 오래된 경우 기존 ONNX를 다른 곳에 보관한 뒤 `ndv_engine`을 다시 빌드하세요. |
| 엔진을 열 수 없음 | 대상 GPU에서 선택한 엔진에 맞게 `ndv_engine` 또는 `ndv_engine_fp16`을 다시 실행하고 `--engine` 경로와 TensorRT 버전을 확인합니다. |
| `--check`에서 데이터 누락 | `--root`가 `samples`, `sweeps`, `v1.0-mini`의 공통 상위 폴더를 가리키는지 확인합니다. |

#### 프로젝트와 분리해서 실행하기

아래 명령은 `build/NeuralDriveView`에 로컬 실행용 폴더를 만듭니다. 첫 명령은 프로젝트의 실행 파일, 추론 모듈, 설정과 안내 문서만 설치합니다. 두 번째는 현재 GPU용 엔진과 TensorRT·CUDA 런타임 DLL을 추가합니다. 세 번째는 nuScenes mini의 6개 카메라 영상과 필요한 JSON 6개를 복사합니다. 데이터가 이미 있다면 세 번째 명령을 생략하고 `ndv.json`의 `dataRoot`에 경로를 지정해도 됩니다.

```powershell
cmake --install build/trt --config Release --prefix build/NeuralDriveView
cmake --install build/trt --config Release --prefix build/NeuralDriveView --component LocalRuntime
cmake --install build/trt --config Release --prefix build/NeuralDriveView --component LocalData
.\build\NeuralDriveView\ndv_demo.exe --check
.\build\NeuralDriveView\ndv_demo.exe
```

전체 폴더는 약 3.1GB입니다. 폴더를 옮겨도 실행 파일과 데이터의 상대 위치가 같으면 그대로 실행됩니다. Windows에 Vulkan 지원 NVIDIA 드라이버와 Visual C++ x64 런타임이 필요합니다. 다른 GPU에서는 해당 환경에 맞는 엔진을 준비하세요. 로컬 데이터와 외부 런타임을 포함한 폴더는 공개 저장소에 올리지 마세요. 기본 설치를 다시 실행해도 기존 설정이나 이전에 복사한 데이터는 삭제되지 않습니다.

FP16 엔진도 생성했다면 다음 명령으로 기존 로컬 설치 폴더에 추가할 수 있습니다. `LocalFP16`은 엔진만 복사합니다. 설치한 뷰어에서 항상 이 엔진을 사용하려면 `ndv.json`의 `engine` 값을 `models/da3-small-fp16.engine`으로 변경하세요.

```powershell
cmake --install build/trt --config Release --prefix build/NeuralDriveView --component LocalFP16
.\build\NeuralDriveView\ndv_demo.exe --engine build/NeuralDriveView/models/da3-small-fp16.engine
```

#### 설정과 진단

`ndv.json`은 UTF-8 JSON입니다. 재설치 시 기존 설정을 보존합니다. 상대 경로는 설정 파일이 있는 폴더를 기준으로 해석합니다.

```json
{
  "dataRoot": "data/nuscenes",
  "engine": "models/da3-small.engine"
}
```

- `--config FILE`로 실행 파일 옆의 `ndv.json` 대신 다른 설정 파일을 선택합니다. `--root PATH`, `--engine FILE`이 설정보다 우선하며 명령줄 상대 경로는 현재 작업 폴더 기준입니다.
- TensorRT는 실행 파일 옆의 `nvinfer_10.dll`, `TENSORRT_ROOT/bin`, 개발 빌드 경로 순서로 찾습니다. 설정 파일에서 `tensorRT`에 DLL 파일을 명시하면 이 경로를 우선합니다. 신뢰할 수 있는 설정 파일만 사용하세요.
- `--check`는 선택된 장면의 동기화된 입력이 참조하는 파일들의 존재와 크기를 확인합니다. 장면별 첫 묶음을 디코딩해 깊이를 추론한 뒤 CUDA와 Vulkan의 공유 버퍼를 창 없이 검사합니다. 나머지 JPEG의 내용까지 검사하지는 않습니다.

`--list`로 사용 가능한 장면을 확인하세요. `--scene`을 여러 번 지정하면 지정한 순서로 재생합니다. 아래 예시는 두 장면을 반복합니다.

```powershell
.\build\trt\Release\ndv_demo.exe --list
.\build\trt\Release\ndv_demo.exe --scene scene-0103 --scene scene-1100 --loop
```

| 조작 | 동작 |
|---|---|
| ← / → | 이전 또는 다음 장면으로 이동. 양 끝에서 순환 |
| Home | 현재 장면 처음부터 재생 |
| Space | 입력 일시 정지 또는 재개. 정지 중에도 시점 조작 가능 |
| M | 움직임 표시 켜기·끄기. 노란색은 후보 영역, 빨간색은 연속 추적한 영역 |
| 왼쪽 버튼을 누르고 좌우 드래그 | 자차 중심으로 360° 회전 |
| 왼쪽 버튼을 누르고 상하 드래그 | 고도각을 10~85°로 조절 |
| 마우스 휠 | 거리를 3~15m로 조절 |
| R | 기본 시점 복원 |
| Esc | 종료 |

C++에서 재생 목록과 Vulkan 창을 관리합니다. 장면을 바꾸거나 처음부터 다시 재생하면 이전 입력과 깊이 대기열을 닫고 노면 이력, 카메라 간 보정 이력, 움직임 추적과 정적 배경 누적을 초기화합니다. 시점과 추론 모델은 유지합니다. 새 관측이 준비될 때까지 자차만 표시합니다.

- `--root 경로`로 데이터 폴더를 지정합니다. 기본값은 `data/nuscenes`입니다.
- `--rotate`로 초당 20°씩 자동 회전합니다. `--frames N`은 장면마다 새 깊이를 최대 N회 표시한 뒤 넘어갑니다.
- `--ground-history`로 최근 5초간 노면 복원에 사용할 위치 수를 2~12 사이에서 정합니다. 기본값은 12입니다. `--ground-history 0`은 과거 영상 기반 복원과 현재 영상 기반 노면색 보완을 함께 끕니다.
- `--no-ground-fill`로 현재 영상에서 추정한 노면색만 끌 수 있습니다. 과거에 관측한 노면은 그대로 표시됩니다.
- `--no-edge-fill`로 인접 카메라를 이용한 가림 경계 보완만 끕니다. 카메라 간 깊이·색상 정합과 노면 복원은 유지됩니다.
- `--no-motion-shape`로 움직이는 표면의 깊이와 Gaussian 폭 보정만 끕니다. 움직임 추적과 정적 배경 누적에서의 제외는 유지됩니다.
- `--no-stabilization`으로 정적 배경의 영역별 깊이 보정을 끄고 주행 전환의 이동 한도를 기존 35cm로 되돌립니다. 공통 깊이 배율 보정, 정적 표면의 색상·법선 방향 누적과 움직임 추적은 유지됩니다.
- `--no-far-refine`으로 원거리 배경의 깊이 보정, 얇은 구조물의 폭 보정과 거리에 따른 장축 제한을 함께 끕니다. 정적 배경의 시간 누적은 별도로 제어합니다.
- `--no-surface-repair`로 물체 표면의 좁은 깊이 단차 보정을 끕니다. 움직임 추적과 카메라 간 정합은 유지합니다.
- `--no-seam-join`으로 인접 카메라의 Gaussian 위치를 맞추는 추가 보정을 끕니다. 기존 깊이·색상 정합과 단일 카메라의 깊이 단차 보정은 유지됩니다.
- `--no-motion-handoff`로 이동 물체의 카메라 간 촬영 시차 보정만 끕니다. 카메라별 움직임 추적은 유지됩니다.
- `--no-lod`로 원거리 Gaussian 병합을 끕니다. 깊이 보정과 시간 누적은 그대로 유지됩니다.
- TensorRT 빌드의 `--no-prefetch`는 표시 대기 중 Gaussian 생성을 끄고 화면 갱신 시점에 새 깊이를 확인합니다. 입력 전송과 추론은 계속 별도 스트림에서 실행됩니다.
- `--no-transition`으로 새 깊이를 즉시 표시합니다. 정적 배경 누적과 움직임 추적은 그대로 유지하므로 같은 장면에서 전환 효과만 비교할 수 있습니다.
- `--no-temporal`로 화면 전환, 정적 배경 누적, 움직임 추적과 형상 보정, 공통 깊이 배율 안정화를 함께 끕니다. 이때 M을 눌러도 강조할 영역이 없습니다. 노면 복원과 현재 영상 기반 보완은 유지되지만 직전 노면색과의 혼합 및 질감의 이동 보정은 꺼집니다.

### 5. 선택 사항 · PyTorch 및 LibTorch 비교 빌드

TensorRT 전용 뷰어에서는 `--depth tensorrt`가 기본값입니다. PyTorch나 LibTorch로 비교하려면 별도 폴더에서 아래 명령으로 빌드합니다. 이 빌드는 입력과 GPU 텐서 관리에 내장 Python을 사용하며 기본 추론기는 PyTorch입니다.

```powershell
cmake -S . -B build/interop -G "Visual Studio 17 2022" -A x64 -DNDV_CUDA_INTEROP=ON -DNDV_BUILD_DEMO=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build/interop --config Release --parallel
```

`build/interop/Release/ndv_demo.exe`를 실행하면 PyTorch로 재생합니다. LibTorch로 추론하려면 아래 명령을 실행하세요.

```powershell
cmake -S . -B build/interop -DNDV_DEPTH_TORCH=ON
cmake --build build/interop --config Release --target ndv_demo ndv_depth_torch ndv_torchscript
.\build\interop\Release\ndv_demo.exe --depth torchscript
```

## 처리 구조

```mermaid
flowchart LR
    A["6개 카메라"] --> B["촬영 시각 기준 입력 선택"]
    P["보정값과 차량 자세"] --> C["DA3-Small 깊이 추론"]
    B --> C
    C -->|깊이| R["카메라별 거리 보정과 경계 정제"]
    B -->|RGB| R
    P --> R
    R --> S["공통 배율 안정화"]
    S --> M["인접 카메라 깊이·색상 정합"]
    B -->|RGB| M
    P --> M
    M --> D["CUDA Gaussian 생성"]
    P --> D
    B -->|과거 RGB| H["CUDA 노면 복원"]
    C -->|과거 깊이| H
    P --> H
    H --> L["빈 영역 노면색 보완"]
    B -->|현재 RGB| L
    R -->|노면 깊이 기준| L
    Q -->|움직임 제외| L
    L --> J
    D --> Q["카메라별 움직임 추적 및 형상 안정화"]
    B -->|현재·직전 RGB| Q
    P --> Q
    Q --> A1["정적 배경의 영역별 깊이 안정화"]
    S --> A1
    A1 --> T["정적 배경 누적"]
    M --> U["가림 경계의 배경 표본 선택"]
    Q -->|움직임 제외| U
    U --> E
    T -->|직전 장면| S
    T --> J["실시간 화면 전환"]
    J --> E["가시성 판정과 깊이 정렬"]
    O["Orbit 시점"] --> E
    E --> F["CUDA와 Vulkan 공유 버퍼"]
    F --> G["Vulkan 렌더링"]
    V["자차 메시"] --> G
```

1. **입력 선택** — 전방 카메라(`CAM_FRONT`) 촬영 시각까지 도착한 각 카메라의 최신 영상을 선택합니다. 6장이 모이지 않았거나 촬영 시차가 150ms를 넘으면 해당 묶음을 건너뜁니다. TensorRT 빌드는 Windows Imaging Component로 1600×900 JPEG를 병렬 디코딩하고 336×189로 축소한 뒤 세로를 196픽셀로 맞춥니다. 비교 빌드는 OpenCV를 사용하므로 픽셀 값에 작은 차이가 생길 수 있습니다.
2. **깊이 추론** — 별도 스레드에서 DA3-Small이 6시점을 함께 처리해 카메라별 336×196 깊이 맵을 만듭니다. 카메라의 실제 배치와 모델이 예측한 위치를 이용해 공통 거리 배율을 추정합니다. 입력과 출력은 각각 최신 묶음 하나만 대기시킵니다.
   - **TensorRT 입력 전송** — 입력 스레드는 카메라 6장의 RGB를 고정 호스트 메모리에 담아 전용 CUDA 스트림으로 전송합니다. 이전 묶음의 추론이 진행 중이어도 다음 입력을 전송할 수 있습니다. 전송이 완료된 묶음만 추론 스레드에 넘깁니다.
   - **버퍼 재사용** — 입력 스레드는 노면 이력 수에 5개를 더한 RGB·깊이 버퍼 풀에서 빈 버퍼를 가져옵니다. 추론 중인 입력, 표시 대기 결과, 현재 관측과 노면 복원에 쓰는 과거 관측은 참조가 남아 있는 동안 덮어쓰지 않습니다.
3. **Gaussian 생성과 배경 누적** — CUDA가 깊이와 RGB를 차량 좌표로 역투영해 표면 방향과 크기를 구합니다. 좌표 원점은 차축 중점이며 +X는 전방, +Y는 왼쪽, +Z는 위쪽입니다.
   - 카메라 설치 높이와 방향을 이용해 영상 하단의 두 구간에서 평평한 노면까지의 예상 거리와 추론 깊이를 비교합니다. 두 구간의 배율이 일치하는 카메라가 3대 이상이면 카메라별로 거리를 보정합니다. 노면을 확인하기 어려운 카메라에는 유효한 배율의 중앙값을 적용합니다.
   - **물체 윤곽** — 깊이가 여러 픽셀에 걸쳐 바뀌는 곳에서는 가로·세로 방향으로 양쪽 3픽셀을 검사하고, 필요하면 6픽셀까지 확인합니다. 양끝의 깊이가 안정적이고 중간에 다른 물체가 끼지 않으며 색이 한쪽과 연속해서 일치할 때만 그쪽 깊이를 선택합니다.
   - **표면 찢어짐 완화** — 카메라 간 정합 후 Gaussian을 만들기 전에 각 카메라 깊이 맵을 가로·세로로 검사합니다. 주변보다 뒤로 밀린 폭 1~3픽셀의 띠에서 양쪽 3·4픽셀 지점의 역깊이 기울기와 주변 색상이 일치하면 같은 평면의 깊이로 되돌립니다. 보정 거리는 카메라 깊이 기준 최대 35cm입니다. 가로와 세로 추정이 서로 다르거나 앞에 얇은 물체가 끼면 보정을 건너뜁니다. 원본 깊이와 색상은 유지합니다.
   - **표면 방향과 크기** — 한 평면에서 역깊이가 일정한 기울기로 변하는 성질을 이용해 경사면과 깊이 단차를 구분합니다. 경계에서는 같은 표면에 속하는 이웃으로 기울기를 추정합니다. 먼 쪽 표면의 작은 빈틈은 단차를 가로지르는 방향으로만 Gaussian을 넓혀 보완합니다.
   - 차량 이동을 보정한 뒤 카메라 4대 이상에서 직전 관측과 비교한 배율 변화가 비슷하면 현재 깊이를 추가로 최대 ±20% 조정합니다. 이 단계와 아래의 시간 누적은 `--no-temporal`로 끌 수 있습니다.
   - 인접 카메라 6쌍의 겹치는 영역을 양방향으로 비교합니다. 두 방향의 추정이 일치하면 영상 가장자리의 거리 배율과 노출을 맞춥니다. 촬영 시차가 클수록 보정 강도를 낮추고, 시차가 100ms 이상인 쌍은 제외합니다.
   - 다시 투영한 점이 원래 위치에서 3픽셀 이내이고 주변 픽셀도 같은 표면으로 판단될 때만 국소 보정을 적용합니다. 이때 깊이는 최대 ±3.5%, 색상은 8비트 채널당 최대 ±12까지 조정합니다. `--no-temporal`을 사용해도 현재 영상 간 정합은 유지됩니다.
   - **카메라 경계의 3D 위치 보정** — 인접 카메라의 Gaussian을 서로 투영해 왕복 오차가 1.5픽셀 이내이고 색과 표면 방향이 비슷한 점을 찾습니다. 양쪽 3×3 영역에서 각각 3개 이상의 대응 표본이 필요합니다. 물체 윤곽에서는 배경이 멀어지는 방향도 일치해야 합니다. 각 카메라의 광선과 상대 표면의 접평면이 만나는 위치를 구하고 그 차이의 최대 45%만큼 중심을 이동합니다. 색과 화면에서 차지하는 각도는 유지합니다.
   - 위치 보정은 각 광선에서 추정한 차이가 5% 미만이면서 32cm 미만일 때만 적용합니다. 촬영 시차가 80ms 이상이면 건너뜁니다. 움직임 후보는 제외하고 양쪽에서 모두 추적 중인 점은 시차가 25ms 미만일 때만 보정합니다. `--no-temporal`에서는 움직임 정보 없이 현재 관측만 사용합니다.
   - **가림 경계 보완** — 한 카메라에 찍힌 배경을 인접 카메라로 투영합니다. 두 카메라의 위치 차이로 가림이 달라질 수 있는 방향에서 앞 물체와 배경의 깊이 차이를 확인합니다. 가려진 점은 바로 옆에 드러난 배경의 색과 왕복 투영 결과로 판단합니다. 움직임 후보를 제외하고 4×4픽셀당 최대 한 점을 선택합니다. 이 점의 위치와 색을 유지한 반투명 Gaussian을 노면 복원 뒤, 현재 관측을 그리기 전에 추가합니다. 보완된 표본은 다음 입력의 누적에 사용하지 않습니다.
   - **움직임 추적** — 각 카메라에서 8픽셀 간격으로 현재 표면을 직전 영상에 재투영합니다. 자차 이동을 보정한 예상 위치에서 좌우 12픽셀, 상하 2픽셀 이내의 밝기 무늬를 비교합니다. 수평 변위가 2픽셀 이상이고 깊이와 이동 방향이 이웃과 일치하면 후보로 분류합니다. 2픽셀 이동에는 더 엄격한 밝기 일치 조건을 적용합니다. 세 영상에 걸쳐 속도가 일관되면 같은 깊이의 주변 영역까지 추적합니다.
   - **움직이는 표면의 형상** — 추적 중인 영역에서 중심과 주변 점의 깊이 변화량을 비교합니다. 함께 다가오거나 멀어지는 움직임은 유지하고, 색과 깊이가 일치하는 점의 국소적인 깊이 변화만 현재 카메라 광선을 따라 줄입니다. 갑자기 늘어난 Gaussian의 장축도 제한하며 이전 영상의 색은 가져오지 않습니다. 이웃의 지지가 끊기면 새 변위가 기존 속도와 일치하는 경우에 한해 한 번 더 추적하고 그 영역의 형상 보정은 건너뜁니다.
   - **이동 물체의 촬영 시차 보정** — 두 카메라의 촬영 시차가 3ms를 넘고 80ms 미만일 때 자차 이동을 제외한 3D 변위를 비교합니다. 한쪽에서 두 번 이상 연속 추적한 표면은 다른 쪽에서 처음 움직임을 감지한 시점부터 연결할 수 있습니다. 두 영상에서 이동 방향과 속도가 비슷하고 예상 위치의 깊이와 색이 맞으면 먼저 촬영한 쪽의 Gaussian을 나중 촬영 시각에 맞춰 30cm 미만으로 이동합니다. 표시할 때만 위치를 바꾸므로 다음 추적에는 관측 당시의 위치를 사용합니다.
   - **원거리 배경** — 카메라 깊이가 10m를 넘고 지면보다 35cm 이상 높은 표면에서 좌우와 상하의 대칭 위치를 비교합니다. 평면에서는 깊이의 역수가 직선적으로 변하므로 양쪽 역깊이의 평균으로 경사를 유지하면서 중심의 역깊이를 최대 ±3.5% 조정합니다. 경사가 매끄러운 구간에서는 카메라 깊이가 14m에서 20m로 늘어날 때 방향별 탐색 반경을 16픽셀에서 40픽셀로 늘립니다. 움직임 후보나 급격한 깊이 변화가 나타나면 그 앞에서 멈춥니다.
   - **난간과 기둥** — 같은 원거리 영역에서 폭 1~3픽셀의 수평·수직 구조물이 길이 방향으로 이어지고 양쪽 배경보다 앞에 있으면 깊이를 유지합니다. 깊이 차가 작을 때는 양쪽의 색 대비도 확인합니다. 구조물의 폭 방향으로만 Gaussian을 좁히고 상세도 전환 시 주변 표본과 병합하지 않습니다. 대각선 난간이나 깊이 맵에서 배경과 구분되지 않는 구조물에는 적용되지 않을 수 있습니다.
   - **정적 배경의 위치** — 현재 관측을 차량의 이동과 회전을 반영해 직전 카메라에 투영합니다. 움직임 후보를 제외한 뒤 16×16픽셀 영역마다 깊이 변화율의 중앙값을 구합니다. 색과 표면이 안정된 표본이 32개 이상이고 절반 이상이 중앙값과 5%p 이내로 일치할 때 주변 영역의 보정값을 거리에 따라 섞습니다. 보정은 현재 영상의 광선을 따라 적용하고 Gaussian의 크기도 같은 비율로 조정합니다.
   - 같은 픽셀에 재투영되고 주변 3×3픽셀의 밝기 무늬까지 유지되면 직전 깊이를 더 많이 반영합니다. 장면이 바뀌거나 전방 촬영 간격이 150ms를 넘거나 자세가 급변하면 영역별 보정을 건너뜁니다. 원래 추론 깊이와 과거 노면 자료는 변경하지 않습니다.
   - 현재 점이나 이전 대응점이 움직임 후보 또는 추적 영역이면 정적 배경 누적에서 제외합니다. 나머지 영역에서는 같은 카메라에서 깊이·색상·표면 방향이 두 번 연속 일치하면 색상을 섞습니다. 세 번 연속 일치하면 표면의 법선 방향으로 중심 위치도 제한적으로 보정합니다.
   - 이전 장면에만 있는 표면은 추가하지 않습니다. 주변의 깊이나 색상이 크게 변한 곳, 촬영 시각이 같은 영상, 관측 간격이 300ms를 넘는 영상은 누적에서 제외합니다.
4. **노면 복원** — 차축 중점에서 반경 6.5m 이내의 평면을 4cm 간격으로 나누고 차량 자세를 이용해 각 지점을 과거 영상에 투영합니다. 카메라별로 추정한 노면 깊이와 맞고, 서로 0.7m 이상 떨어진 두 곳 이상에서 색상이 일치한 지점에 Gaussian을 만듭니다. 장면이 바뀌거나 입력 시각이 역전되거나 0.8초 넘게 끊기면 이력을 초기화합니다.
   - **출발·정차 시 사각지대** — 과거 영상으로 복원하지 못한 곳은 현재 여섯 카메라에서 노면색을 추정합니다. 32cm 간격으로 도로 평면을 각 영상에 투영하고, 깊이와 경사가 노면에 맞는 표본을 고릅니다. 움직임 후보, 가림, 강한 색상 경계와 반사를 걸러냅니다.
   - 주변 표본이 최소 8개일 때 거리와 색상 일치도에 따라 바닥색을 추정합니다. 관측 영역과 맞닿는 곳에서는 가까운 카메라 표본과 과거 영상에서 복원한 노면색을 참고해 추정한 쪽의 색을 조절합니다.
   - **밝기 안정화** — 차량 이동과 회전을 보정해 직전 화면의 같은 노면 위치와 색을 비교합니다. 현재도 표본이 충분한 곳에서만 작은 색상 변화를 완화합니다. 큰 조명 변화, 가림, 장면 변경, 전방 촬영 간격이 150ms를 넘는 경우에는 이전 색을 섞지 않습니다. 표시용 색상은 실제 관측 이력과 별도로 관리합니다.
   - **질감** — 주변 노면의 미세한 대비를 바탕으로 약한 무채색 무늬를 합성합니다. 연속된 차량 자세를 이용해 무늬를 노면에 고정합니다. 실제 차선이나 노면 무늬를 복원하는 기능은 아닙니다.
5. **실시간 화면 전환** — 현재 관측과 직전 관측만 사용합니다. 새 깊이가 들어오면 전방 카메라 촬영 간격의 75%에 걸쳐 화면을 갱신합니다. 차량의 평면 이동이 35cm 이하면 최대 60ms, 그보다 크면 최대 90ms 동안 이동량을 이어서 표시합니다. 이동량은 최대 1.25m까지 반영하며 전환 중에 새 입력이 도착하면 즉시 새 입력을 사용합니다.
   - 현재 배경과 복원 노면에 자차의 평면 이동과 방향 변화 일부를 적용한 뒤 최신 자세로 수렴시킵니다. 시간 누적에서 같은 정적 표면으로 확인된 점에만 이전 색상과 법선 방향 위치를 반영합니다. 움직임 후보와 추적 영역에는 정적 배경의 전환 보간을 적용하지 않습니다.
   - 장면 첫 입력, 전방 촬영 간격이 150ms를 넘는 경우, 자세가 급변한 경우에는 바로 최신 화면을 표시합니다. 일시 정지하면 전환을 끝내고 최신 관측에서 시점을 조작할 수 있습니다.
6. **표시** — CUDA가 화면에 표시할 위치를 기준으로 가시성을 판정하고 복원 노면을 먼저, 현재 관측한 Gaussian을 먼 곳부터 정렬합니다. Vulkan은 공유 버퍼 두 개를 번갈아 사용하며 세마포어로 쓰기와 읽기 완료를 확인합니다.
   - **표시 대기 시간 활용** — TensorRT 빌드는 스왑체인 이미지를 확보한 뒤 다음 표시 주기와 깊이 완료 이벤트를 함께 기다립니다. 새 깊이가 먼저 도착하면 CUDA에 Gaussian 생성을 요청하고 다음 주기에 정렬합니다. 한 화면에는 최대 한 묶음만 사용합니다. 대기 중에 더 새 결과가 오면 다음 화면에서 최신 결과를 사용합니다. 다음 촬영 시각의 영상을 미리 읽지 않습니다.
   - **거리별 상세도(LOD)** — 차축 중점에서 18~32m 사이에 카메라별 2×2 표본 묶음을 단계적으로 병합합니다. 32m 이후에도 네 점의 위치가 가깝고 색과 표면 방향이 유사한 경우에만 하나로 그립니다. 중심과 선형 RGB를 평균하고 표면을 따라 두 축의 폭을 늘립니다. 움직임 후보, 깊이 경계, 복원 노면은 병합에서 제외합니다. Orbit 시점이 가까워지거나 화면에서 표본이 커지면 저장해 둔 원본을 다시 사용합니다. 먼 곳의 미세한 무늬는 흐려질 수 있습니다.
   - **정렬** — 화면 가장자리에서는 Gaussian의 투영 크기와 창 해상도를 고려합니다. 중심이 화면 밖에 있어도 표면 일부가 화면에 걸칠 수 있으면 유지합니다. 가시성 검사를 통과한 표본만 모아 깊이순으로 정렬하며 같은 깊이에서는 원래 표본 순서를 유지합니다.
   - **메모리 재사용** — 현재와 직전 카메라 관측은 따로 보존하고 복원 노면은 한 격자만 유지합니다. 전환 중에는 가시성 판정과 최종 출력에 필요한 점의 위치를 각각 계산하므로 중간 장면 전체를 저장하지 않습니다. 장면 생성과 정렬은 동일한 CUDA 스트림에서 순차 실행하며 두 작업에 필요한 임시 메모리 중 더 큰 크기만큼 한 번 할당합니다.
   - **Vulkan 인덱스** — CUDA가 그리기 순서대로 채운 버퍼는 Vulkan 셰이더가 `gl_InstanceIndex`로 직접 읽습니다. CPU가 정렬하는 오프라인 뷰어는 별도의 인덱스 버퍼를 사용합니다.
   - **CUDA와 Vulkan 동기화** — C++ 추론 백엔드는 자세와 카메라 중심, 깊이 유효성 검사 결과를 전송할 때 고정된 호스트 메모리를 재사용합니다. 렌더링 스레드는 가시성 판정 직후 CUDA 이벤트로 표시 개수를 확인하고 정렬과 수집이 진행되는 동안 Vulkan 명령을 준비할 수 있습니다. Vulkan은 CUDA의 쓰기 완료 신호를 받은 뒤 버퍼를 읽고, CUDA는 Vulkan이 사용을 마친 버퍼에만 다시 씁니다.
   - **자차 합성** — 축간거리 2.76m인 가상 승용차 메시를 두 차축의 중점에 맞추고, 깊이 검사를 통해 주변 물체와의 가림을 처리합니다. 도장과 유리는 시선 방향에 따라 하늘과 지면을 단순화한 반사를 보여 줍니다. 유리는 불투명하게 처리하며, 실제 촬영 환경의 반사나 실내는 재현하지 않습니다.
   - **접지 그림자** — 차체 아래의 부드러운 그림자와 네 타이어의 좁은 접지 그림자를 자차 좌표에서 계산합니다. 노면에 가까운 Gaussian의 색만 어둡게 하며 높이 차가 7cm를 넘으면 효과를 줄이고 25cm 이상에서는 적용하지 않습니다. 실제 광원의 위치와 노면의 경사는 추정하지 않습니다.
   - Orbit 시점에서 가늘고 긴 Gaussian이 화면에 과도하게 커지면 표시용 복사본의 장축을 줄입니다. 자차에서 10~22m 사이에 장축의 투영 길이(1σ) 제한을 화면 높이의 1.4%에서 0.7%로 점차 낮춥니다. 빈틈을 줄이기 위해 장축을 줄일 때 단축 대비 최소 비율을 근거리 2배, 원거리 1.5배로 둡니다. 시점을 바꿔도 저장된 표면의 위치와 크기는 유지됩니다.

### 성능 목표와 한계

960×540에서 **표시 30 FPS 이상**, 새 영상 반영 10Hz 이상, 깊이 갱신 5Hz 이상을 목표로 합니다. 프레임 간격의 95백분위 목표는 33.3ms, 전방 입력부터 첫 표시 요청까지는 200ms입니다. 주행 뷰어는 약 50 FPS로 제한됩니다. 20ms 주기에서 TensorRT 결과 알림을 사용할 때는 표시 요청 전 준비 시간으로 2ms를 두고, `--no-prefetch`와 비교 빌드에서는 7ms를 둡니다. 처리가 더 오래 걸리면 준비되는 즉시 표시를 요청합니다.

실시간 뷰어를 시작하기 전에 환경 변수 `NDV_PROFILE`을 `1`로 설정하면 종료 시 프레임별 소요 시간(밀리초)과 정렬한 Gaussian 개수를 출력합니다. 아래 구간은 서로 겹치므로 합계를 프레임 간격으로 해석할 수 없습니다.

| 항목 | 측정 구간 |
|---|---|
| `generate`, `sort` | CUDA 이벤트로 측정한 장면 생성 시간과 가시성 판정·개수 복사·정렬·수집 시간 |
| `visible` | 해당 프레임에서 새로 정렬해 Vulkan에 전달한 Gaussian 개수입니다. 직전 버퍼를 그대로 쓰는 프레임은 0입니다. |
| `cudaHost` | CPU가 CUDA 장면 생성을 요청하고 정렬을 요청해 표시 개수와 통계를 확인하는 시간의 합계. 두 요청 사이의 표시 대기는 제외합니다. |
| `generationLead` | 장면 생성 요청을 마친 시점부터 표시 준비를 시작할 때까지의 시간. GPU 실행과 겹칠 수 있습니다. |
| `depthToPresent` | TensorRT 깊이 결과 완성부터 해당 관측의 첫 Vulkan 표시 요청 직전까지의 시간. 입력 처리, 추론 및 실제 모니터 표시는 제외합니다. 새 관측이 없거나 해당 시각을 제공하지 않으면 0입니다. |
| `signal` | CUDA가 Vulkan에 쓰기 완료 신호를 보내도록 요청하는 CPU 호출 시간 |
| `reuseHost` | 현재 화면의 표시 요청 후 다음 쓰기 버퍼의 재사용 대기를 미리 등록하는 CPU 호출 시간 |
| `handoff` | 이번에 쓴 버퍼의 재사용 대기 전후를 CUDA 이벤트로 측정한 시간. 대기는 보통 이전 표시 요청 직후에 시작됩니다. |
| `previousGpu` | 직전 프레임의 Vulkan GPU 시간 |

**사각지대의 바닥색은 주변 영상에서 추정한 값입니다.** 보이지 않는 차선, 연석, 장애물의 존재나 위치를 알 수 없습니다. 노면 표본이 부족한 곳은 비어 있을 수 있습니다. 평면 가정 때문에 경사로와 보도 경계에서는 거리와 색이 어긋날 수 있습니다.

깊이 오차가 큰 외곽 물체나 가느다란 난간은 여전히 늘어지거나 끊겨 보일 수 있습니다. 주변과 색이 같은 얕고 좁은 홈은 표면 보정으로 평평해질 수 있습니다. 인접 카메라가 함께 확인할 수 있는 경계가 적어 화면 전체의 빈틈 감소 효과는 제한적입니다. 두 카메라 모두에서 보이지 않는 배경은 복원할 수 없습니다. 실시간 전환은 움직이는 물체의 중간 궤적을 예측하지 않으므로 물체 위치가 갑자기 바뀌거나 배경과의 경계가 일시적으로 어긋날 수 있습니다.

움직임 추적은 카메라별 영상의 작은 영역을 따라갑니다. 물체 종류를 식별하거나 카메라 사이에서 물체 ID를 유지하지 않습니다. 작은 보행자, 무늬가 적은 물체, 카메라를 향해 곧장 이동하는 물체는 추적이 끊기거나 형상 보정이 적용되지 않을 수 있습니다. 깊이 오차로 정지한 배경을 움직임으로 판단할 수도 있습니다. M을 눌러 표시하는 색은 화면 출력에만 적용됩니다.

## 오프라인 장면 생성

[DA3Metric-Large 가중치](https://huggingface.co/depth-anything/DA3METRIC-LARGE/tree/main)의 `config.json`과 `model.safetensors`를 `weights/da3metric-large/`에 둡니다. 위에서 만든 `.venv-da3`와 `build/interop`을 그대로 사용합니다.

### 선택적 LiDAR 보정

`tools.depth_input`과 `tools.drive`는 카메라별로 미터 단위 깊이를 추정합니다. `--depth-mode`로 LiDAR를 이용한 거리 배율 보정 방식을 선택합니다.

| 모드 | 동작 |
|---|---|
| `auto` 기본값 | 사용 가능한 LiDAR 관측점이 있는 카메라만 보정합니다. |
| `camera` | 카메라만 사용합니다. |
| `lidar` | 카메라 6대 모두 보정할 수 있어야 합니다. |

### 고정 장면 열기

다음 명령은 `scene-0061`의 20번째 키프레임을 Gaussian 파일로 저장한 뒤 자차 메시와 함께 표시합니다.

```powershell
.\.venv-da3\Scripts\python.exe -m tools.depth_input --scene scene-0061 --frame 20 --infer --gaussian --align --ground-history 8
$scene = "outputs/dense/scene-0061-020/depth-auto-aligned-ground.ndvg"
.\build\interop\Release\ndv_init.exe --orbit --gaussian $scene --vehicle
```

- `--refine`은 RGB와 깊이 경계를 이용해 깊이를 정제하고 표면의 세부 정도에 따라 Gaussian 간격을 바꿉니다.
- `--align`은 `--refine`을 포함하며 인접 카메라의 중첩부에서 깊이와 색상을 맞춥니다.
- `--ground-history 8`은 같은 장면의 이전 키프레임 최대 8개에서 관측한 노면을 자차 주변에 보완합니다.
- 점군이 필요하면 `--gaussian`과 `--ground-history 8`을 빼고 `--ply`를 사용합니다. 생성한 파일은 뷰어의 `--orbit --cloud` 옵션으로 엽니다.

### 주행 구간 재생과 MP4 저장

기본 구간은 `scene-0061`의 12~28번째 키프레임입니다. 먼저 카메라 간 정합을 적용한 구간을 생성합니다. 다음으로 같은 구간에서 정적 표면을 누적하고 움직임 후보를 분리해 부드러운 전환을 위한 재생 목록을 만듭니다.

```powershell
.\.venv-da3\Scripts\python.exe -m tools.drive --align
.\.venv-da3\Scripts\python.exe -m tools.drive --smooth
$drive = "build/drive-scene-0061-012-028-auto-aligned-temporal-dynamic/smooth.txt"
.\build\interop\Release\ndv_init.exe --orbit --drive $drive
```

다른 구간은 `--scene`, `--first`, `--last`로 지정합니다. 한 장면에서 연속된 키프레임 2~24개를 선택하고, 준비와 영상 저장 명령에 같은 구간과 깊이 모드를 사용하세요. 재생 목록과 같은 폴더에 있는 `.ndvg`와 `.motion` 파일도 필요합니다.

MP4로 저장하려면 `imageio-ffmpeg`가 설치된 환경에서 다음 명령을 실행합니다. 출력은 `outputs/drive-scene-0061-012-028-auto-aligned-temporal-dynamic-smooth.mp4`입니다.

```powershell
.\.venv-da3\Scripts\python.exe -m tools.drive --smooth --video --viewer .\build\interop\Release\ndv_init.exe
```

오프라인 전환은 앞뒤 키프레임을 같은 가상 시점에서 그린 뒤 정적 배경을 혼합합니다. 움직임 후보와 자차는 시간상 가까운 장면을 사용합니다. 중간 시점의 실제 물체 궤적은 복원하지 않으므로 물체가 갑자기 이동하거나 잔상이 남을 수 있습니다.

## Vulkan 단독 실행

Python과 CUDA 없이 합성 장면이나 이미 생성한 파일을 열 수 있습니다. Visual Studio 2022, CMake, Vulkan SDK를 사용해 기본 뷰어를 빌드합니다.

```powershell
cmake -S . -B build/vs2022 -G "Visual Studio 17 2022" -A x64
cmake --build build/vs2022 --config Release --parallel
ctest --test-dir build/vs2022 -C Release --output-on-failure
.\build\vs2022\Release\ndv_init.exe --orbit --gaussian
```

`--gaussian` 뒤에 NDVG 파일 경로를 붙이면 고정 장면을 엽니다. `--vehicle`을 추가하면 자차 메시를 표시합니다. 주행 재생 목록은 `--orbit --drive` 뒤에 파일 경로를 지정합니다. 마우스 시점 조작과 R, Esc는 실시간 뷰어와 같습니다.

### Gaussian 메모리 배치

`native/gaussian.h`와 `native/gaussian.vert`는 16바이트 정렬의 64바이트 레코드를 공유합니다. 각 행은 float32 값 네 개입니다.

| 바이트 오프셋 | 값 | 의미 |
|---:|---|---|
| 0 | `x, y, z, opacity` | 차축 중점 기준 위치(m)와 불투명도 |
| 16 | `qx, qy, qz, qw` | 주축 좌표를 차량 좌표로 회전하는 단위 쿼터니언 |
| 32 | `sx, sy, sz, confidence` | 주축별 표준편차(m)와 렌더링 가중치 |
| 48 | `r, g, b, seconds` | 선형 RGB와 장면 시작 후 촬영 시각(초) |

NDVG v1은 16바이트 헤더 뒤에 레코드를 저장합니다. 헤더는 ASCII `NDVG`와 little-endian uint32 세 개로 구성되며 순서대로 버전, 레코드 크기, 레코드 수입니다. v2는 헤더 뒤에 노면 레코드 수를 uint32로 추가하고 노면을 배열 앞에 둡니다.

## 소스 배포본 만들기

프로젝트 루트에서 CMake 3.20 이상으로 실행합니다. Git, GPU, SDK, 데이터셋 없이도 소스를 묶을 수 있습니다.

```powershell
cmake -P packaging/source.cmake
```

`build/release/`에 소스 ZIP과 SHA-256 체크섬을 만듭니다. [파일 목록](packaging/source.cmake)에 명시한 코드, 셰이더, 테스트, 빌드 설정, 문서와 라이선스만 포함합니다. 새 소스 파일을 추가했다면 목록도 갱신하세요. 배포 전에는 빈 폴더에 ZIP을 풀고 [Vulkan 단독 실행](#vulkan-단독-실행) 절차로 빌드와 테스트를 확인하세요.

TensorRT 빌드에서도 데이터셋과 엔진 없이 기본 테스트를 실행할 수 있습니다. [3절](#3-c-tensorrt-뷰어-빌드)의 CMake 구성 이후 모든 테스트 실행 파일을 빌드합니다. 창 테스트 중에는 별도 입력 없이 자동으로 시점과 창 크기가 바뀌고 종료됩니다.

```powershell
cmake --build build/trt --config Release --parallel
ctest --test-dir build/trt -C Release --output-on-failure
```

## 주요 파일

두 데모 빌드는 `ndv_playback`에서 실행 옵션을 해석하고 재생 목록을 관리합니다. 재생 목록은 `Replay`를 통해 입력을 받고, Vulkan 뷰어에는 `LiveSource`로 프레임을 전달합니다. TensorRT 빌드에서 장면을 변경하거나 다시 시작하면 이전 입력·추론 스레드가 종료된 뒤 새 장면의 재생 시계와 노면 이력이 시작됩니다. 추론 엔진과 CUDA 버퍼 풀은 장면 간에 재사용합니다.

CUDA는 새 깊이 묶음이 들어올 때 장면을 생성합니다. Orbit 시점만 바뀌면 저장된 장면에서 보이는 Gaussian을 다시 골라 깊이순으로 정렬합니다. 두 단계는 같은 CUDA 스트림에서 임시 메모리를 재사용합니다. `orderForVulkan()`이 반환할 때는 표시 개수와 통계만 확정됩니다. Vulkan은 CUDA가 공유 버퍼에 쓰기를 마쳤다는 세마포어 신호를 기다린 뒤 그립니다.

Vulkan 창과 오프스크린 출력은 `ScenePass`에서 같은 방식으로 자차와 배경을 합성합니다. 창 크기가 바뀌면 스왑체인과 화면 크기에 의존하는 리소스를 다시 만듭니다. CUDA와 공유하는 두 버퍼는 그대로 유지합니다. 현재 버퍼를 다시 그릴 때는 CUDA 신호를 다시 기다리지 않습니다. 새 버퍼로 전환하는 시점에 이전 버퍼를 CUDA가 재사용할 수 있도록 신호를 보냅니다.

| 경로 | 역할 |
|---|---|
| `native/demo.cpp`, `native/demo_options.cpp` | C++ 실행 진입점, 실행 옵션 해석과 장면 선택 |
| `native/demo_playback.cpp` | 일시 정지, 장면 이동, 반복 재생과 장면별 프레임 제한 |
| `native/demo.h`, `native/live_input.h` | 재생 설정, 입력과 뷰어가 주고받는 프레임 및 조작 인터페이스 |
| `native/demo_paths.cpp`, `packaging/demo.cmake` | TensorRT 뷰어 경로 설정, 시작 진단과 로컬 폴더 설치 |
| `packaging/source.cmake` | 소스 배포 파일 목록, ZIP과 SHA-256 체크섬 생성 |
| `native/demo_session.h`, `native/demo_session.cpp` | 장면별 입력·추론 스레드, 최신 묶음 대기열과 노면 이력 관리 |
| `native/demo_trt.cpp` | TensorRT 모듈 로드, 영상 준비, CUDA 버퍼 관리와 깊이 추론 |
| `native/nuscenes.cpp`, `native/camera_image.cpp` | nuScenes 동기화, 카메라 좌표 변환, JPEG 디코딩과 축소 |
| `tools/export_da3.py` | DA3-Small 모델 변환 |
| `native/demo_python.cpp`, `neuraldrive/native_depth.py` | 비교 빌드의 내장 Python과 TorchScript 추론 모듈 연동 |
| `native/depth_backend.h`, `native/depth_trt.cpp`, `native/depth_torch.cpp` | 공통 추론 인터페이스와 TensorRT 및 LibTorch 구현 |
| `native/depth_geometry.h`, `native/depth_entry.cu` | 카메라 자세 인코딩, CUDA 전처리와 거리 배율 복원 |
| `neuraldrive/dataset.py`, `neuraldrive/live_source.py` | 장면 목록과 보정값 관리, CUDA 텐서 주소와 카메라 정보 전달 |
| `neuraldrive/stream.py`, `neuraldrive/small.py` | 촬영 시각 기반 입력과 비동기 깊이 추론 |
| `neuraldrive/live_ground.py`, `native/live_road.cuh` | 과거 관측 선택과 실시간 노면 복원 |
| `native/live_ground_fill.cuh` | 사각지대의 노면색 추정, 경계 보정, 밝기 안정화와 질감 합성 |
| `native/live_surface.cuh` | 노면을 기준으로 카메라별 거리 보정, 물체 경계 정제 및 좁은 깊이 단차 보정 |
| `native/live_overlap.cuh` | 인접 카메라의 양방향 재투영, 깊이·색상 정합, 표면 위치 보정과 가림 경계의 배경 표본 선택 |
| `native/live_motion.cuh` | 자차 이동 보정 후 영상 영역별 변위 탐색, 속도 추적, 움직이는 표면의 깊이·장축 보정과 누적 제외 영역 생성 |
| `native/live_handoff.cuh` | 인접 카메라의 3D 이동량 비교와 촬영 시차에 따른 표시 위치 보정 |
| `native/live_temporal.cuh` | 깊이 배율 안정화, 정적 표면 누적과 가림 판정 |
| `native/live_stability.cuh` | 자차 이동 보정 후 영역별 깊이 변화 추정과 정적 배경의 3D 위치 안정화 |
| `native/live_background.cuh` | 원거리 표면의 경사와 가림 경계를 고려한 역깊이 보정, 얇은 난간·기둥 판별 |
| `native/live_cuda.cu`, `native/live_buffers.cuh` | CUDA 스트림과 이벤트 관리, 현재·직전 프레임 보관 및 임시 메모리 할당 |
| `native/live_generate.cu`, `native/live_gaussian.cuh` | 카메라 정합, Gaussian 생성, 움직임 보정, 시간 누적 및 노면 복원 |
| `native/live_transition.h`, `native/live_visibility.cuh` | 전환 시점의 자세와 표면 위치 계산, 상세 수준(LOD) 선택, 가시성 판정 및 깊이 키 생성 |
| `native/live_order.cu` | 보이는 표본 선별, 같은 깊이의 입력 순서를 유지하는 CUB 기수 정렬, Vulkan 공유 버퍼에 기록 |
| `native/live.cpp`, `native/drive_pacer.h` | 새 깊이 입력 처리, 시점 변경에 따른 정렬 요청, 표시 주기 조절 |
| `native/interop.cpp`, `native/live_exchange.cpp` | CUDA와 Vulkan의 외부 메모리 공유, 두 버퍼의 소유권 전환과 세마포어 동기화 |
| `native/window.cpp`, `native/display.cpp` | Win32 창과 Orbit 조작, 스왑체인 이미지 획득, 명령 제출 및 화면 표시 |
| `native/scene_pass.cpp`, `native/transition.cpp` | 창과 오프스크린의 공통 그리기 명령, 자차 합성, 녹화 장면 간 전환 |
| `native/gaussian_renderer.cpp` | Gaussian 그리기 파이프라인, 고정 장면의 CPU 정렬, CUDA가 정렬한 버퍼의 직접 렌더링 |
| `native/vehicle.cpp`, `native/vehicle.frag`, `native/vehicle_shadow.glsl` | 자차 메시, 재질과 접지 그림자 |
| `tools/depth_input.py`, `tools/drive.py` | 오프라인 장면 생성, 주행 재생 목록과 영상 출력 |
| `neuraldrive/ground.py`, `neuraldrive/temporal.py` | 오프라인 노면 보완과 시간 누적 |
