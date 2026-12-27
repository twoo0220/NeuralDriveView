# NeuralDriveView

nuScenes mini의 카메라 6대가 촬영한 영상을 재생하면서 차량 주변을 3D로 구성하는 연구용 뷰어입니다. 마우스로 자차 주위를 360° 회전하거나 시점의 높이와 거리를 바꿀 수 있습니다. 실제 차량 제어나 운전 판단에는 사용하지 않습니다.

| 실행 방식 | 필요한 입력 | 결과 |
|---|---|---|
| [실시간 주행 Orbit](#실시간-주행-orbit) | 카메라 영상, 보정값, 차량 자세, DA3-Small | 새 영상으로 갱신되는 Vulkan 화면 |
| [오프라인 장면 생성](#오프라인-장면-생성) | nuScenes 키프레임, DA3Metric-Large, 선택적 LiDAR | 고정 장면, 주행 재생 목록, MP4 |
| [Vulkan 단독 실행](#vulkan-단독-실행) | C++ 빌드 환경과 Vulkan GPU | 합성 장면 또는 미리 생성한 장면을 보는 Orbit 뷰어 |

## 다른 PC에서 시작하기

Windows x64 PowerShell에서 아래 명령으로 소스를 받고 이후 명령은 모두 저장소 루트에서 실행합니다. Git 없이 GitHub의 **Code → Download ZIP**을 사용했다면 압축을 풀고 `CMakeLists.txt`가 보이는 폴더로 이동하세요.

```powershell
git clone https://github.com/twoo0220/NeuralDriveView.git
Set-Location NeuralDriveView
```

- **그래픽 환경만 확인**하려면 [Vulkan 단독 실행](#vulkan-단독-실행)으로 이동하세요. 합성 도로와 차량을 마우스로 회전할 수 있습니다. 데이터셋, CUDA, TensorRT, 모델 가중치가 필요 없습니다.
- **녹화 주행을 재생**하려면 [실시간 주행 Orbit](#실시간-주행-orbit)의 1~4절을 순서대로 진행하세요. 첫 빌드에서 모델을 변환한 뒤에는 C++ 실행 파일로 재생합니다. 5절과 오프라인 경로는 선택 사항입니다.
- 구현 구조와 향후 작업은 [처리 구조](#처리-구조)와 [남은 개발 계획](#남은-개발-계획)에서 확인할 수 있습니다.

## 라이선스와 별도 준비 자료

이 저장소의 프로젝트 소스에는 [Apache License 2.0](LICENSE)이 적용됩니다. 아래 자료는 저장소에서 제외했습니다. 각 제공처에서 이용 조건을 확인하고 직접 준비하세요.

| 자료 | 준비 방법과 사용 범위 |
|---|---|
| nuScenes mini | [공식 다운로드](https://www.nuscenes.org/download)에서 가입 및 로그인 후 v1.0-mini를 받습니다. [제공자 안내](https://www.nuscenes.org/data-format)에 따라 무료 이용은 비상업용이며 상업적 사용은 별도 라이선스를 확인하세요. 영상, 센서 기록, 메타데이터와 이를 이용한 렌더링 결과는 로컬에서만 관리합니다. |
| Depth Anything 3 | [공식 코드](https://github.com/ByteDance-Seed/Depth-Anything-3), [DA3-Small](https://huggingface.co/depth-anything/DA3-SMALL), [DA3Metric-Large](https://huggingface.co/depth-anything/DA3METRIC-LARGE)는 각 제공 페이지에서 Apache 2.0으로 표시됩니다. 필요한 가중치만 내려받고 ONNX와 추론 엔진은 로컬에서 생성합니다. 다른 체크포인트는 해당 모델 카드의 조건을 확인하세요. |
| NVIDIA CUDA 및 TensorRT | [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit-archive)과 [TensorRT SDK](https://developer.nvidia.com/tensorrt/download/10x)를 직접 설치하세요. SDK, 헤더, 라이브러리와 런타임 DLL을 함께 배포하려면 해당 버전의 [CUDA 약관](https://docs.nvidia.com/cuda/eula/index.html)과 [TensorRT 약관](https://docs.nvidia.com/deeplearning/tensorrt/sla/index.html)에서 허용한 파일과 조건을 먼저 확인하세요. |
| 빌드 도구 | [Visual Studio 2022](https://visualstudio.microsoft.com/vs/older-downloads/), [CMake](https://cmake.org/download/), [Vulkan SDK](https://vulkan.lunarg.com/sdk/home#windows), 모델 변환용 [Python 3.12](https://www.python.org/downloads/windows/)를 각 제공처에서 설치합니다. |

**배포 시 주의** — `build/NeuralDriveView`에 `LocalRuntime`이나 `LocalData`를 설치하면 외부 런타임, 엔진 또는 주행 데이터가 들어갑니다. 폴더 전체를 GitHub Release에 첨부하지 마세요. 다른 PC에는 소스를 복제하고 해당 PC에서 필요한 자료를 다시 준비하는 방식을 권장합니다.

## 실시간 주행 Orbit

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

대상 GPU용 엔진이 없다면 다음 명령을 한 번 실행하세요. `ndv_engine`은 모델을 `build/depth/da3-small.onnx`로 내보내고 `trtexec`로 엔진을 만듭니다. GPU나 TensorRT 버전이 달라지면 엔진을 다시 생성하세요. 직접 생성한 신뢰할 수 있는 모델과 엔진만 불러오세요.

```powershell
cmake --build build/trt --config Release --target ndv_engine
```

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
| 엔진을 열 수 없음 | 대상 GPU에서 `ndv_engine`을 다시 실행하고 `--engine` 경로와 사용 중인 TensorRT 버전을 확인합니다. |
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
- `--no-transition`으로 새 깊이를 즉시 표시합니다. 정적 배경 누적과 움직임 추적은 그대로 유지하므로 같은 장면에서 전환 효과만 비교할 수 있습니다.
- `--no-temporal`로 화면 전환, 정적 배경 누적, 움직임 추적과 공통 깊이 배율 안정화를 함께 끕니다. 이때 M을 눌러도 강조할 영역이 없습니다. 노면 복원과 현재 영상 기반 보완은 유지되지만 직전 노면색과의 혼합 및 질감의 이동 보정은 꺼집니다.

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
    D --> Q["카메라별 움직임 추적"]
    B -->|현재·직전 RGB| Q
    P --> Q
    Q --> T["정적 배경 누적"]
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
3. **Gaussian 생성과 배경 누적** — CUDA가 깊이와 RGB를 차량 좌표로 역투영해 표면 방향과 크기를 구합니다. 좌표 원점은 차축 중점이며 +X는 전방, +Y는 왼쪽, +Z는 위쪽입니다.
   - 카메라 설치 높이와 방향을 이용해 영상 하단의 두 구간에서 평평한 노면까지의 예상 거리와 추론 깊이를 비교합니다. 두 구간의 배율이 일치하는 카메라가 3대 이상이면 카메라별로 거리를 보정합니다. 노면을 확인하기 어려운 카메라에는 유효한 배율의 중앙값을 적용합니다.
   - **물체 윤곽** — 깊이가 여러 픽셀에 걸쳐 바뀌는 곳에서는 가로·세로 방향으로 양쪽 3픽셀을 검사하고, 필요하면 6픽셀까지 확인합니다. 양끝의 깊이가 안정적이고 중간에 다른 물체가 끼지 않으며 색이 한쪽과 연속해서 일치할 때만 그쪽 깊이를 선택합니다.
   - **표면 방향과 크기** — 한 평면에서 역깊이가 일정한 기울기로 변하는 성질을 이용해 경사면과 깊이 단차를 구분합니다. 경계에서는 같은 표면에 속하는 이웃으로 기울기를 추정합니다. 먼 쪽 표면의 작은 빈틈은 단차를 가로지르는 방향으로만 Gaussian을 넓혀 보완합니다.
   - 차량 이동을 보정한 뒤 카메라 4대 이상에서 직전 관측과 비교한 배율 변화가 비슷하면 현재 깊이를 추가로 최대 ±20% 조정합니다. 이 단계와 아래의 시간 누적은 `--no-temporal`로 끌 수 있습니다.
   - 인접 카메라 6쌍의 겹치는 영역을 양방향으로 비교합니다. 두 방향의 추정이 일치하면 영상 가장자리의 거리 배율과 노출을 맞춥니다. 촬영 시차가 클수록 보정 강도를 낮추고, 시차가 100ms 이상인 쌍은 제외합니다.
   - 다시 투영한 점이 원래 위치에서 3픽셀 이내이고 주변 픽셀도 같은 표면으로 판단될 때만 국소 보정을 적용합니다. 이때 깊이는 최대 ±3.5%, 색상은 8비트 채널당 최대 ±12까지 조정합니다. `--no-temporal`을 사용해도 현재 영상 간 정합은 유지됩니다.
   - **움직임 추적** — 각 카메라에서 8픽셀 간격으로 현재 표면을 직전 영상에 재투영합니다. 자차 이동을 보정한 예상 위치에서 좌우 12픽셀, 상하 2픽셀 이내의 밝기 무늬를 비교합니다. 수평 변위가 3픽셀 이상이고 깊이와 이동 방향이 이웃과 일치하면 후보로 분류합니다. 세 영상에 걸쳐 이동 속도가 일관되면 같은 깊이의 주변 영역까지 추적 범위를 넓힙니다.
   - 현재 점이나 이전 대응점이 움직임 후보 또는 추적 영역이면 현재 점을 그대로 표시합니다. 나머지 영역에서는 같은 카메라에서 깊이·색상·표면 방향이 두 번 연속 일치하면 색상을 섞습니다. 세 번 연속 일치하면 표면의 법선 방향으로 중심 위치도 제한적으로 보정합니다.
   - 이전 장면에만 있는 표면은 추가하지 않습니다. 주변의 깊이나 색상이 크게 변한 곳, 촬영 시각이 같은 영상, 관측 간격이 300ms를 넘는 영상은 누적에서 제외합니다.
4. **노면 복원** — 차축 중점에서 반경 6.5m 이내의 평면을 4cm 간격으로 나누고 차량 자세를 이용해 각 지점을 과거 영상에 투영합니다. 카메라별로 추정한 노면 깊이와 맞고, 서로 0.7m 이상 떨어진 두 곳 이상에서 색상이 일치한 지점에 Gaussian을 만듭니다. 장면이 바뀌거나 입력 시각이 역전되거나 0.8초 넘게 끊기면 이력을 초기화합니다.
   - **출발·정차 시 사각지대** — 과거 영상으로 복원하지 못한 곳은 현재 여섯 카메라에서 노면색을 추정합니다. 32cm 간격으로 도로 평면을 각 영상에 투영하고, 깊이와 경사가 노면에 맞는 표본을 고릅니다. 움직임 후보, 가림, 강한 색상 경계와 반사를 걸러냅니다.
   - 주변 표본이 최소 8개일 때 거리와 색상 일치도에 따라 바닥색을 추정합니다. 관측 영역과 맞닿는 곳에서는 가까운 카메라 표본과 과거 영상에서 복원한 노면색을 참고해 추정한 쪽의 색을 조절합니다.
   - **밝기 안정화** — 차량 이동과 회전을 보정해 직전 화면의 같은 노면 위치와 색을 비교합니다. 현재도 표본이 충분한 곳에서만 작은 색상 변화를 완화합니다. 큰 조명 변화, 가림, 장면 변경, 전방 촬영 간격이 150ms를 넘는 경우에는 이전 색을 섞지 않습니다. 표시용 색상은 실제 관측 이력과 별도로 관리합니다.
   - **질감** — 주변 노면의 미세한 대비를 바탕으로 약한 무채색 무늬를 합성합니다. 연속된 차량 자세를 이용해 무늬를 노면에 고정합니다. 실제 차선이나 노면 무늬를 복원하는 기능은 아닙니다.
5. **실시간 화면 전환** — 현재 관측과 직전 관측만 사용합니다. 새 깊이가 들어오면 전방 카메라 촬영 간격의 75% 동안 최대 60ms에 걸쳐 화면을 갱신합니다. 전환 중에 새 입력이 도착하면 즉시 새 입력을 사용합니다.
   - 현재 배경과 복원 노면에 자차의 평면 이동과 방향 변화 일부를 적용한 뒤 최신 자세로 수렴시킵니다. 시간 누적에서 같은 정적 표면으로 확인된 점에만 이전 색상과 법선 방향 위치를 반영합니다. 움직임 후보와 추적 영역은 최신 위치와 색상을 유지합니다.
   - 장면 첫 입력, 전방 촬영 간격이 150ms를 넘는 경우, 자세가 급변한 경우에는 바로 최신 화면을 표시합니다. 일시 정지하면 전환을 끝내고 최신 관측에서 시점을 조작할 수 있습니다.
6. **표시** — CUDA가 화면에 표시할 위치를 기준으로 가시성을 판정하고 복원 노면을 먼저, 현재 관측한 Gaussian을 먼 곳부터 정렬합니다. Vulkan은 공유 버퍼 두 개를 번갈아 사용하며 세마포어로 쓰기와 읽기 완료를 확인합니다. 중간 화면은 별도 버퍼에 만들며 다음 깊이 추론과 배경 누적에 재사용하지 않습니다.
   - Orbit 시점에서 가늘고 긴 Gaussian이 화면에 과도하게 커지면 표시용 복사본의 장축을 줄입니다. 장축의 투영 길이(1σ)는 화면 높이의 1.4%를 기준으로 제한하되 3차원 장축을 단축의 두 배보다 짧게 줄이지 않습니다. 시점을 바꿔도 저장된 표면의 위치와 크기는 유지됩니다.

### 성능 목표와 한계

960×540에서 표시 30 FPS 이상, 새 영상 반영 10Hz 이상, 깊이 갱신 5Hz 이상을 목표로 합니다. 프레임 간격의 95백분위 목표는 33.3ms, 전방 입력부터 첫 표시 요청까지는 200ms입니다. 주행 뷰어는 약 50 FPS로 제한됩니다. 실시간 뷰어는 20ms 주기 중 처음 7ms를 장면 준비와 렌더링에 배정합니다. 처리가 더 오래 걸리면 준비되는 즉시 표시를 요청합니다.

실시간 뷰어를 시작하기 전에 환경 변수 `NDV_PROFILE`을 `1`로 설정하면 종료 시 C++에서 프레임별 소요 시간을 밀리초 단위로 출력합니다. `generate`와 `sort`는 CUDA 이벤트로 측정한 장면 생성과 가시성 판정·정렬·수집 시간입니다. `handoff`는 미리 요청한 버퍼 재사용 대기 시간이고, `signal`은 완료 신호를 요청하는 CPU 호출 시간입니다. `previousGpu`는 직전 프레임의 Vulkan GPU 시간입니다. 서로 겹치는 구간이 있어 이 값을 모두 더하면 실제 프레임 간격과 다를 수 있습니다.

**사각지대의 바닥색은 주변 영상에서 추정한 값입니다.** 보이지 않는 차선, 연석, 장애물의 존재나 위치를 알 수 없습니다. 노면 표본이 부족한 곳은 비어 있을 수 있습니다. 평면 가정 때문에 경사로와 보도 경계에서는 거리와 색이 어긋날 수 있습니다.

깊이 오차가 큰 외곽 물체나 가느다란 난간은 여전히 늘어지거나 끊겨 보일 수 있습니다. Gaussian의 폭을 줄이면 가려졌던 배경에 작은 빈틈이 드러날 수 있습니다. 실시간 전환은 움직이는 물체의 중간 궤적을 예측하지 않으므로 물체 위치가 갑자기 바뀌거나 배경과의 경계가 일시적으로 어긋날 수 있습니다.

움직임 추적은 카메라별 영상의 작은 영역을 따라갑니다. 물체 종류를 식별하거나 카메라 사이에서 물체 ID를 유지하지 않습니다. 깊이 오차로 정지한 배경이 강조될 수 있고, 무늬가 적거나 주로 카메라를 향해 이동하는 물체는 놓칠 수 있습니다. M을 눌러 표시하는 색은 화면 출력에만 적용됩니다.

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

## 남은 개발 계획

다음 작업은 **12-A8 가림 경계 복원**입니다. 한 카메라에서 가려진 배경을 다른 카메라가 실제로 관측했을 때만 보완합니다. 시점 이동 중 빈틈이 줄어드는지, 앞 물체 위로 배경이 번지는지 함께 확인합니다.

| 단계 | 목표 | 확인할 항목 |
|---|---|---|
| 12-A8 | 인접 카메라로 가림 경계의 빈틈 보완 | 촬영 시차, 깊이 순서, 양방향 재투영 오차 |
| 12-A9 | 이동 차량과 보행자 형상 안정화 | 추적이 끊길 때의 잔상과 윤곽 흔들림 |
| 12-A10 | 여러 프레임에서 정적 표면의 3D 위치 안정화 | 회전·정차·재출발 시 위치 변화와 누적 오차 |
| 12-A11 | 원거리 배경과 건물 왜곡 완화 | 화면 외곽의 직선, 깊이 불연속과 늘어짐 |
| 12-A12 | 자차 메시, 재질과 접지 그림자 개선 | 시점별 가림과 노면 접촉 |
| 12-2 ~ 12-3 | CUDA·Vulkan 동기화 대기 단축 및 TensorRT FP16 평가 | 버퍼 재사용 안전성, 깊이 오차와 처리 시간 변화 |
| 12-4 ~ 12-6 | VRAM과 버퍼 사용량 절감, 거리별 Gaussian 상세도 조절, 입력·추론·렌더링 병렬화 | 메모리 최고 사용량, 정렬 비용과 최신 입력 반영 지연 |
| 14-1 ~ 14-5 | nuScenes mini 전체 장면에서 품질과 성능 종합 평가 | 주야간·정차·회전, 장시간 반복 안정성, 표시 FPS·깊이 갱신률·지연을 각각 측정하고 기본 설정 결정 |
| 15-1 ~ 15-5 | 미사용 코드 정리, C++·CUDA·Vulkan 모듈 정돈 및 릴리스 준비 | 구조 문서 갱신, 깨끗한 환경에서 재빌드, 라이선스와 배포 파일 최종 점검 |

화면 표시 목표는 960×540에서 **30 FPS 이상**입니다. 이 조건을 충족하는 범위에서 화질 개선을 우선합니다. 범용 녹화 입력(13-2), 실제 센서 연동, 실시간 LiDAR 보정과 차량 플랫폼 이식은 현재 데모의 범위에서 제외합니다.

## 주요 파일

| 경로 | 역할 |
|---|---|
| `native/demo.cpp`, `native/live_input.h` | C++ 실행 진입점, 재생 목록 관리와 입력 인터페이스 |
| `native/demo_paths.cpp`, `packaging/demo.cmake` | TensorRT 뷰어 경로 설정, 시작 진단과 로컬 폴더 설치 |
| `native/demo_trt.cpp` | TensorRT 재생 스레드, CUDA 버퍼와 노면 이력 관리 |
| `native/nuscenes.cpp`, `native/camera_image.cpp` | nuScenes 동기화, 카메라 좌표 변환, JPEG 디코딩과 축소 |
| `tools/export_da3.py` | DA3-Small 모델 변환 |
| `native/demo_python.cpp`, `neuraldrive/native_depth.py` | 비교 빌드의 Python 연동 |
| `native/depth_backend.h`, `native/depth_trt.cpp`, `native/depth_torch.cpp` | 공통 추론 인터페이스와 TensorRT 및 LibTorch 구현 |
| `native/depth_geometry.h`, `native/depth_entry.cu` | 카메라 자세 인코딩, CUDA 전처리와 거리 배율 복원 |
| `neuraldrive/dataset.py`, `neuraldrive/live_source.py` | 장면 목록과 보정값 관리, CUDA 텐서 주소와 카메라 정보 전달 |
| `neuraldrive/stream.py`, `neuraldrive/small.py` | 촬영 시각 기반 입력과 비동기 깊이 추론 |
| `neuraldrive/live_ground.py`, `native/live_road.cuh` | 과거 관측 선택과 실시간 노면 복원 |
| `native/live_ground_fill.cuh` | 사각지대의 노면색 추정, 경계 보정, 밝기 안정화와 질감 합성 |
| `native/live_surface.cuh` | 노면을 기준으로 카메라별 거리 보정 및 물체 경계 정제 |
| `native/live_overlap.cuh` | 인접 카메라의 양방향 재투영과 중첩 영역의 깊이·색상 정합 |
| `native/live_motion.cuh` | 자차 이동 보정 후 영상 영역별 변위 탐색, 속도 추적과 누적 제외 영역 생성 |
| `native/live_temporal.cuh` | 깊이 배율 안정화, 정적 표면 누적과 가림 판정 |
| `native/live_transition.h`, `native/live_cuda.cu` | 전환 시간과 자세 계산, Gaussian 생성과 중간 화면 구성, 가시성 판정 및 깊이 정렬 |
| `native/interop.cpp`, `native/live.cpp` | CUDA와 Vulkan의 외부 메모리 공유 및 동기화 |
| `native/window.cpp`, `native/gaussian_renderer.cpp` | Orbit 조작, 자차 합성, Vulkan 렌더링 |
| `tools/depth_input.py`, `tools/drive.py` | 오프라인 장면 생성, 주행 재생 목록과 영상 출력 |
| `neuraldrive/ground.py`, `neuraldrive/temporal.py` | 오프라인 노면 보완과 시간 누적 |
