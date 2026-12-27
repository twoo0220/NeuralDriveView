# NeuralDriveView · Windows x64

nuScenes mini의 6대 카메라 영상을 재생하는 연구용 뷰어입니다. 차량 제어나 운전 판단에 사용하지 마세요.

## 실행

로컬 데모에 필요한 파일을 준비한 뒤 `ndv_demo.exe`를 실행하세요. PowerShell에서는 이 폴더에서 다음 명령으로 실행 환경을 확인할 수 있습니다.

```powershell
.\ndv_demo.exe --check
.\ndv_demo.exe --list
.\ndv_demo.exe --scene scene-0103 --scene scene-1100 --loop
```

- 마우스를 드래그해 시점을 돌리고 휠로 거리를 조절합니다. R로 기본 시점으로 돌아갑니다.
- ← / →로 장면을 이동하고 Home으로 현재 장면을 다시 시작합니다.
- Space로 일시 정지하거나 재개합니다. Esc로 종료합니다.
- M으로 움직임 표시를 전환합니다. 노란색은 움직임 후보, 빨간색은 여러 영상에서 연속 추적한 영역입니다. 일시 정지 중에도 전환할 수 있습니다. `--no-temporal`로 실행하면 추적이 꺼집니다.
- 새 영상이 들어오면 배경과 노면이 부드럽게 전환되고 움직임 후보는 최신 위치에 표시됩니다. `--no-transition`을 붙이면 움직임 추적을 유지하면서 화면 전환만 끌 수 있습니다. Space로 정지하면 최신 관측이 표시됩니다.
- 출발 직후나 정차 중에는 주변 노면색과 합성 질감으로 빈 곳을 보완합니다. 가려진 차선이나 장애물의 위치는 알 수 없습니다. `--no-ground-fill`로 이 효과만 끄거나 `--ground-history 0`으로 과거 영상 기반 노면 복원까지 끌 수 있습니다.

## 필요한 파일

| 경로 | 용도 |
|---|---|
| `ndv_demo.exe`, `ndv_depth_trt.dll` | 뷰어와 추론 모듈 |
| `nvinfer_10.dll`, `cudart64_12.dll` | TensorRT 10 및 CUDA 12 런타임 |
| `models/da3-small.engine` | 대상 GPU와 TensorRT 버전에서 생성한 엔진 |
| `data/nuscenes` | nuScenes mini의 v1.0-mini 메타데이터와 samples, sweeps 카메라 영상 |

Windows에 Vulkan을 지원하는 NVIDIA 드라이버와 Visual C++ x64 런타임이 필요합니다. Python은 필요하지 않습니다. Windows에서 프로그램 시작 전에 DLL 오류를 표시하면 먼저 런타임 설치를 확인하세요.

## 경로 설정

`ndv.json`의 `dataRoot`와 `engine`은 설정 파일 위치를 기준으로 해석합니다. 절대 경로도 사용할 수 있습니다. JSON에는 슬래시(`/`)를 사용하면 편리합니다.

```json
{
  "dataRoot": "D:/datasets/nuscenes",
  "engine": "models/da3-small.engine"
}
```

`--config FILE`은 다른 설정을 선택하며 `--root PATH`와 `--engine FILE`은 해당 실행에서 설정을 덮어씁니다. 명령줄의 상대 경로는 현재 작업 폴더 기준입니다. TensorRT DLL이 실행 파일 옆에 없으면 `TENSORRT_ROOT`에 SDK 최상위 폴더를 지정하세요. 신뢰할 수 있는 설정과 엔진만 사용하세요.

`--check`는 선택한 장면의 동기화된 묶음에 참조된 이미지 파일을 확인하고 장면별 첫 묶음을 디코딩해 깊이를 추론합니다. 이어서 CUDA와 Vulkan 사이의 버퍼 공유를 창 없이 검사합니다. 모든 JPEG의 내용을 검증하지는 않습니다.

프로젝트 라이선스는 `LICENSE`를 참조하세요. 직접 준비한 데이터, 모델과 외부 런타임에는 각 제공자의 이용 조건이 적용됩니다. 로컬 실행용 파일을 포함한 폴더를 그대로 공개하지 마세요.
