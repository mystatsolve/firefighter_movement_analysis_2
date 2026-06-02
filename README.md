# 소방관 포즈 분석 시스템 (Firefighter Pose Analysis System)

---

# GUI 실행 방법

## 1단계: 가상환경 생성 (py310 / Python 3.10)

```bash
# pyenv 사용 시 Python 3.10 설치
pyenv install 3.10.14
pyenv local 3.10.14

# 가상환경 생성
python3.10 -m venv py310
```

## 2단계: 가상환경 활성화

### macOS / Linux
```bash
source py310/bin/activate
```

### Windows
```cmd
py310\Scripts\activate
```

## 3단계: 의존성 설치

```bash
pip install --upgrade pip
pip install -r skel_analysis/requirements_gui.txt
```

> **macOS M1/M2 에서 depthai 설치 오류 시:**
> ```bash
> pip install depthai --extra-index-url https://artifacts.luxonis.com/artifactory/luxonis-python-release-local/
> ```

## 4단계: GUI 앱 실행

```bash
cd skel_analysis
python gui_app.py
```

## CLI 직접 실행 (기존 방식)

```bash
python main.py                           # 기본 (듀얼 카메라)
python main.py --single                  # 단일 카메라 강제 모드
python main.py --load 20 --task lift     # 20 kg 들기 작업
python main.py --load 15 --task pull     # 15 kg 호스 끌기 작업
python main.py --load 25 --task carry    # 25 kg 환자 운반
python main.py --load 10 --task push     # 10 kg 장비 밀기
python main.py --body-mass 80            # 체중 80 kg 설정 (기본: 75 kg)
python main.py --record                  # 시작 즉시 녹화
```

---

## 요구 사항

| 항목 | 버전 |
|------|------|
| Python | 3.10.x |
| OAK-D 카메라 | 1~2대 (USB 3.0 권장) |
| OS | macOS 13+ / Ubuntu 22.04+ / Windows 10+ |

### requirements_gui.txt 패키지 목록

| 패키지 | 최소 버전 | 용도 |
|--------|-----------|------|
| PyQt6 | 6.5.0+ | GUI 프레임워크 |
| opencv-python | 4.8.0+ | 영상 처리 / 녹화 |
| numpy | 1.24.0+ | 수치 연산 |
| depthai | 2.24.0+ | OAK-D 카메라 드라이버 |
| mediapipe | 0.10.0+ | 포즈 랜드마크 감지 |
| matplotlib | 3.7.0+ | 차트 생성 |
| Pillow | 10.0.0+ | 이미지 처리 |

---

## 프로젝트 개요

OAK-D 카메라 2대를 활용한 실시간 소방관 자세 분석 및 부상 위험도 예측 시스템입니다.

기존 단일 카메라 시스템은 카메라 각도에 따라 관절 감지 정확도가 크게 변동(±30%)했습니다.
본 시스템은 **2대의 OAK-D 카메라**에서 얻은 **양측(좌/우) 관절 데이터**를
**신뢰도(visibility) 가중 평균 퓨전**으로 결합하여 정확도를 대폭 향상시킵니다.

### 정확도 향상 원리

```
기존 시스템 (단일 카메라, 왼쪽만):
  카메라 -> MediaPipe -> 왼쪽 관절 6개 -> 분석
  문제: 카메라 각도에 따라 정확도 +-30% 변동

본 시스템 (듀얼 카메라, 양측):
  카메라1 --> MediaPipe --> 좌/우 12개 관절 --+
                                              +--> 카메라간 퓨전 --> 스무딩 --> 분석
  카메라2 --> MediaPipe --> 좌/우 12개 관절 --+
  개선: visibility 가중 평균으로 안정적 추정
```

### 퓨전 수식

1. **양측 퓨전 (카메라 내부)**: visibility가 높은 쪽에 가중치를 더 부여
   ```
   w_left  = vis_left  / (vis_left + vis_right + epsilon)
   angle_bilateral = w_left * angle_left + w_right * angle_right
   ```

2. **카메라간 퓨전**: 두 카메라의 같은 관절을 신뢰도 기반으로 퓨전
   ```
   w1 = vis_cam1 / (vis_cam1 + vis_cam2 + epsilon)
   angle_fused = w1 * angle_cam1 + w2 * angle_cam2
   ```

3. **이동 평균 스무딩**: 5프레임 윈도우로 프레임간 노이즈 제거

---

## 시스템 구조 (파이프라인 흐름도)

```
DualCameraManager
  OAK-D 카메라 2대 동시 프레임 획득 (depthai)
      |
      | [frame1, frame2]
      v
PoseAnalyzer (x2, 카메라별 독립 실행)
  MediaPipe Pose Landmarker Full 모델
  양측(Bilateral) 포즈 감지 -> 좌/우 12개 관절 각도 + visibility
      |
      | [angles_cam1 + vis1, angles_cam2 + vis2]
      v
AngleFusionEngine
  양측 퓨전 + 카메라간 visibility 가중 평균 퓨전
  5프레임 이동 평균 스무딩
      |
      | [fused_angles, confidence]
      v
BiomechEngine  (백그라운드 스레드, 2초 주기)
  Hill-type 근육 모델 (DeGrooteFregly2016)
  3구간 비선형 인대 모델 (Blankevoort1991)
  근육 스트레스(kPa) + 인대 변형률(%) 계산
      |
      | [muscle_risks, ligament_risks]
      v
InjuryPredictor
  부위별/전체 위험도 분류 (Normal/Low/Medium/High/Critical)
  분석 보고서 생성
      |
      +-------> RealtimeDisplay / GUI (PyQt6)
      |           실시간 HUD 표시, 관절 각도/위험 게이지
      |
      +-------> TimeSeriesLogger / DataExporter
                  CSV 시계열 누적 + Matplotlib 차트 저장
```

### 비동기 처리 구조

- **메인 루프**: 30fps로 프레임 획득 + 포즈 감지 + 퓨전 + 디스플레이
- **백그라운드**: 2초(약 60프레임)마다 생체역학 시뮬레이션 실행 (~100-200ms 소요)
- `ThreadPoolExecutor(max_workers=1)` 로 메인 루프 차단 없이 병렬 분석

---

## 전체 파일 설명

| 파일 | 역할 |
|------|------|
| `gui_app.py` | PyQt6 기반 GUI 메인 윈도우. 좌측 파라미터 패널, 중앙 영상, 우측 분석 결과 패널을 구성. Catppuccin Mocha 다크 테마 적용. |
| `worker_thread.py` | GUI에서 분석 파이프라인을 별도 QThread로 실행하는 워커. 영상 프레임과 분석 결과를 시그널로 전달. |
| `main.py` | CLI 진입점. 메인 루프 + 키보드 이벤트 처리. `--record`, `--single`, `--load`, `--task`, `--body-mass` 옵션 지원. |
| `config.py` | 전체 시스템 설정 상수. 카메라 해상도/FPS, 관절 라벨, 위험도 임계값, 근육/인대 파라미터, 부위 매핑(REGION_MAP) 정의. |
| `dual_camera.py` | OAK-D 카메라 2대 동시 관리 (depthai). 카메라 감지, 프레임 획득, 단일/듀얼 모드 전환. |
| `pose_analyzer.py` | MediaPipe Pose Landmarker를 이용한 양측(Bilateral) 포즈 분석. 좌/우 12개 관절 각도 및 visibility 계산. |
| `angle_fusion.py` | 두 카메라의 관절 각도를 신뢰도 가중 평균으로 퓨전. 이동 평균 스무딩 포함. AngleFusionEngine 클래스 제공. |
| `biomech_engine.py` | Hill-type 3요소 근육 모델과 Blankevoort 비선형 인대 모델을 구현한 생체역학 시뮬레이터. 8개 근육 + 6개 인대 분석. |
| `injury_predictor.py` | 근육 스트레스/인대 변형률 기반 위험도 분류(Normal~Critical) 및 텍스트 보고서 생성. |
| `realtime_display.py` | CLI 모드용 듀얼 카메라 HUD 렌더러. OpenCV 기반 실시간 스켈레톤 + 각도 라벨 + 위험도 오버레이. |
| `data_export.py` | CSV 시계열 누적 로거(`TimeSeriesLogger`) + 배치 내보내기(`DataExporter`) + Matplotlib 차트 생성. |
| `pose_landmarker_full.task` | MediaPipe Pose Landmarker Full 모델 파일 (사전 제공, 별도 다운로드 불필요). |
| `requirements_gui.txt` | GUI 앱 실행에 필요한 Python 패키지 목록 (Python 3.10 기준). |

---

## GUI 화면 구성

```
+--------------------------------------------------------+
|  상태바: Cam1: 85% | Analysis: 42 | FPS: 28.3          |
+-------------+------------------------+-----------------+
| 파라미터    |   실시간 영상           |  분석 결과      |
|             |   (HUD 캔버스)         |  관절 각도      |
| 체중 [75]   |                        |  위험도 게이지  |
| 하중 [0]    |                        |  부위별 위험도  |
| 작업 [none] |                        |  근육 스트레스  |
| 듀얼 / 단일 |                        |  Top 3          |
| [연결확인]  |                        |                 |
+-------------+------------------------+-----------------+
| [시작] [정지] [녹화] [스냅샷] [저장폴더]               |
+--------------------------------------------------------+
|  저장 파일 목록 (더블클릭으로 열기, 5초마다 자동 갱신) |
+--------------------------------------------------------+
```

### 버튼 설명

| 버튼 | 단축 동작 | 설명 |
|------|-----------|------|
| 시작 | - | 카메라 연결 + 분석 파이프라인 시작 |
| 정지 | - | 분석 중단, 데이터 자동 저장 |
| 녹화 | - | 녹화 시작/중지 (영상 + CSV 동시 저장) |
| 스냅샷 | - | 현재 분석 보고서 즉시 저장 |
| 저장 폴더 | - | `output/` 폴더를 파인더/탐색기로 열기 |
| 연결 확인 | - | OAK-D 카메라 연결 상태 테스트 |

### CLI 키보드 조작 (main.py)

| 키 | 기능 |
|----|------|
| `q` 또는 `ESC` | 프로그램 종료 |
| `r` | 녹화 시작/중지 (CSV + 차트 자동 저장) |
| `s` | 스냅샷 (현재 분석 보고서 저장) |
| `SPACE` | 일시정지/재개 |

---

## 출력 파일 설명

녹화 종료 또는 프로그램 종료 시 `output/` 디렉토리에 저장됩니다.

```
output/
├── recording_YYYYMMDD_HHMMSS.mp4          HUD 녹화 영상 (HUD 오버레이 포함)
├── full_timeseries_YYYYMMDD_HHMMSS.csv    프레임별 통합 시계열
├── muscle_timeseries_YYYYMMDD_HHMMSS.csv  분석 이벤트별 근육 스트레스 시계열
├── ligament_timeseries_YYYYMMDD_HHMMSS.csv 분석 이벤트별 인대 변형률 시계열
├── region_risk_timeseries_YYYYMMDD_HHMMSS.csv 분석 이벤트별 부위 위험도 시계열
├── recording_joints_YYYYMMDD_HHMMSS.csv   녹화 구간 관절 각도 long-format
├── landmarks_YYYYMMDD_HHMMSS.csv          3D 랜드마크 좌표 시계열
├── session_metadata_YYYYMMDD_HHMMSS.txt   세션 메타데이터 (JSON, FPS/녹화시각)
├── joint_angles_YYYYMMDD_HHMMSS.csv       (DataExporter) 관절 각도 요약 CSV
├── analysis_YYYYMMDD_HHMMSS.csv           (DataExporter) 근육/인대 분석 요약
├── angles_chart_YYYYMMDD_HHMMSS.png       관절 각도 시계열 차트
├── muscle_stress_YYYYMMDD_HHMMSS.png      근육 스트레스 수평 바 차트
├── body_risks_YYYYMMDD_HHMMSS.png         부위별 위험도 바 차트
├── report_YYYYMMDD_HHMMSS.txt             텍스트 분석 보고서 (스냅샷)
└── frames_YYYYMMDD_HHMMSS/
    ├── frame_00000_t0.000s.png            1초 간격 추출 프레임 이미지
    └── ...
```

### 주요 CSV 파일별 컬럼 설명

#### recording_joints_*.csv (long-format)

| 컬럼 | 설명 |
|------|------|
| `timestamp_sec` | 녹화 START 기준 경과 시간 (초, monotonic 기준) |
| `frame_id` | 녹화 시작부터 0-indexed 프레임 번호 (비디오 프레임 번호와 1:1 대응) |
| `abs_frame_id` | 카메라 절대 누적 프레임 인덱스 |
| `camera_id` | 카메라 구분: `0` (카메라1), `1` (카메라2), `fused` (가중평균 퓨전) |
| `joint_name` | 관절명 (예: `Knee_Angle`, `Hip_Angle`) |
| `angle_deg` | 관절 각도 (도 단위) |
| `confidence` | 관절 신뢰도 (visibility 기반, 0~1) |

> **중요**: `camera_id = 0`, `1`, `fused` 세 가지 값이 존재합니다.
> `fused`는 두 카메라의 visibility 비례 가중평균 결과입니다.

#### landmarks_*.csv (3D 랜드마크)

| 컬럼 | 설명 |
|------|------|
| `timestamp_sec` | 녹화 시작 기준 경과 시간 (초) |
| `rec_frame_id` | 녹화 기준 프레임 번호 (비디오/프레임 이미지와 1:1 매핑) |
| `abs_frame_id` | 카메라 절대 인덱스 |
| `camera_id` | 카메라 구분: `0`, `1`, `fused` |
| `landmark_name` | 랜드마크명 (예: `left_knee`, `right_hip`) |
| `x`, `y` | 정규화 이미지 좌표 (0~1) |
| `z` | 깊이 (엉덩이 중점 기준, 단위 없음) |
| `visibility` | MediaPipe 랜드마크 검출 신뢰도 (0~1) |

#### full_timeseries_*.csv (wide-format)

프레임별 퓨전 각도 + 카메라1/2 원시 각도 + confidence + 분석 결과(forward-fill)를 한 행에 통합한 파일입니다.

---

## CSV-영상 동기화 (rec_frame_id 매핑)

모든 CSV의 `rec_frame_id` (또는 `frame_id`) 는 녹화 영상/프레임 이미지 번호와 **1:1 매핑**됩니다.

```
비디오 프레임 N  <-->  CSV row where frame_id == N
```

실제 경과 시간 변환:
```python
# session_metadata_*.txt 의 video_fps_actual 값 참조
actual_time_sec = frame_id / video_fps_actual

# 역방향: timestamp_sec -> frame_id
frame_id = round(timestamp_sec * video_fps_actual)
```

pandas를 이용한 CSV 간 JOIN 예시:
```python
import pandas as pd

joints = pd.read_csv("output/recording_joints_20240601_143022.csv")
muscle = pd.read_csv("output/muscle_timeseries_20240601_143022.csv")

# camera_id='fused' 만 추출
fused = joints[joints['camera_id'] == 'fused']

# frame_id 기준으로 근육 데이터 병합
merged = fused.merge(muscle, left_on='frame_id', right_on='rec_frame_id', how='left')
```

---

## 생체역학 모델

### 근육 모델 (DeGrooteFregly2016Muscle)

OpenSim의 Hill-type 3요소 근육 모델 구현:

- **수축 요소 (CE)**: 신경 활성화에 의한 능동적 힘 생성
- **병렬 탄성 요소 (PE)**: 근막/결합조직의 수동 저항
- **직렬 탄성 요소 (SE)**: 건(tendon)의 탄성

분석 대상 8개 근육: 대퇴사두근, 대퇴이두근, 비복근, 대둔근, 척추기립근, 삼각근, 상완이두근, 광배근

### 인대 모델 (Blankevoort1991Ligament)

3구간 비선형 힘-변형률 관계:

- **이완 구간**: 변형률 <= 0, 힘 = 0
- **전이 구간**: 포물선 (콜라겐이 점진적으로 펴짐)
- **선형 구간**: 후크 법칙 유사 (콜라겐이 완전히 펴짐)

분석 대상 6개 인대: ACL, PCL, 슬개건, 극상인대, 관절와상완인대, 요추인대

### 위험도 등급 기준

| 등급 | 근육 스트레스 | 인대 변형률 | 의미 |
|------|--------------|------------|------|
| Normal | < 100 kPa | < 3% | 안전 |
| Low | 100~250 kPa | 3~6% | 피로 누적 가능 |
| Medium | 250~400 kPa | 6~10% | 자세 교정 필요 |
| High | 400~600 kPa | 10~15% | 즉시 자세 변경 |
| Critical | > 600 kPa | > 15% | 부상 위험, 즉시 중단 |

---

## 트러블슈팅

| 증상 | 원인 | 해결책 |
|------|------|--------|
| `ModuleNotFoundError: PyQt6` | PyQt6 미설치 | `pip install PyQt6` |
| `ModuleNotFoundError: depthai` | depthai 미설치 | `pip install depthai` (macOS M1/M2는 별도 URL 사용) |
| 카메라 감지 안 됨 | USB 2.0 또는 연결 불량 | USB 3.0 포트 사용, depthai 드라이버 재설치 |
| 포즈가 감지되지 않음 | 전신 미노출 또는 조명 부족 | 카메라 앞에 전신이 보이도록 위치, 조명 확인 |
| FPS가 낮음 | USB 대역폭 부족 | USB 3.0 포트 사용, 다른 USB 장치 분리 |
| 영상 저장 안 됨 | output/ 폴더 권한 부족 | `output/` 폴더 쓰기 권한 확인 |
| GUI 창이 안 뜸 | 가상환경 미활성화 또는 환경 문제 | 가상환경 활성화 후 터미널에서 직접 실행 |
| macOS 카메라 권한 오류 | 카메라 접근 미허가 | 시스템 환경설정 -> 개인 정보 보호 -> 카메라 접근 허용 |
| `pose_landmarker_full.task` 없음 | 모델 파일 누락 | skel_analysis/ 디렉토리에 모델 파일이 있는지 확인 |
| 분석 결과가 뜨지 않음 | 생체역학 분석 주기 때문 | 분석은 2초(약 60프레임)마다 1회 실행됨, 정상 동작 |
| CSV frame_id와 영상 불일치 | FPS 불일치 | session_metadata_*.txt 의 video_fps_actual 값으로 계산 |

### 카메라가 감지되지 않을 때 단계별 점검

1. USB 케이블이 USB 3.0 포트에 연결되어 있는지 확인
2. 다른 프로그램이 카메라를 점유하고 있는지 확인 (예: OAK 뷰어, 다른 터미널)
3. `python -c "import depthai; print(depthai.Device.getAllAvailableDevices())"` 로 장치 인식 여부 확인
4. `--single` 모드로 먼저 테스트: `python main.py --single`
5. depthai 드라이버 재설치: `pip install --upgrade depthai`

### 해상도/FPS 설정 변경

`config.py` 에서 다음 상수를 수정합니다:

```python
OAKD_RESOLUTION_W = 640   # 카메라 해상도 너비 (기본 640)
OAKD_RESOLUTION_H = 400   # 카메라 해상도 높이 (기본 400)
OAKD_FPS = 30             # 목표 FPS (기본 30)
```
