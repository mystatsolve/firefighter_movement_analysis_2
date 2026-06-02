# Firefighter Pose Analysis System — GUI 실행 가이드

## 요구 사항

| 항목 | 버전 |
|------|------|
| Python | 3.10.x |
| OAK-D 카메라 | 1~2대 (USB 3.0 권장) |
| OS | macOS 13+ / Ubuntu 22.04+ / Windows 10+ |

---

## 1. 가상환경 생성 (py310)

```bash
# pyenv 사용 시
pyenv install 3.10.14
pyenv local 3.10.14

# 가상환경 생성
python3.10 -m venv py310
```

### macOS / Linux 활성화
```bash
source py310/bin/activate
```

### Windows 활성화
```cmd
py310\Scripts\activate
```

---

## 2. 의존성 설치

```bash
pip install --upgrade pip
pip install -r requirements_gui.txt
```

> **macOS M1/M2** 에서 depthai 설치 오류 시:
> ```bash
> pip install depthai --extra-index-url https://artifacts.luxonis.com/artifactory/luxonis-python-release-local/
> ```

---

## 3. GUI 앱 실행

```bash
# 가상환경 활성화 후
cd /path/to/skel_analysis
python gui_app.py
```

### CLI 직접 실행 (기존 방식)
```bash
python main.py                        # 기본 (듀얼 카메라)
python main.py --single               # 단일 카메라
python main.py --load 20 --task lift  # 20 kg 들기 작업
python main.py --record               # 시작 즉시 녹화
```

---

## 4. GUI 사용법

### 메인 화면 구성

```
┌──────────────────────────────────────────────────────┐
│  상태바: Cam1: 85% | Analysis: 42 | FPS: 28.3        │
├────────────┬─────────────────────┬───────────────────┤
│ 파라미터   │   실시간 영상        │  분석 결과        │
│            │   (HUD 캔버스)      │  관절 각도        │
│ 체중 [75]  │                     │  위험도 게이지    │
│ 하중 [0]   │                     │  부위별 위험도    │
│ 작업 [none]│                     │  근육 스트레스    │
│ ○ 듀얼     │                     │                   │
│ ○ 단일     │                     │                   │
│ [연결확인] │                     │                   │
├────────────┴─────────────────────┴───────────────────┤
│  [▶ 시작]  [⏹ 정지]  [⏺ 녹화]  [📷 스냅샷]  [📁 폴더] │
├──────────────────────────────────────────────────────┤
│  저장 파일 목록 (더블클릭으로 열기)                   │
└──────────────────────────────────────────────────────┘
```

### 버튼 설명

| 버튼 | 설명 |
|------|------|
| ▶ 시작 | 카메라 연결 + 분석 파이프라인 시작 |
| ⏹ 정지 | 분석 중단, 데이터 자동 저장 |
| ⏺ 녹화 | 녹화 시작/중지 (영상 + CSV 동시 저장) |
| 📷 스냅샷 | 현재 분석 보고서 즉시 저장 |
| 📁 저장 폴더 | `output/` 폴더를 파인더/탐색기로 열기 |
| 🔌 연결 확인 | OAK-D 카메라 연결 상태 테스트 |

### 저장 파일 목록
- 하단 파일 목록에서 **더블클릭** 시 해당 파일 자동 실행
- 5초마다 자동 갱신

### 종료
- 창 닫기(×) → 분석 실행 중이면 저장 확인 다이얼로그 표시

---

## 5. 출력 파일 구조

```
output/
├── recording_YYYYMMDD_HHMMSS.mp4       HUD 녹화 영상
├── recording_joints_YYYYMMDD.csv       관절 데이터 (timestamp_sec, frame_id ...)
├── full_timeseries_YYYYMMDD.csv        전체 시계열 (녹화 구간)
├── session_metadata_YYYYMMDD.txt       세션 메타데이터 (fps, 녹화 시각 등)
├── frames_YYYYMMDD_HHMMSS/
│   ├── frame_00000_t0.000s.png         1초 간격 추출 프레임
│   └── ...
├── joint_angles_YYYYMMDD.csv           각도 퓨전 데이터
└── angles_chart_YYYYMMDD.png           각도 시계열 차트
```

---

## 6. 타임스탬프 동기화

| 컬럼 | 의미 |
|------|------|
| `timestamp_sec` | 녹화 START 기준 경과 시간 (초) |
| `frame_id` | 녹화 시작부터 0-indexed → 영상 프레임 번호와 1:1 |
| `abs_frame_id` | 카메라 절대 인덱스 |

영상 → CSV 매핑:
```python
video_frame_N ↔ CSV row where frame_id == N
actual_time   = frame_id / video_fps_actual   # metadata.txt 참조
```

---

## 7. 문제 해결

| 증상 | 해결책 |
|------|--------|
| `ModuleNotFoundError: PyQt6` | `pip install PyQt6` |
| 카메라 감지 안 됨 | USB 3.0 포트 사용, depthai 드라이버 재설치 |
| 영상 저장 안 됨 | `output/` 폴더 쓰기 권한 확인 |
| GUI 창이 안 뜸 | `python gui_app.py` 를 터미널에서 직접 실행 |
| macOS 권한 오류 | 시스템 환경설정 → 개인 정보 → 카메라 접근 허용 |
