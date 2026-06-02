"""
config.py - 듀얼 카메라 소방관 포즈 분석 시스템 설정 상수 모듈
================================================================

[ 파일 역할 ]
이 파일은 듀얼 카메라(OAK-D-LITE + OAK-D) 기반 소방관 자세 분석 시스템의
모든 설정값을 중앙 관리합니다.
시스템 전체에서 사용하는 상수, 임계값, 파라미터를 한곳에서 정의함으로써
유지보수성과 재현성을 높입니다.

[ 주요 클래스/함수 목록 ]
- 이 파일은 순수 상수 모듈이므로 클래스/함수 정의 없음
- 모든 값은 dict 또는 스칼라 상수로 제공됨

[ 입력 ]
- 없음 (import 시 자동 로드)

[ 출력 ]
- 아래 모든 상수들이 네임스페이스에 공개됨:
    OAKD_RESOLUTION_W, OAKD_RESOLUTION_H, OAKD_FPS, OAKD_PREVIEW_SIZE,
    OAKD_ENABLE_DEPTH, OAKD_DEPTH_ALIGN_TO_RGB,
    POSE_MODEL_COMPLEXITY, POSE_MIN_DETECTION_CONF, POSE_MIN_TRACKING_CONF,
    MIN_VISIBILITY_THRESHOLD, SMOOTHING_WINDOW, BILATERAL_JOINT_ANGLES,
    ROLLING_WINDOW_SIZE, ANALYSIS_INTERVAL, ANALYSIS_MAX_WORKERS,
    DEFAULT_BODY_MASS_KG, DEFAULT_LOAD_KG, DEFAULT_TASK_TYPE,
    EXCITATION_GAIN, EXCITATION_BASE,
    MUSCLE_PARAMS, LIGAMENT_PARAMS,
    ANGLE_TO_MUSCLE, ANGLE_TO_LIGAMENT,
    LOAD_TASK_PROFILES,
    MUSCLE_STRESS_THRESHOLDS, LIGAMENT_STRAIN_THRESHOLDS,
    RISK_LEVELS, REGION_MAP,
    WINDOW_NAME, SIDE_PANEL_WIDTH, BOTTOM_BAR_HEIGHT,
    RISK_COLORS, JOINT_LABELS

[ 기존 oakd_realtime/config.py 대비 주요 변경 ]
    - BILATERAL_JOINT_ANGLES: 좌/우 양측 관절 각도 정의 추가
    - MIN_VISIBILITY_THRESHOLD: 관절 가시성 최소 임계값 추가
    - SMOOTHING_WINDOW: 이동 평균 스무딩 윈도우 크기 추가
    - 디스플레이 설정: 듀얼 카메라 레이아웃 대응

구성 섹션:
    1. OAK-D 카메라 설정
    2. MediaPipe Pose 설정
    3. 양측(Bilateral) 분석 설정 (신규)
    4. 분석 설정
    5. 근육 파라미터 (MUSCLE_PARAMS)
    6. 인대 파라미터 (LIGAMENT_PARAMS)
    7. 관절 각도 → 근육/인대 매핑
    8. 하중 작업 프로파일
    9. 위험도 임계값
    10. 디스플레이 설정
"""

# numpy는 근육/인대 파라미터에서 라디안 변환(np.radians)을 위해 사용
import numpy as np


# =============================================================================
# 1. OAK-D 카메라 설정 (OAK-D Camera Settings)
# =============================================================================
# OAK-D의 ColorCamera 노드에서 preview 출력으로 사용할 해상도입니다.
# 640x480은 MediaPipe Pose의 입력으로 적합하며, USB 대역폭을 고려한 최적 크기입니다.
OAKD_RESOLUTION_W = 640   # 가로 해상도 (pixels)
OAKD_RESOLUTION_H = 480   # 세로 해상도 (pixels)
OAKD_FPS = 30             # 초당 프레임 수 (frames per second)

# OAKD_PREVIEW_SIZE: 카메라 프리뷰 크기를 (width, height) 튜플로 한번에 참조하기 위해 정의
# MediaPipe 및 OpenCV 함수들이 이 튜플 형식을 인자로 요구하는 경우가 많음
OAKD_PREVIEW_SIZE = (OAKD_RESOLUTION_W, OAKD_RESOLUTION_H)  # (width, height) 튜플

# Stereo Depth 관련 설정
# 기본적으로 깊이 계산은 비활성화 — CPU/연산 부하를 줄이기 위해 필요할 때만 활성화
OAKD_ENABLE_DEPTH = False           # 기본적으로 깊이 비활성화
# 깊이맵을 RGB 카메라 좌표계로 정렬하면 RGB 영상과 픽셀 단위로 대응 가능
OAKD_DEPTH_ALIGN_TO_RGB = True      # 깊이맵을 RGB 카메라 좌표계로 정렬


# =============================================================================
# 2. MediaPipe Pose 설정 (MediaPipe Pose Settings)
# =============================================================================
# MediaPipe PoseLandmarker의 감지/추적 신뢰도 임계값입니다.
# 복잡도(Complexity): 0=Lite(빠름/저정확), 1=Full(균형), 2=Heavy(느림/고정확)
# 소방관 현장처럼 정확도가 중요한 경우 1 이상을 권장
POSE_MODEL_COMPLEXITY = 1            # 0=Lite, 1=Full, 2=Heavy

# 포즈 최초 감지 시 적용하는 신뢰도 임계값
# 낮을수록 더 쉽게 감지하지만 오탐이 증가함
POSE_MIN_DETECTION_CONF = 0.5       # 포즈 감지 최소 신뢰도

# 이미 감지된 포즈를 이어서 추적할 때 적용하는 신뢰도 임계값
# 낮을수록 추적이 잘 끊기지 않지만 잘못된 추적이 유지될 수 있음
POSE_MIN_TRACKING_CONF = 0.5        # 포즈 추적 최소 신뢰도


# =============================================================================
# 3. 양측(Bilateral) 분석 설정 (신규)
# =============================================================================
# 기존 단일(왼쪽만) 분석 대비, 좌/우 모두 추출하여 visibility 가중 평균으로
# 정확도를 대폭 향상시킵니다. 카메라 각도와 무관하게 안정적인 각도 추정이 가능합니다.
#
# MIN_VISIBILITY_THRESHOLD: 이 값 미만의 visibility를 가진 관절은 무시합니다.
#   - MediaPipe의 visibility는 0~1 범위 (1이면 완전히 보임)
#   - 0.3 미만이면 해당 관절이 가려져서 신뢰할 수 없음
#   - 너무 낮게 설정하면 가려진 관절의 잘못된 값이 각도 계산에 반영될 수 있음
MIN_VISIBILITY_THRESHOLD = 0.3

# SMOOTHING_WINDOW: 이동 평균 스무딩에 사용할 프레임 수
#   - 프레임 간 노이즈(떨림)를 제거하여 안정적인 각도 제공
#   - 5프레임 = 30fps에서 약 167ms (실시간성 유지하면서 노이즈 제거)
#   - 값이 클수록 더 부드럽지만 반응이 느려짐(지연 증가)
SMOOTHING_WINDOW = 5

# BILATERAL_JOINT_ANGLES: 좌/우 양측 관절 각도 정의
# 각 관절에 대해 left/right 랜드마크를 모두 정의합니다.
# 퓨전 시 양쪽의 visibility를 비교하여 가중 평균을 계산합니다.
#   → 가중 평균 공식: fused = (angle_L * vis_L + angle_R * vis_R) / (vis_L + vis_R)
#   → vis_L / (vis_L + vis_R) 형태의 신뢰도 비례 가중치로, 더 잘 보이는 쪽에 더 많은 가중치 부여
#
# 형식: {
#   '관절명': {
#       'left': ('점A_left', '점B_left', '점C_left'),   # 왼쪽 관절
#       'right': ('점A_right', '점B_right', '점C_right'), # 오른쪽 관절
#       'label': '표시 라벨',
#       'is_trunk': True/False  # 몸통 특수 계산 여부
#   }
# }
#
# 세 점 A-B-C에서 B를 꼭짓점으로 하는 각도(∠ABC)를 계산하는 방식
# is_trunk=True인 경우는 수직 기준 각도(전방 굴곡 정도)를 별도 계산
BILATERAL_JOINT_ANGLES = {
    # 무릎 각도: 엉덩이-무릎-발목 세 점으로 정의
    # 180°에 가까울수록 완전히 펴진 상태, 작을수록 구부러진 상태
    'Knee_Angle': {
        'left': ('left_hip', 'left_knee', 'left_ankle'),
        'right': ('right_hip', 'right_knee', 'right_ankle'),
        'label': 'Knee',
    },
    # 고관절 각도: 어깨-엉덩이-무릎 세 점으로 정의
    # 상체와 하체 사이의 굴곡 정도를 나타냄
    'Hip_Angle': {
        'left': ('left_shoulder', 'left_hip', 'left_knee'),
        'right': ('right_shoulder', 'right_hip', 'right_knee'),
        'label': 'Hip',
    },
    # 발목 각도: 무릎-발목-발끝 세 점으로 정의
    # 배측굴곡(dorsiflexion) 및 저측굴곡(plantarflexion) 측정
    'Ankle_Angle': {
        'left': ('left_knee', 'left_ankle', 'left_foot_index'),
        'right': ('right_knee', 'right_ankle', 'right_foot_index'),
        'label': 'Ankle',
    },
    # 어깨 각도: 엉덩이-어깨-팔꿈치 세 점으로 정의
    # 팔을 올리는 정도(외전/굴곡)를 나타냄
    'Shoulder_Angle': {
        'left': ('left_hip', 'left_shoulder', 'left_elbow'),
        'right': ('right_hip', 'right_shoulder', 'right_elbow'),
        'label': 'Shoulder',
    },
    # 팔꿈치 각도: 어깨-팔꿈치-손목 세 점으로 정의
    # 팔 굴곡 정도 측정 (Biceps 부하와 직접 연결)
    'Elbow_Angle': {
        'left': ('left_shoulder', 'left_elbow', 'left_wrist'),
        'right': ('right_shoulder', 'right_elbow', 'right_wrist'),
        'label': 'Elbow',
    },
    # 몸통(체간) 각도: 어깨-엉덩이-무릎 세 점으로 정의
    # is_trunk=True로 설정하여 수직 기준 각도(전방 굴곡도)를 별도 계산
    # ErectorSpinae(척추기립근) 및 LumbarLig(요추인대) 부하와 직접 연결
    'Trunk_Angle': {
        'left': ('left_shoulder', 'left_hip', 'left_knee'),
        'right': ('right_shoulder', 'right_hip', 'right_knee'),
        'label': 'Trunk',
        'is_trunk': True,  # 특수 계산: 수직 기준 각도
    },
}


# =============================================================================
# 4. 분석 설정 (Analysis Settings)
# =============================================================================
# 롤링 윈도우: 최근 N 프레임의 관절 각도를 유지합니다.
# 60프레임 = 30fps에서 약 2초 분량입니다.
# 너무 크면 메모리 사용이 늘고 오래된 데이터가 현재 분석에 영향을 줌
ROLLING_WINDOW_SIZE = 60             # 버퍼 최대 프레임 수

# 분석 제출 간격: 매 N 프레임마다 백그라운드 생체역학 분석을 요청합니다.
# 30fps × 60프레임 = 2초마다 1회 분석 → UI 응답성과 분석 연산 비용의 균형
ANALYSIS_INTERVAL = 60               # 분석 제출 간격 (프레임 단위)

# 백그라운드 분석은 별도 스레드에서 실행되며,
# ANALYSIS_MAX_WORKERS=1로 제한하여 CPU 과부하 방지 및 순서 보장
ANALYSIS_MAX_WORKERS = 1             # 백그라운드 분석 스레드 수

# 기본 대상자 정보 — 실제 사용 시 UI 또는 외부 설정에서 덮어씀
DEFAULT_BODY_MASS_KG = 75.0          # 기본 체중 (kg)
DEFAULT_LOAD_KG = 0.0                # 기본 외부 하중 (kg), 0이면 맨몸 동작
DEFAULT_TASK_TYPE = 'none'           # 기본 동작 유형

# 신경 흥분(Excitation) 변환 계수
# 관절 각속도(deg/s)로부터 근육 신경 흥분 수준(0~1)을 추정하는 간이 선형 모델
# excitation = EXCITATION_BASE + EXCITATION_GAIN × |각속도|
# EXCITATION_GAIN: 각속도가 클수록 근육이 더 강하게 활성화된다는 가정
# EXCITATION_BASE: 정적 자세에서도 기본 긴장(postural tone)이 존재함을 반영
EXCITATION_GAIN = 0.008              # 각속도 → 흥분 변환 이득
EXCITATION_BASE = 0.15               # 기저 흥분 수준


# =============================================================================
# 5. 근육 파라미터 (Muscle Parameters)
# =============================================================================
# OpenSim의 DeGrooteFregly2016Muscle 모델에서 사용하는 근육 생리학적 파라미터입니다.
# 각 근육에 대해 다음 파라미터를 정의합니다:
#   - max_isometric_force    : 최대 등척성 힘 (N), 근육이 낼 수 있는 최대 힘
#   - optimal_fiber_length   : 최적 근섬유 길이 (m), 최대 힘을 발휘하는 섬유 길이
#   - tendon_slack_length    : 힘줄 여유 길이 (m), 이 이하에서는 힘줄이 이완(slack)
#   - pennation_angle_at_optimal: 최적 길이에서의 우각도(羽角度, radians),
#                                 섬유가 힘줄에 대해 기울어진 각도
#                                 → 실제 힘 = 최대힘 × cos(pennation_angle)
#   - pcsa                   : 생리적 단면적 (m²), 근육 부피/최적 섬유 길이에 비례
#                              스트레스 계산: stress = force / pcsa (Pa)
MUSCLE_PARAMS = {
    # 대퇴사두근: 무릎 신전의 주동근, 소방관 계단 오르기/쪼그리기 시 주요 부하 대상
    'Quadriceps': {
        'name_kr': 'Quadriceps',
        'max_isometric_force': 6000,                       # 최대 등척성 힘 (N)
        'optimal_fiber_length': 0.084,                     # 최적 근섬유 길이 (m)
        'tendon_slack_length': 0.10,                       # 힘줄 여유 길이 (m)
        'pennation_angle_at_optimal': np.radians(15),      # 우각도 15° → cos(15°) ≈ 0.966
        'pcsa': 75e-4,                                     # 생리적 단면적 (m²) = 75 cm²
    },
    # 햄스트링: 무릎 굴곡 및 고관절 신전의 주동근, 달리기/뒤로 당기기 동작 시 부하
    'Hamstrings': {
        'name_kr': 'Hamstrings',
        'max_isometric_force': 900,
        'optimal_fiber_length': 0.11,
        'tendon_slack_length': 0.32,
        'pennation_angle_at_optimal': np.radians(12),      # 우각도 12°
        'pcsa': 18e-4,
    },
    # 비복근: 발목 저측굴곡(plantar flexion) 주동근, 착지 충격 흡수에 관여
    'Gastrocnemius': {
        'name_kr': 'Gastrocnemius',
        'max_isometric_force': 1600,
        'optimal_fiber_length': 0.055,
        'tendon_slack_length': 0.39,
        'pennation_angle_at_optimal': np.radians(17),      # 우각도 17°
        'pcsa': 30e-4,
    },
    # 대둔근: 고관절 신전의 주동근, 쪼그려 앉다 일어설 때 핵심 근육
    'GluteusMax': {
        'name_kr': 'Gluteus Max',
        'max_isometric_force': 1500,
        'optimal_fiber_length': 0.14,
        'tendon_slack_length': 0.05,
        'pennation_angle_at_optimal': np.radians(5),       # 우각도 5° (거의 직선)
        'pcsa': 40e-4,
    },
    # 척추기립근: 체간 신전 및 자세 유지의 핵심, 요통 위험도 평가에 중요
    'ErectorSpinae': {
        'name_kr': 'Erector Spinae',
        'max_isometric_force': 2500,
        'optimal_fiber_length': 0.12,
        'tendon_slack_length': 0.03,
        'pennation_angle_at_optimal': np.radians(0),       # 우각도 0° (힘줄과 평행)
        'pcsa': 50e-4,
    },
    # 삼각근: 어깨 외전 주동근, 팔을 올리는 모든 동작에서 부하를 받음
    'Deltoid': {
        'name_kr': 'Deltoid',
        'max_isometric_force': 1100,
        'optimal_fiber_length': 0.10,
        'tendon_slack_length': 0.04,
        'pennation_angle_at_optimal': np.radians(15),      # 우각도 15°
        'pcsa': 20e-4,
    },
    # 이두근: 팔꿈치 굴곡 및 전완 회외(supination) 주동근
    'Biceps': {
        'name_kr': 'Biceps',
        'max_isometric_force': 600,
        'optimal_fiber_length': 0.116,
        'tendon_slack_length': 0.24,
        'pennation_angle_at_optimal': np.radians(0),       # 우각도 0°
        'pcsa': 12e-4,
    },
    # 광배근: 어깨 내전/신전 주동근, 물건을 끌어당기는 동작 시 주요 부하 대상
    'LatissimusDorsi': {
        'name_kr': 'Lat. Dorsi',
        'max_isometric_force': 1200,
        'optimal_fiber_length': 0.25,
        'tendon_slack_length': 0.05,
        'pennation_angle_at_optimal': np.radians(20),      # 우각도 20°
        'pcsa': 25e-4,
    },
}


# =============================================================================
# 6. 인대 파라미터 (Ligament Parameters)
# =============================================================================
# OpenSim의 Blankevoort1991Ligament 모델에서 사용하는 인대 기계적 특성입니다.
# 각 인대에 대해 다음 파라미터를 정의합니다:
#   - slack_length           : 이완 길이 (m), 이 이하에서는 인대가 이완(무부하)
#   - linear_stiffness       : 선형 구간 강성 (N/m), 변형률이 클수록 더 큰 힘 발생
#   - transition_strain      : 비선형→선형 전환 변형률 (무차원)
#                              이 값 이하에서는 toe 영역(비선형), 이상에서는 선형 구간
#   - damping_coefficient    : 감쇠 계수 (N·s/m), 동적 하중에서의 에너지 소산
#   - estimated_failure_force: 추정 파단력 (N), 위험도 정규화에 사용
LIGAMENT_PARAMS = {
    # ACL(전방십자인대): 경골의 전방 이동 및 회전 방지, 무릎 안정성의 핵심
    # 소방관 급격한 방향 전환 시 파열 위험이 높음
    'ACL': {
        'name_kr': 'ACL',
        'slack_length': 0.032,                    # 이완 길이 (m)
        'linear_stiffness': 5000,                 # 선형 강성 (N/m)
        'transition_strain': 0.06,                # 전환 변형률 6%
        'damping_coefficient': 0.003,             # 감쇠 계수
        'estimated_failure_force': 2160,          # 추정 파단력 (N)
    },
    # PCL(후방십자인대): 경골의 후방 이동 방지, ACL보다 강하지만 덜 자주 손상됨
    'PCL': {
        'name_kr': 'PCL',
        'slack_length': 0.038,
        'linear_stiffness': 9000,                 # ACL보다 높은 강성 → PCL이 더 강함
        'transition_strain': 0.06,
        'damping_coefficient': 0.003,
        'estimated_failure_force': 3000,
    },
    # 슬개건(PatellarTendon): 대퇴사두근의 힘을 경골로 전달하는 건, 점프/착지 시 부하
    # estimated_failure_force가 매우 높음(10000N) → 매우 강한 구조물
    'PatellarTendon': {
        'name_kr': 'Patellar Tendon',
        'slack_length': 0.050,
        'linear_stiffness': 15000,                # 매우 높은 강성 (N/m)
        'transition_strain': 0.05,
        'damping_coefficient': 0.005,
        'estimated_failure_force': 10000,
    },
    # 극상인대(SupraspinousLig): 척추 극돌기를 연결, 과도한 전방 굴곡 시 부하
    'SupraspinousLig': {
        'name_kr': 'Supraspinous Lig.',
        'slack_length': 0.045,
        'linear_stiffness': 3000,
        'transition_strain': 0.06,
        'damping_coefficient': 0.002,
        'estimated_failure_force': 1500,
    },
    # 상완와인대(GlenohumeralLig): 어깨 관절 안정성 제공, 팔 과도한 외전/외회전 시 부하
    'GlenohumeralLig': {
        'name_kr': 'Glenohumeral Lig.',
        'slack_length': 0.025,
        'linear_stiffness': 2000,
        'transition_strain': 0.06,
        'damping_coefficient': 0.002,
        'estimated_failure_force': 800,
    },
    # 요추인대(LumbarLig): 요추 구조물의 안정성 제공, 과도한 체간 굴곡 시 파단 위험
    # transition_strain이 0.07로 가장 높음 → 비교적 탄성이 많음
    'LumbarLig': {
        'name_kr': 'Lumbar Lig.',
        'slack_length': 0.055,
        'linear_stiffness': 4000,
        'transition_strain': 0.07,                # 다른 인대보다 높은 전환 변형률
        'damping_coefficient': 0.003,
        'estimated_failure_force': 2000,
    },
}


# =============================================================================
# 7. 관절 각도 → 근육/인대 매핑 (Angle-to-Tissue Mapping)
# =============================================================================
# 각 근육/인대가 어느 관절 각도에 의해 활성화되는지, 그리고 각도 범위에 따른
# 정규화 섬유 길이(nfl) 또는 변형률(strain)이 어떻게 변하는지 정의합니다.
#
# ANGLE_TO_MUSCLE 형식:
#   {근육명: {
#       'joint': 해당 관절 각도 키 (BILATERAL_JOINT_ANGLES의 키),
#       'theta_range': (최소각도, 최대각도) [도 단위],
#       'nfl_range': (최소각에서의 정규화 섬유 길이, 최대각에서의 정규화 섬유 길이)
#   }}
#
# nfl(Normalized Fiber Length): 실제 섬유 길이 / 최적 섬유 길이
#   - nfl ≈ 1.0이면 최대 힘 발생 구간 (힘-길이 곡선 정점)
#   - nfl < 0.7 또는 nfl > 1.4이면 힘 발생 능력이 급감
#   - nfl_range 값이 감소 방향이면 해당 근육이 각도 증가 시 짧아짐을 의미
ANGLE_TO_MUSCLE = {
    # 대퇴사두근: 무릎 각도 60°(굴곡) → 섬유 길이 감소, 180°(신전) → 섬유 길이 증가
    'Quadriceps':      {'joint': 'Knee_Angle',     'theta_range': (60, 180), 'nfl_range': (0.7, 1.15)},
    # 햄스트링: 무릎 각도 증가 시 섬유 길이 감소 (대퇴사두근의 길항근)
    'Hamstrings':      {'joint': 'Knee_Angle',     'theta_range': (60, 180), 'nfl_range': (1.2, 0.8)},
    # 비복근: 발목 각도에 따라 부하가 변함, 60°(굴곡) 시 최대 부하
    'Gastrocnemius':   {'joint': 'Ankle_Angle',    'theta_range': (60, 120), 'nfl_range': (1.15, 0.8)},
    # 대둔근: 고관절 굴곡(90°)에서 최대 늘어남, 신전(180°)에서 짧아짐
    'GluteusMax':      {'joint': 'Hip_Angle',      'theta_range': (90, 180), 'nfl_range': (1.15, 0.85)},
    # 척추기립근: 체간 굴곡(120°)에서 최대 부하, 직립(180°)에서 상대적으로 이완
    'ErectorSpinae':   {'joint': 'Trunk_Angle',    'theta_range': (120, 180), 'nfl_range': (1.2, 0.9)},
    # 삼각근: 어깨 각도 0°(하수) → 짧아짐, 180°(완전 외전) → 최대 늘어남
    'Deltoid':         {'joint': 'Shoulder_Angle', 'theta_range': (0, 180), 'nfl_range': (0.8, 1.2)},
    # 이두근: 팔꿈치 굴곡(40°) 시 길이 감소, 신전(170°)에 가까울수록 늘어남
    'Biceps':          {'joint': 'Elbow_Angle',    'theta_range': (40, 170), 'nfl_range': (0.7, 1.2)},
    # 광배근: 어깨 각도 증가 시 섬유 길이 감소 (삼각근의 길항근)
    'LatissimusDorsi': {'joint': 'Shoulder_Angle', 'theta_range': (0, 180), 'nfl_range': (1.15, 0.8)},
}

# ANGLE_TO_LIGAMENT 형식:
#   {인대명: {
#       'joint': 해당 관절 각도 키,
#       'theta_range': (최소각도, 최대각도) [도 단위],
#       'strain_range': (최소각에서의 변형률, 최대각에서의 변형률)
#   }}
#
# strain(변형률) = (현재 길이 - slack_length) / slack_length
#   - 0이면 인대가 이완된 상태 (부하 없음)
#   - transition_strain 이하에서는 비선형(toe) 구간
#   - transition_strain 이상에서는 선형 구간 (힘이 급격히 증가)
ANGLE_TO_LIGAMENT = {
    # ACL: 무릎 굴곡(60°)에서 낮은 변형률, 완전 신전(180°)으로 갈수록 높아짐
    # → 무릎이 펴질수록 ACL에 더 많은 긴장이 가해짐
    'ACL':              {'joint': 'Knee_Angle',     'theta_range': (60, 180), 'strain_range': (0.01, 0.05)},
    # PCL: ACL과 반대 방향 — 무릎 굴곡 시 PCL에 더 많은 긴장이 가해짐
    'PCL':              {'joint': 'Knee_Angle',     'theta_range': (60, 180), 'strain_range': (0.05, 0.01)},
    # 슬개건: 무릎 굴곡(60°) 시 최대 변형률, 신전(180°)으로 갈수록 감소
    'PatellarTendon':   {'joint': 'Knee_Angle',     'theta_range': (60, 180), 'strain_range': (0.06, 0.02)},
    # 극상인대: 체간 굴곡(120°) 시 최대 변형률 — 허리를 앞으로 굽힐수록 부하 증가
    'SupraspinousLig':  {'joint': 'Trunk_Angle',    'theta_range': (120, 180), 'strain_range': (0.06, 0.01)},
    # 상완와인대: 어깨 각도가 클수록(팔이 더 올라갈수록) 변형률 증가
    'GlenohumeralLig':  {'joint': 'Shoulder_Angle', 'theta_range': (0, 180), 'strain_range': (0.01, 0.06)},
    # 요추인대: 체간 굴곡 시 최대 변형률(0.08로 전체 인대 중 가장 높음)
    # → 허리를 굽히는 동작이 요추인대에 가장 큰 위험을 줌
    'LumbarLig':        {'joint': 'Trunk_Angle',    'theta_range': (120, 180), 'strain_range': (0.08, 0.01)},
}


# =============================================================================
# 8. 하중 작업 프로파일 (Load Task Profiles)
# =============================================================================
# 소방관이 수행하는 대표적인 4가지 작업 유형별로 근육/인대 추가 부하 계수를 정의합니다.
# muscle_load_factor: 해당 작업 시 외부 하중이 근육 부하에 기여하는 비율 (0~1)
#   → 실제 적용: additional_force = load_kg × gravity × muscle_load_factor
# ligament_strain_factor: 해당 작업 시 외부 하중이 인대 변형률에 기여하는 비율 (0~1)
#   → 실제 적용: additional_strain = load_kg × gravity × ligament_strain_factor / stiffness
LOAD_TASK_PROFILES = {
    # 들어올리기(lift): 물건을 바닥에서 들어올리는 동작
    # → 척추기립근과 요추인대에 가장 큰 부하 (ErectorSpinae=0.45, LumbarLig=0.5)
    'lift': {
        'name': 'Lifting',
        'muscle_load_factor': {
            'Quadriceps': 0.35, 'Hamstrings': 0.20, 'Gastrocnemius': 0.10,
            'GluteusMax': 0.30, 'ErectorSpinae': 0.45, 'Deltoid': 0.15,
            'Biceps': 0.25, 'LatissimusDorsi': 0.20,
        },
        'ligament_strain_factor': {
            'ACL': 0.3, 'PCL': 0.2, 'PatellarTendon': 0.35,
            'SupraspinousLig': 0.4, 'GlenohumeralLig': 0.15, 'LumbarLig': 0.5,
        },
    },
    # 당기기(pull): 물건을 자신 쪽으로 끌어당기는 동작
    # → 이두근과 광배근에 더 많은 부하 (Biceps=0.35, LatissimusDorsi=0.40)
    'pull': {
        'name': 'Pulling',
        'muscle_load_factor': {
            'Quadriceps': 0.25, 'Hamstrings': 0.15, 'Gastrocnemius': 0.15,
            'GluteusMax': 0.20, 'ErectorSpinae': 0.30, 'Deltoid': 0.20,
            'Biceps': 0.35, 'LatissimusDorsi': 0.40,
        },
        'ligament_strain_factor': {
            'ACL': 0.2, 'PCL': 0.15, 'PatellarTendon': 0.2,
            'SupraspinousLig': 0.25, 'GlenohumeralLig': 0.35, 'LumbarLig': 0.35,
        },
    },
    # 운반(carry): 물건을 들고 이동하는 동작
    # → 지속적인 자세 유지로 여러 근육에 균형 있는 부하
    'carry': {
        'name': 'Carrying',
        'muscle_load_factor': {
            'Quadriceps': 0.30, 'Hamstrings': 0.15, 'Gastrocnemius': 0.20,
            'GluteusMax': 0.25, 'ErectorSpinae': 0.35, 'Deltoid': 0.25,
            'Biceps': 0.20, 'LatissimusDorsi': 0.15,
        },
        'ligament_strain_factor': {
            'ACL': 0.25, 'PCL': 0.2, 'PatellarTendon': 0.3,
            'SupraspinousLig': 0.3, 'GlenohumeralLig': 0.2, 'LumbarLig': 0.4,
        },
    },
    # 밀기(push): 물건을 앞으로 미는 동작
    # → 삼각근에 더 많은 부하 (Deltoid=0.35), 햄스트링과 광배근은 적음
    'push': {
        'name': 'Pushing',
        'muscle_load_factor': {
            'Quadriceps': 0.30, 'Hamstrings': 0.10, 'Gastrocnemius': 0.20,
            'GluteusMax': 0.25, 'ErectorSpinae': 0.25, 'Deltoid': 0.35,
            'Biceps': 0.15, 'LatissimusDorsi': 0.10,
        },
        'ligament_strain_factor': {
            'ACL': 0.2, 'PCL': 0.15, 'PatellarTendon': 0.25,
            'SupraspinousLig': 0.2, 'GlenohumeralLig': 0.3, 'LumbarLig': 0.3,
        },
    },
}


# =============================================================================
# 9. 위험도 임계값 (Risk Thresholds)
# =============================================================================
# 근육 스트레스 임계값 (Pa 단위)
# 스트레스 = 힘(N) / 생리적 단면적(m²) → 단위: Pa (파스칼)
# 임상 연구 기반 수치: 100kPa 이하는 안전, 600kPa 이상은 즉각적 손상 위험
MUSCLE_STRESS_THRESHOLDS = {
    'Low': 100e3,       # 100 kPa — 가벼운 부하, 일상적 활동 수준
    'Medium': 250e3,    # 250 kPa — 중간 부하, 주의 필요
    'High': 400e3,      # 400 kPa — 높은 부하, 피로 누적 및 미세 손상 위험
    'Critical': 600e3,  # 600 kPa — 임계 부하, 즉각적 근손상 위험
}

# 인대 변형률 임계값 (무차원)
# 변형률 = (늘어난 길이 - 이완 길이) / 이완 길이
# 임상 연구 기반: 6% 이상이면 microtrauma, 10% 이상이면 부분 파열, 15% 이상이면 완전 파열
LIGAMENT_STRAIN_THRESHOLDS = {
    'Low': 0.03,        # 3%  — 정상 기능 범위, 일상적 활동
    'Medium': 0.06,     # 6%  — transition strain 수준, 미세 손상 시작 가능
    'High': 0.10,       # 10% — 부분 파열 위험 구간
    'Critical': 0.15,   # 15% — 완전 파열 위험 구간
}

# 위험도 레벨 순서 (낮음 → 높음 순으로 정의)
# 이 순서를 기준으로 레벨 비교(index) 및 색상 매핑이 이루어짐
RISK_LEVELS = ['Normal', 'Low', 'Medium', 'High', 'Critical']

# 근육/인대 → 신체 부위 매핑
# UI 표시 시 해부학적 명칭 대신 직관적인 신체 부위명으로 표시하기 위해 사용
REGION_MAP = {
    'Quadriceps': 'Knee', 'Hamstrings': 'Knee/Thigh', 'Gastrocnemius': 'Ankle/Calf',
    'GluteusMax': 'Hip', 'ErectorSpinae': 'Lumbar', 'Deltoid': 'Shoulder',
    'Biceps': 'Elbow', 'LatissimusDorsi': 'Shoulder/Back',
    'ACL': 'Knee', 'PCL': 'Knee', 'PatellarTendon': 'Knee',
    'SupraspinousLig': 'Lumbar', 'GlenohumeralLig': 'Shoulder', 'LumbarLig': 'Lumbar',
}


# =============================================================================
# 10. 디스플레이 설정 (Display Settings)
# =============================================================================
# 듀얼 카메라 HUD 레이아웃
# [카메라1 (640x480)] [카메라2 (640x480)] [사이드 패널 (320px)]
# [                    하단 상태 바 (40px)                      ]
# 전체 창 크기: (640+640+320) × (480+40) = 1600 × 520
WINDOW_NAME = 'Dual-Camera Firefighter Pose Analysis'

# 사이드 패널: 우측에 위치하며 근육/인대 위험도 순위, 각도, 작업 정보 등 표시
SIDE_PANEL_WIDTH = 320    # 우측 분석 패널 너비 (px)

# 하단 상태 바: 현재 작업 유형, 체중, 하중, 프레임 수 등 시스템 상태 표시
BOTTOM_BAR_HEIGHT = 40    # 하단 상태 바 높이 (px)

# 위험도 색상 맵 (BGR 형식 — OpenCV는 RGB 대신 BGR 채널 순서 사용)
# Normal → Critical로 갈수록 초록에서 빨강으로 변화하여 직관적 위험도 인지 가능
RISK_COLORS = {
    'Normal':   (0, 180, 0),     # 초록 (BGR: Blue=0, Green=180, Red=0)
    'Low':      (0, 220, 100),   # 연두 (초록에 약간의 빨강 추가)
    'Medium':   (0, 200, 255),   # 주황 (Green+Red 혼합, Blue=0)
    'High':     (0, 100, 255),   # 진주황 (빨강 강조)
    'Critical': (0, 0, 255),     # 빨강 (BGR: Blue=0, Green=0, Red=255)
}

# 관절 각도 표시 라벨 (영문 - cv2.putText는 한글 미지원)
# OpenCV의 기본 폰트는 ASCII만 지원하므로 영문으로 정의
# 한글 표시가 필요하다면 PIL/FreeType 기반 폰트 렌더러로 교체 필요
JOINT_LABELS = {
    'Knee_Angle': 'Knee',
    'Hip_Angle': 'Hip',
    'Ankle_Angle': 'Ankle',
    'Shoulder_Angle': 'Shoulder',
    'Elbow_Angle': 'Elbow',
    'Trunk_Angle': 'Trunk',
}
