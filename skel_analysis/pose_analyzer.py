"""
pose_analyzer.py - MediaPipe 양측(Bilateral) 포즈 감지 모듈
=============================================================

[전체 시스템 내 역할]
이 모듈은 듀얼 카메라 기반 인체 자세 분석 시스템의 핵심 감지 레이어입니다.
각 카메라 스트림으로부터 전달된 BGR 영상 프레임을 받아, MediaPipe PoseLandmarker 모델로
33개 신체 랜드마크를 검출한 뒤, 좌/우 양측(Bilateral) 관절 각도와 각 관절의
visibility(가시성) 점수를 함께 반환합니다.

기존 oakd_realtime/pose_analyzer.py를 확장하여 좌/우 양측 관절 각도와
각 관절의 visibility 점수를 함께 반환합니다.

핵심 변경점 (기존 대비):
    1. left + right 양측 관절 각도 동시 추출
    2. 각 관절별 visibility 점수 반환 (가중 퓨전에 사용)
    3. 양측 visibility 가중 평균으로 단일 관절 각도 산출
    4. 듀얼 카메라 시스템에서 각 카메라가 독립적인 PoseAnalyzer 인스턴스를 가짐

[주요 클래스 및 함수]
- PoseAnalyzer : MediaPipe 기반 양측 관절 각도 추출 클래스
  - calc_angle()        : 세 점으로 구성된 관절 각도 계산 (정적 메서드)
  - calc_trunk_angle()  : 몸통 기울기 각도 계산 (정적 메서드)
  - process_frame()     : 프레임에서 관절 각도 + 시각화 이미지 반환 (메인 처리)
  - close()             : MediaPipe 리소스 해제

[입력/출력]
- 입력 : BGR 형식 numpy 배열 (카메라로부터 수신된 프레임, shape: H x W x 3)
- 출력 : (angles, visibility, annotated_frame, coords, vis_scores) 5-튜플
         - angles            : Dict[str, float]  각 관절별 가중 평균 각도 (단위: 도)
         - visibility        : Dict[str, float]  각 관절별 평균 가시성 점수 (0~1)
         - annotated_frame   : np.ndarray        스켈레톤과 각도가 오버레이된 BGR 이미지
         - coords            : Dict[str, np.ndarray]  랜드마크 3D 좌표 (정규화)
         - vis_scores        : Dict[str, float]  각 랜드마크별 visibility 점수

사용 예시:
    analyzer = PoseAnalyzer()
    result = analyzer.process_frame(bgr_frame)
    if result is not None:
        angles, visibility, annotated = result
        # angles: {'Knee_Angle': 145.2, ...}  (양측 가중 평균)
        # visibility: {'Knee_Angle': 0.85, ...}  (평균 가시성)
"""

import os
import numpy as np
import cv2
import mediapipe as mp
from typing import Dict, Optional, Tuple

# config 모듈에서 포즈 감지 관련 상수 및 관절 정의 불러오기
from config import (
    POSE_MIN_DETECTION_CONF, POSE_MIN_TRACKING_CONF,
    JOINT_LABELS, BILATERAL_JOINT_ANGLES, MIN_VISIBILITY_THRESHOLD,
)

# MediaPipe Tasks API 네임스페이스
# mp.tasks.vision 을 줄여서 사용하기 위한 별칭 선언
_vision = mp.tasks.vision
# BaseOptions: 모델 경로/버퍼 등 공통 설정을 담당하는 클래스
_BaseOptions = mp.tasks.BaseOptions

# 모델 파일 경로 (바이너리 로딩으로 유니코드 경로 문제 우회)
# 이 파일과 동일한 디렉토리에 모델 파일이 위치해야 합니다.
_MODEL_FILENAME = 'pose_landmarker_full.task'
# __file__의 절대 경로를 기준으로 모델 파일 경로를 구성하여
# 스크립트 실행 위치에 관계없이 올바른 경로를 참조하도록 합니다.
_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), _MODEL_FILENAME)


class PoseAnalyzer:
    """
    MediaPipe PoseLandmarker 기반 양측(Bilateral) 관절 각도 추출기.

    기존 단일(left만) 분석을 확장하여 좌/우 모두 분석하고,
    각 관절의 visibility를 함께 반환합니다.

    [클래스 역할]
    - MediaPipe PoseLandmarker (VIDEO 모드) 를 초기화하고,
      프레임 단위로 인체 포즈를 감지합니다.
    - 감지된 33개 랜드마크를 기반으로 주요 관절(무릎, 엉덩이, 발목, 어깨, 팔꿈치,
      몸통)의 각도를 좌/우 양측으로 계산합니다.
    - 좌/우 중 한쪽이 카메라에 가려졌을 때, visibility 점수를 이용한
      가중 평균으로 신뢰도 높은 최종 각도를 산출합니다.

    [주요 속성 (Attributes)]
    - LANDMARKS : dict
        MediaPipe 33개 랜드마크 이름 → 인덱스 매핑 테이블
    - _POSE_CONNECTIONS : list
        스켈레톤 시각화용 연결선 정보 (MediaPipe 내장)
    - _landmarker : PoseLandmarker
        초기화된 MediaPipe PoseLandmarker 인스턴스
    - _frame_ts_ms : int
        VIDEO 모드에서 단조 증가해야 하는 프레임 타임스탬프 (밀리초)

    [사용 예시]
    >>> analyzer = PoseAnalyzer()
    >>> result = analyzer.process_frame(bgr_frame)
    >>> if result is not None:
    ...     angles, visibility, annotated, coords, vis_scores = result
    ...     print(angles['Knee_Angle'])   # 예: 142.5
    >>> analyzer.close()
    """

    # MediaPipe 기준 33개 랜드마크 인덱스 매핑 (좌/우 모두 포함)
    # 인덱스 번호는 MediaPipe Pose Landmarker 공식 사양을 따릅니다.
    # 관절 각도 계산 시 이 딕셔너리를 통해 좌표 배열에 접근합니다.
    LANDMARKS = {
        'nose': 0,
        'left_shoulder': 11,  'right_shoulder': 12,
        'left_elbow': 13,     'right_elbow': 14,
        'left_wrist': 15,     'right_wrist': 16,
        'left_hip': 23,       'right_hip': 24,
        'left_knee': 25,      'right_knee': 26,
        'left_ankle': 27,     'right_ankle': 28,
        'left_heel': 29,      'right_heel': 30,
        'left_foot_index': 31, 'right_foot_index': 32,
    }

    # 스켈레톤 연결선 (시각화용)
    # MediaPipe 내장 연결선 목록을 사용하여 뼈대 구조를 화면에 그립니다.
    _POSE_CONNECTIONS = _vision.PoseLandmarksConnections.POSE_LANDMARKS

    def __init__(self, min_detection_confidence=None, min_tracking_confidence=None):
        """
        PoseAnalyzer 초기화.

        MediaPipe PoseLandmarker를 VIDEO 모드로 설정하고 모델을 로드합니다.
        모델 파일은 바이너리 버퍼로 직접 읽어 유니코드 경로 문제를 우회합니다.

        Parameters
        ----------
        min_detection_confidence : float, optional
            포즈 검출 최소 신뢰도 임계값 (0.0 ~ 1.0).
            None이면 config.py의 POSE_MIN_DETECTION_CONF 기본값을 사용합니다.
        min_tracking_confidence : float, optional
            포즈 추적 최소 신뢰도 임계값 (0.0 ~ 1.0).
            None이면 config.py의 POSE_MIN_TRACKING_CONF 기본값을 사용합니다.

        [처리 흐름]
        1. 외부 파라미터가 None이면 config 상수로 대체
        2. 모델 파일(.task)을 바이너리로 읽어 메모리 버퍼에 로드
        3. PoseLandmarkerOptions 구성 후 PoseLandmarker 인스턴스 생성
        4. 타임스탬프 카운터 초기화
        """
        # 인자가 None이면 config 기본값을 사용 (유연한 파라미터 오버라이드 지원)
        det = min_detection_confidence if min_detection_confidence is not None else POSE_MIN_DETECTION_CONF
        trk = min_tracking_confidence if min_tracking_confidence is not None else POSE_MIN_TRACKING_CONF

        # 모델 바이너리 로딩 (유니코드 경로 우회)
        # 파일 경로를 문자열로 전달할 경우 한글/특수문자가 포함된 경로에서
        # MediaPipe 내부에서 오류가 발생할 수 있으므로, 바이너리로 직접 읽어 버퍼로 전달합니다.
        with open(_MODEL_PATH, 'rb') as f:
            model_data = f.read()

        # VIDEO 모드: 연속 프레임 처리에 최적화된 모드
        # IMAGE 모드는 독립 프레임, LIVE_STREAM 모드는 비동기 콜백 방식과 달리
        # VIDEO 모드는 타임스탬프 기반 동기 처리로 추적 정확도가 높습니다.
        options = _vision.PoseLandmarkerOptions(
            base_options=_BaseOptions(model_asset_buffer=model_data),
            running_mode=_vision.RunningMode.VIDEO,
            num_poses=1,                                    # 단일 인물만 감지
            min_pose_detection_confidence=det,
            min_pose_presence_confidence=det,
            min_tracking_confidence=trk,
        )
        self._landmarker = _vision.PoseLandmarker.create_from_options(options)

        # VIDEO 모드 타임스탬프 (단조 증가 필수)
        # MediaPipe VIDEO 모드는 타임스탬프가 단조 증가해야 하므로
        # 실제 시스템 시간 대신 프레임마다 일정량(33ms)을 증가시키는 카운터를 사용합니다.
        self._frame_ts_ms = 0

    @staticmethod
    def calc_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        """
        세 점 A, B(꼭짓점), C로 정의되는 관절 각도를 계산합니다.

        벡터 내적과 역코사인으로 0~180도 범위의 각도를 반환합니다.
        수치 안정성을 위해 분모에 epsilon 추가, cos값 클리핑을 적용합니다.

        Parameters
        ----------
        a : np.ndarray
            관절 앞쪽 점의 3D 좌표 (예: 엉덩이)
        b : np.ndarray
            관절 꼭짓점의 3D 좌표 (예: 무릎) — 각도 측정의 기준점
        c : np.ndarray
            관절 뒤쪽 점의 3D 좌표 (예: 발목)

        Returns
        -------
        float
            세 점이 이루는 각도 (단위: 도, 범위: 0.0 ~ 180.0)

        [처리 흐름]
        1. b를 원점으로 하는 두 방향 벡터 ba, bc 계산
        2. 벡터 내적을 각 벡터의 크기 곱으로 나눠 cos 값 산출
           (분모에 1e-10 추가 → 영벡터로 인한 ZeroDivisionError 방지)
        3. cos 값을 [-1, 1]로 클리핑 → arccos 도메인 보호
        4. arccos 결과를 라디안 → 도(degree)로 변환하여 반환
        """
        # b를 원점으로 하는 두 방향 벡터 계산
        ba = a - b
        bc = c - b
        # cos(θ) = (ba · bc) / (|ba| * |bc|)
        # 분모에 1e-10을 더해 두 점이 일치하거나 벡터 크기가 0일 때 발생하는
        # 수치 불안정(ZeroDivisionError 또는 NaN) 을 방지합니다.
        cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-10)
        # 부동소수점 오차로 cos 값이 ±1을 약간 벗어날 수 있으므로
        # arccos 정의역 [-1, 1] 내로 강제 클리핑합니다.
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        # 라디안 → 도(degree) 변환 후 파이썬 float으로 반환
        return float(np.degrees(np.arccos(cos_angle)))

    @staticmethod
    def calc_trunk_angle(shoulder: np.ndarray, hip: np.ndarray) -> float:
        """
        몸통(trunk) 전방 기울기 각도 계산.

        어깨-엉덩이 벡터와 수직선(vertical) 사이의 각도를 측정합니다.
        180도 = 완전 직립, 90도 = 수평 굴곡.

        Parameters
        ----------
        shoulder : np.ndarray
            어깨 랜드마크의 3D 좌표
        hip : np.ndarray
            엉덩이 랜드마크의 3D 좌표

        Returns
        -------
        float
            몸통 기울기 각도 (단위: 도)
            - 180도: 완전히 직립한 자세
            - 90도 이하: 앞으로 크게 굽힌 자세

        [처리 흐름]
        1. 엉덩이에서 어깨 방향으로 몸통 벡터(trunk_vec) 계산
        2. 기준 수직선(vertical) = [0, -1, 0] 정의
           (이미지 좌표계에서 y축이 아래 방향이므로, 위쪽이 -y)
        3. 몸통 벡터와 수직선의 cos 값 계산 후 arccos으로 각도 산출
        4. 180 - θ 보정: 직립 시 0도가 되는 arccos 결과를 직립=180도 기준으로 변환
        """
        # 엉덩이 → 어깨 방향 벡터: 몸통의 방향을 나타냄
        trunk_vec = shoulder - hip
        # 이미지 좌표계에서 y축은 아래 방향이므로, "위쪽"을 나타내는 수직선은 [0, -1, 0]
        vertical = np.array([0, -1, 0])
        # cos(θ) = (trunk_vec · vertical) / |trunk_vec|
        # vertical은 단위벡터(크기=1)이므로 분모에 |trunk_vec|만 사용
        # 1e-10을 더해 영벡터 입력에 대한 수치 안정성 확보
        cos_angle = np.dot(trunk_vec, vertical) / (np.linalg.norm(trunk_vec) + 1e-10)
        # cos 클리핑으로 arccos 정의역 보호
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        # 직립 자세가 0도(arccos=0)가 아닌 180도가 되도록 보정
        # arccos(1) = 0이므로 완전 직립 시 0도 → 180 - 0 = 180도로 변환됩니다.
        return 180.0 - float(np.degrees(np.arccos(cos_angle)))

    def process_frame(self, frame: np.ndarray) -> Optional[Tuple[Dict[str, float], Dict[str, float], np.ndarray]]:
        """
        단일 프레임에서 양측(Bilateral) 관절 각도 + visibility를 추출합니다.

        처리 파이프라인:
        1. BGR → RGB 변환 → MediaPipe 포즈 검출
        2. 각 관절의 left/right 양측 각도 계산
        3. visibility 가중 평균으로 최종 각도 산출
        4. 스켈레톤 + 각도 라벨 시각화

        Parameters
        ----------
        frame : np.ndarray
            BGR 형식의 입력 프레임 (shape: H x W x 3)
            OpenCV로 캡처한 프레임을 그대로 전달하면 됩니다.

        Returns
        -------
        Optional[Tuple[Dict, Dict, np.ndarray, Dict, Dict]]
            포즈 미검출 시 None.
            검출 시 (angles, visibility, annotated_frame, coords, vis_scores) 5-튜플:
            - angles:      {'Knee_Angle': float, ...} 양측 가중 평균 각도
            - visibility:  {'Knee_Angle': float, ...} 평균 가시성 점수
            - annotated_frame: 스켈레톤이 그려진 프레임
            - coords:      {'left_knee': np.array([x,y,z]), ...} 33개 랜드마크 3D 좌표
                           x, y: 정규화 이미지 좌표 (0~1)
                           z:    깊이 (엉덩이 중점 기준, 음수=카메라 가까운 쪽)
            - vis_scores:  {'left_knee': float, ...} 랜드마크별 visibility (0~1)

        [처리 흐름 상세]
        1. BGR → RGB 변환 및 MediaPipe Image 객체 생성
        2. 타임스탬프 33ms 증가 (VIDEO 모드 요구사항)
        3. detect_for_video() 호출로 포즈 감지 수행
        4. 포즈 미검출 시 None 즉시 반환
        5. 각 랜드마크 이름별 좌표(coords) 및 visibility(vis_scores) 딕셔너리 구성
        6. BILATERAL_JOINT_ANGLES 설정을 순회하며 양측 관절 각도 계산
           - 일반 관절: calc_angle() (세 점 기반 각도)
           - 몸통 관절: calc_trunk_angle() (수직선 기준 기울기)
           - visibility 가중 평균으로 최종 각도 퓨전
        7. OpenCV로 스켈레톤 연결선 및 랜드마크 점 시각화
        8. 각도 값을 해당 관절 위치에 텍스트로 오버레이
        """
        # BGR → RGB 변환
        # MediaPipe는 RGB 형식을 입력으로 받으므로 OpenCV의 BGR 이미지를 변환합니다.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # 타임스탬프 증가 및 포즈 검출
        # VIDEO 모드에서는 타임스탬프가 반드시 이전 값보다 커야 합니다.
        # 33ms는 약 30fps에 해당하며, 실제 프레임 시간과 무관하게 단조 증가를 보장합니다.
        self._frame_ts_ms += 33
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms=self._frame_ts_ms)

        # 원본 프레임 복사본에 시각화 결과를 그립니다 (원본 프레임 보존)
        annotated = frame.copy()

        # 포즈 미검출: 랜드마크 리스트가 비어있으면 None 반환
        # 이후 호출자가 None 체크로 프레임 스킵 여부를 결정합니다.
        if not result.pose_landmarks or len(result.pose_landmarks) == 0:
            return None

        # 첫 번째(단일) 인물의 랜드마크 목록 추출
        # num_poses=1로 설정했으므로 항상 인덱스 0만 사용합니다.
        landmarks = result.pose_landmarks[0]

        # 랜드마크 좌표 + visibility 추출
        # LANDMARKS 딕셔너리를 순회하며 각 랜드마크의 (x, y, z) 좌표와
        # visibility 점수를 이름 기반 딕셔너리로 재구성합니다.
        # hasattr 체크: 일부 MediaPipe 버전에서 visibility 속성이 없을 수 있으므로
        # 없는 경우 1.0(완전히 보임)으로 기본값을 설정합니다.
        coords = {}
        vis_scores = {}
        for name, idx in self.LANDMARKS.items():
            lm = landmarks[idx]
            coords[name] = np.array([lm.x, lm.y, lm.z])
            vis_scores[name] = lm.visibility if hasattr(lm, 'visibility') else 1.0

        # ====================================================================
        # 양측(Bilateral) 관절 각도 계산
        # ====================================================================
        # 각 관절에 대해 left/right 양측의 각도와 visibility를 구한 후,
        # visibility 가중 평균으로 최종 각도를 결정합니다.
        #
        # [퓨전 수식]
        #   w_left  = vis_left  / (vis_left + vis_right + epsilon)
        #   w_right = vis_right / (vis_left + vis_right + epsilon)
        #   angle   = w_left * angle_left + w_right * angle_right
        #
        #   → 가시성이 높을수록 해당 쪽의 각도에 더 많은 가중치를 부여합니다.
        #   → 두 visibility 합이 0에 가까울 때 epsilon이 수치 안정성을 제공합니다.
        #
        # 한쪽만 보이면 (vis < MIN_VISIBILITY_THRESHOLD) 보이는 쪽만 사용합니다.
        # 양쪽 모두 불가능하면 자세 기본값(직립=180도, 몸통=170도)을 할당합니다.
        # ====================================================================
        angles = {}
        visibility = {}

        for angle_name, config in BILATERAL_JOINT_ANGLES.items():
            # 몸통(trunk) 관절 여부 플래그: True이면 calc_trunk_angle() 사용
            is_trunk = config.get('is_trunk', False)

            # ──────────────────────────────────────────
            # 왼쪽 관절 각도 + visibility 계산
            # ──────────────────────────────────────────
            left_pts = config['left']
            # 관절을 구성하는 랜드마크 중 visibility가 가장 낮은 값을 해당 관절의 신뢰도로 사용
            # (약한 고리 이론: 가장 잘 안 보이는 점이 신뢰도를 결정)
            # 몸통 관절은 두 점만 사용하므로 세 번째 점을 left_pts[1]로 대체합니다.
            left_vis = min(vis_scores.get(left_pts[0], 0),
                          vis_scores.get(left_pts[1], 0),
                          vis_scores.get(left_pts[2], 0) if not is_trunk else vis_scores.get(left_pts[1], 0))
            left_angle = None
            # MIN_VISIBILITY_THRESHOLD 미만이면 해당 관절이 가려진 것으로 판단하여 계산 생략
            if left_vis >= MIN_VISIBILITY_THRESHOLD:
                if is_trunk:
                    # 몸통 관절: 두 점(어깨, 엉덩이)으로 수직선 기준 기울기 계산
                    left_angle = self.calc_trunk_angle(coords[left_pts[0]], coords[left_pts[1]])
                else:
                    # 일반 관절: 세 점으로 구성된 각도 계산
                    left_angle = self.calc_angle(
                        coords[left_pts[0]], coords[left_pts[1]], coords[left_pts[2]])

            # ──────────────────────────────────────────
            # 오른쪽 관절 각도 + visibility 계산
            # ──────────────────────────────────────────
            right_pts = config['right']
            # 오른쪽도 왼쪽과 동일한 방식으로 관절 최소 visibility 산출
            right_vis = min(vis_scores.get(right_pts[0], 0),
                           vis_scores.get(right_pts[1], 0),
                           vis_scores.get(right_pts[2], 0) if not is_trunk else vis_scores.get(right_pts[1], 0))
            right_angle = None
            if right_vis >= MIN_VISIBILITY_THRESHOLD:
                if is_trunk:
                    right_angle = self.calc_trunk_angle(coords[right_pts[0]], coords[right_pts[1]])
                else:
                    right_angle = self.calc_angle(
                        coords[right_pts[0]], coords[right_pts[1]], coords[right_pts[2]])

            # ──────────────────────────────────────────
            # visibility 가중 평균으로 최종 각도(fused_angle) 결정
            # ──────────────────────────────────────────
            # epsilon: 두 visibility 합이 0일 때 0으로 나누는 것을 방지하기 위한 극소값
            eps = 1e-6
            if left_angle is not None and right_angle is not None:
                # 양쪽 모두 유효 → 가중 평균
                # w_left  = vis_left  / (vis_left + vis_right + ε) → 신뢰도 비례 가중치
                # w_right = vis_right / (vis_left + vis_right + ε) → 신뢰도 비례 가중치
                # w_left + w_right ≈ 1 이므로 가중 합이 각도 범위를 유지합니다.
                w_left = left_vis / (left_vis + right_vis + eps)
                w_right = right_vis / (left_vis + right_vis + eps)
                fused_angle = w_left * left_angle + w_right * right_angle
                # 최종 visibility: 양쪽 평균값으로 전체 신뢰도 표현
                fused_vis = (left_vis + right_vis) / 2.0
            elif left_angle is not None:
                # 왼쪽만 유효: 오른쪽이 가려졌거나 신뢰도 미달
                fused_angle = left_angle
                fused_vis = left_vis
            elif right_angle is not None:
                # 오른쪽만 유효: 왼쪽이 가려졌거나 신뢰도 미달
                fused_angle = right_angle
                fused_vis = right_vis
            else:
                # 양쪽 모두 불가 → 기본값 (직립 자세 가정)
                # 일반 관절은 완전 신전(180도), 몸통은 거의 직립(170도)을 기본으로 설정
                # visibility=0으로 하여 후처리 단계에서 낮은 신뢰도 데이터임을 알립니다.
                fused_angle = 180.0 if not is_trunk else 170.0
                fused_vis = 0.0

            angles[angle_name] = fused_angle
            visibility[angle_name] = fused_vis

        # ====================================================================
        # 스켈레톤 시각화 (OpenCV 직접 그리기)
        # ====================================================================
        # MediaPipe 내장 시각화 도구 대신 OpenCV를 사용하여 연결선과 관절점을
        # 직접 그림으로써 색상·크기·스타일을 자유롭게 제어합니다.
        h_ann, w_ann = annotated.shape[:2]
        # 각 연결선(bone)을 초록색 선으로 그립니다.
        # 정규화 좌표(0~1)를 픽셀 좌표로 변환하기 위해 이미지 너비/높이를 곱합니다.
        for conn in self._POSE_CONNECTIONS:
            lm_s = landmarks[conn.start]
            lm_e = landmarks[conn.end]
            x1, y1 = int(lm_s.x * w_ann), int(lm_s.y * h_ann)
            x2, y2 = int(lm_e.x * w_ann), int(lm_e.y * h_ann)
            # BGR (0, 255, 0) = 초록색, 선 두께 2픽셀
            cv2.line(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # 각 랜드마크 위치에 빨간 원(관절점)을 그립니다.
        for lm in landmarks:
            px, py = int(lm.x * w_ann), int(lm.y * h_ann)
            # BGR (0, 0, 255) = 빨간색, 반지름 3픽셀, 채워진 원(-1)
            cv2.circle(annotated, (px, py), 3, (0, 0, 255), -1)

        # 관절 각도 라벨 오버레이
        # 각도 텍스트를 표시할 위치를 왼쪽 관절 좌표 기준으로 설정합니다.
        # 좌/우 중 시각화 기준이 되는 왼쪽 랜드마크 좌표를 사용합니다.
        h, w = frame.shape[:2]
        # 왼쪽 관절 위치에 각도 표시 (기존 호환)
        # 듀얼 카메라 환경에서도 일관된 표시 위치를 유지하기 위해 왼쪽 기준으로 고정합니다.
        angle_positions = {
            'Knee_Angle': coords.get('left_knee'),
            'Hip_Angle': coords.get('left_hip'),
            'Ankle_Angle': coords.get('left_ankle'),
            'Shoulder_Angle': coords.get('left_shoulder'),
            'Elbow_Angle': coords.get('left_elbow'),
        }

        for angle_name, angle_val in angles.items():
            pos = angle_positions.get(angle_name)
            if pos is not None:
                # 정규화 좌표(0~1) → 픽셀 좌표 변환
                px, py = int(pos[0] * w), int(pos[1] * h)
                # JOINT_LABELS에서 표시용 한글/영문 라벨 가져오기 (없으면 angle_name 사용)
                label = JOINT_LABELS.get(angle_name, angle_name)
                vis_val = visibility.get(angle_name, 0)
                # 색상: visibility에 따라 노란(높음) → 빨강(낮음)
                # visibility > 0.5: 신뢰도 높음 → 노란색 (0, 255, 255)
                # visibility ≤ 0.5: 신뢰도 낮음 → 주황색 (0, 165, 255)
                color = (0, 255, 255) if vis_val > 0.5 else (0, 165, 255)
                # 관절 위치에서 오른쪽으로 10픽셀 오프셋하여 텍스트 겹침 방지
                cv2.putText(annotated, f'{label}:{angle_val:.0f}',
                            (px + 10, py), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            color, 1, cv2.LINE_AA)

        # 5-튜플 반환: 각도, 가시성, 시각화 프레임, 랜드마크 좌표, 랜드마크 가시성
        return angles, visibility, annotated, coords, vis_scores

    def close(self):
        """MediaPipe PoseLandmarker 리소스 해제.

        프로그램 종료 또는 카메라 스트림 중단 시 반드시 호출하여
        MediaPipe 내부 리소스(스레드, 메모리 등)를 정상적으로 해제해야 합니다.
        """
        self._landmarker.close()
