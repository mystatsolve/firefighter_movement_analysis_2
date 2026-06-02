"""
realtime_display.py - 듀얼 카메라 실시간 HUD 디스플레이 모듈
=============================================================

전체 시스템에서 이 파일의 역할:
    - 2대(또는 1대) 카메라의 영상 프레임을 실시간으로 하나의 캔버스에 합성하여 화면에 출력한다.
    - 좌측 영역에는 스켈레톤이 오버레이된 카메라 영상을 배치하고,
      우측 사이드 패널에는 퓨전된 관절 각도·신뢰도·부위별 위험도를 시각화한다.
    - 하단 상태 바에는 FPS, 활성 카메라 수, 포즈 감지율, 녹화 인디케이터,
      분석 횟수, 그리고 START/STOP 버튼을 렌더링한다.
    - 마우스 콜백으로 START/STOP 버튼 클릭 이벤트를 처리하여 상위 레이어에 전달한다.

주요 클래스:
    RealtimeDisplay : 전체 HUD를 구성·렌더링·표시하는 핵심 클래스

주요 함수/메서드:
    __init__          : 캔버스 크기 계산 및 상태 초기화
    _update_fps       : 1초 단위 FPS 갱신
    _draw_side_panel  : 우측 분석 패널(관절 각도, 신뢰도 바, 위험도 바, 종합 위험도) 렌더링
    _draw_bottom_bar  : 하단 상태 바(FPS, 카메라, 감지율, 녹화, 분석 횟수, 버튼) 렌더링
    render            : 전체 HUD 캔버스를 합성하여 반환
    setup_mouse_callback : OpenCV 창에 마우스 콜백 등록
    _mouse_callback   : 버튼 히트 테스트 및 클릭 플래그 설정
    pop_btn_click     : 버튼 클릭 이벤트를 단 한 번 소비하는 게이트
    show              : 캔버스를 OpenCV 창에 표시하고 키 입력 반환
    canvas_size       : 캔버스 해상도 프로퍼티
    destroy           : 창 정리 메서드

입력:
    - 카메라 원본 프레임, 스켈레톤 오버레이 프레임 (np.ndarray)
    - 퓨전된 관절 각도, 신뢰도, 생체역학 분석 결과 (Dict)
    - 녹화 상태, 감지율, 분석 횟수 등 시스템 상태 값

출력:
    - render() → 합성된 HUD 이미지 (np.ndarray)
    - show()   → OpenCV 창 표시 + 키 코드 반환 (int)

화면 레이아웃:
    +------------------+------------------+------------------+
    |   카메라 1        |   카메라 2        |   분석 패널      |
    |   (640x480)      |   (640x480)      |   (320x480)     |
    |   스켈레톤+각도   |   스켈레톤+각도   |   위험도 바차트  |
    +------------------+------------------+------------------+
    |        하단 상태 바: FPS, 카메라수, 감지율, 녹화 상태   |
    +--------------------------------------------------------+

단일 카메라 모드:
    +------------------------------------+------------------+
    |   카메라 1 (640x480)               |   분석 패널      |
    +------------------------------------+------------------+
    |            하단 상태 바                                |
    +-------------------------------------------------------+
"""

import cv2
import numpy as np
import time
from typing import Dict, Optional, List

# config 모듈에서 해상도, 패널 크기, 창 이름, 색상 정의 등 전역 상수를 가져온다.
# 이 상수들은 프로젝트 전체에서 공유되므로 하드코딩하지 않는다.
from config import (
    OAKD_RESOLUTION_W, OAKD_RESOLUTION_H,
    SIDE_PANEL_WIDTH, BOTTOM_BAR_HEIGHT,
    WINDOW_NAME, RISK_COLORS, RISK_LEVELS,
    JOINT_LABELS,
)


class RealtimeDisplay:
    """
    듀얼 카메라 실시간 HUD 디스플레이.

    OpenCV 기반으로 카메라 영상, 포즈 스켈레톤, 퓨전 각도, 위험도를
    실시간으로 시각화합니다.

    Attributes
    ----------
    _is_dual : bool
        듀얼 카메라 모드 여부
    _cam_w : int
        카메라 프레임 폭 (픽셀)
    _cam_h : int
        카메라 프레임 높이 (픽셀)
    _panel_w : int
        우측 사이드 패널 폭 (픽셀)
    _bar_h : int
        하단 상태 바 높이 (픽셀)
    _total_w : int
        전체 캔버스 폭 = (카메라 수 × cam_w) + panel_w
    _total_h : int
        전체 캔버스 높이 = cam_h + bar_h
    _fps_time : float
        마지막 FPS 계산 시각 (Unix timestamp)
    _fps_count : int
        현재 1초 구간 내 누적 프레임 수
    _current_fps : float
        가장 최근에 계산된 FPS 값
    _btn_bounds : tuple or None
        START/STOP 버튼의 캔버스 절대 좌표 (x1, y1, x2, y2)
    _btn_clicked : bool
        버튼 클릭 발생 여부 플래그

    사용 예시
    ----------
    >>> display = RealtimeDisplay(is_dual=True)
    >>> display.setup_mouse_callback()
    >>> while True:
    ...     canvas = display.render(frames, annotated_frames, fused_angles, ...)
    ...     key = display.show(canvas)
    ...     if display.pop_btn_click():
    ...         toggle_recording()
    ...     if key == ord('q'):
    ...         break
    >>> display.destroy()
    """

    def __init__(self, is_dual=True):
        """
        RealtimeDisplay 인스턴스를 초기화합니다.

        캔버스 크기를 계산하고, FPS 카운터와 버튼 상태를 초기화합니다.

        Parameters
        ----------
        is_dual : bool
            듀얼 카메라 모드 여부. False면 단일 카메라 레이아웃.
        """
        self._is_dual = is_dual
        self._cam_w = OAKD_RESOLUTION_W
        self._cam_h = OAKD_RESOLUTION_H
        self._panel_w = SIDE_PANEL_WIDTH
        self._bar_h = BOTTOM_BAR_HEIGHT

        # 전체 캔버스 크기 계산
        # 듀얼 모드: 카메라 2개 가로 배치 + 사이드 패널
        # 단일 모드: 카메라 1개 + 사이드 패널
        num_cams = 2 if is_dual else 1
        self._total_w = self._cam_w * num_cams + self._panel_w
        self._total_h = self._cam_h + self._bar_h

        # FPS 계산용
        # _fps_time: 마지막 FPS 갱신 시점, _fps_count: 그 이후 렌더링된 프레임 수
        self._fps_time = time.time()
        self._fps_count = 0
        self._current_fps = 0.0

        # START/STOP 버튼 상태
        # _btn_bounds: 버튼 영역을 캔버스 절대 좌표로 저장하여 마우스 히트 테스트에 사용
        self._btn_bounds = None   # (x1, y1, x2, y2) 캔버스 좌표
        self._btn_clicked = False

    def _update_fps(self):
        """
        FPS를 1초 단위로 갱신합니다. 매 프레임 render() 진입 시 호출됩니다.

        처리 흐름:
            1. 프레임 카운터를 1 증가시킨다.
            2. 마지막 갱신 이후 경과 시간이 1초 이상이면,
               FPS = 누적 프레임 수 / 경과 시간으로 계산한다.
            3. 카운터와 기준 시각을 초기화한다.
        """
        self._fps_count += 1
        elapsed = time.time() - self._fps_time
        # 1초가 지난 경우에만 FPS를 갱신해 표시 값의 떨림(jitter)을 방지한다.
        if elapsed >= 1.0:
            self._current_fps = self._fps_count / elapsed
            self._fps_count = 0
            self._fps_time = time.time()

    def _draw_side_panel(self, panel: np.ndarray,
                         fused_angles: Optional[Dict[str, float]],
                         confidence: Optional[Dict[str, float]],
                         analysis_result: Optional[Dict]):
        """
        우측 분석 패널을 그립니다.

        패널 구성:
        - 상단: 퓨전된 관절 각도 + confidence 바
        - 중앙: 부위별 위험도 바 차트
        - 하단: 종합 위험도 표시

        처리 흐름:
            1. 패널 배경을 어두운 회색으로 초기화한다.
            2. "Fused Joint Angles" 섹션: 관절별 각도값과 신뢰도 바를 순서대로 그린다.
            3. 구분선을 그어 섹션을 시각적으로 분리한다.
            4. "Body Region Risks" 섹션: 각 신체 부위의 위험도 점수를 바 차트로 표시한다.
            5. 종합 위험 레벨(overall_risk)을 크게 표시한다.

        Parameters
        ----------
        panel : np.ndarray
            사이드 패널 캔버스 (panel_w x cam_h), 이 배열은 canvas의 슬라이스이므로
            in-place 수정이 canvas에 직접 반영된다.
        fused_angles : Dict[str, float] or None
            퓨전된 관절 각도 딕셔너리. 키는 관절 이름, 값은 각도(도).
            None이면 "No pose detected" 메시지를 표시한다.
        confidence : Dict[str, float] or None
            관절별 신뢰도 점수 (0.0~1.0).
            0.6 초과: 녹색, 0.3 초과: 노란색(황록), 이하: 빨간색.
        analysis_result : Dict or None
            생체역학 분석 결과 딕셔너리.
            'body_risks': {부위명: {'risk_level': str, 'risk_score': float}}
            'overall_risk': 종합 위험 레벨 문자열
        """
        # 배경: 어두운 회색
        # RGB (30,30,30)은 카메라 영상과 구분되면서 텍스트 가독성을 확보하는 색상이다.
        panel[:] = (30, 30, 30)
        y = 25

        # === 제목 ===
        # 섹션 헤더 텍스트를 흰색으로 표시하고, 아래에 구분선을 그어 섹션 경계를 명확히 한다.
        cv2.putText(panel, "Fused Joint Angles", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        y += 5
        cv2.line(panel, (10, y), (self._panel_w - 10, y), (100, 100, 100), 1)
        y += 20

        # === 퓨전 관절 각도 ===
        # fused_angles가 있을 때 각 관절에 대해 이름, 각도, 신뢰도 바를 한 줄씩 그린다.
        if fused_angles:
            for angle_name, angle_val in fused_angles.items():
                # JOINT_LABELS 딕셔너리에 표시용 한국어/약어 레이블이 없으면 키 이름을 그대로 사용
                label = JOINT_LABELS.get(angle_name, angle_name)
                # confidence가 None이면 기본값 0.0으로 처리하여 항상 바가 그려지도록 한다.
                conf = confidence.get(angle_name, 0.0) if confidence else 0.0

                # 관절 이름 + 각도값
                cv2.putText(panel, f"{label}:", (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
                # 각도값은 청록색(Cyan)으로 표시하여 라벨 텍스트와 시각적으로 구분한다.
                cv2.putText(panel, f"{angle_val:.1f}", (100, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

                # confidence 바 (최대 100px 너비)
                # bar_w = conf * 100  →  신뢰도 0.0~1.0을 0~100px 너비로 선형 매핑
                bar_x = 170
                bar_w = int(conf * 100)
                # 신뢰도에 따라 바 색상을 3단계로 구분한다:
                #   conf > 0.6  → 녹색 (신뢰 높음)
                #   conf > 0.3  → 노란색 계열 (중간)
                #   그 이하     → 빨간색 (신뢰 낮음)
                bar_color = (0, 200, 0) if conf > 0.6 else (0, 200, 255) if conf > 0.3 else (0, 0, 200)
                cv2.rectangle(panel, (bar_x, y - 10), (bar_x + bar_w, y - 2), bar_color, -1)
                # 회색 테두리로 바의 최대 너비(100px) 범위를 시각적으로 표시한다.
                cv2.rectangle(panel, (bar_x, y - 10), (bar_x + 100, y - 2), (80, 80, 80), 1)
                # 퍼센트 텍스트를 바 오른쪽에 작게 표시한다.
                cv2.putText(panel, f"{conf:.0%}", (bar_x + 105, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1, cv2.LINE_AA)
                y += 22
        else:
            # 포즈가 감지되지 않은 경우 빨간색으로 안내 메시지를 표시한다.
            cv2.putText(panel, "No pose detected", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1, cv2.LINE_AA)
            y += 22

        # 섹션 구분선
        y += 10
        cv2.line(panel, (10, y), (self._panel_w - 10, y), (100, 100, 100), 1)
        y += 20

        # === 부위별 위험도 ===
        cv2.putText(panel, "Body Region Risks", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        y += 25

        if analysis_result and 'body_risks' in analysis_result:
            for region, info in analysis_result['body_risks'].items():
                risk_level = info['risk_level']
                risk_score = info['risk_score']
                # RISK_COLORS 딕셔너리에 위험 레벨별 BGR 색상이 정의되어 있다.
                # 정의되지 않은 레벨은 회색(128,128,128)을 기본값으로 사용한다.
                color = RISK_COLORS.get(risk_level, (128, 128, 128))

                # 부위 이름
                # 너무 긴 문자열이 패널 밖으로 넘치지 않도록 최대 12자로 잘라낸다.
                display_name = region[:12]
                cv2.putText(panel, f"{display_name}:", (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)

                # 위험도 바 (점수 기반, 최대 4)
                # bar_w = (risk_score / 4.0) * bar_max_w
                # → 위험도 점수 0~4를 0~120px 너비로 선형 매핑
                # risk_score == 0일 때 bar_w = 2로 최소 너비를 보장해 바가 완전히 사라지지 않게 한다.
                bar_x = 120
                bar_max_w = 120
                bar_w = int(risk_score / 4.0 * bar_max_w) if risk_score > 0 else 2
                cv2.rectangle(panel, (bar_x, y - 10), (bar_x + bar_w, y - 2), color, -1)
                # 회색 테두리로 최대 너비(120px) 범위를 표시한다.
                cv2.rectangle(panel, (bar_x, y - 10), (bar_x + bar_max_w, y - 2), (80, 80, 80), 1)

                # 위험 레벨 텍스트를 바 오른쪽에 색상과 함께 표시한다.
                cv2.putText(panel, risk_level, (bar_x + bar_max_w + 5, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
                y += 22
        else:
            # 분석 결과가 아직 없거나 처리 중인 경우 노란색으로 대기 메시지를 표시한다.
            cv2.putText(panel, "Analyzing...", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 0), 1, cv2.LINE_AA)
            y += 22

        # 위험도 섹션 구분선
        y += 10
        cv2.line(panel, (10, y), (self._panel_w - 10, y), (100, 100, 100), 1)
        y += 20

        # === 종합 위험도 ===
        # 전체적인 위험 수준을 큰 폰트로 강조 표시하여 사용자가 한눈에 파악하게 한다.
        if analysis_result:
            overall = analysis_result.get('overall_risk', 'Normal')
            color = RISK_COLORS.get(overall, (128, 128, 128))
            cv2.putText(panel, "Overall Risk:", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            y += 30
            # fontScale=1.0, thickness=2로 다른 텍스트보다 크게 그려 주의를 끈다.
            cv2.putText(panel, overall, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)

    def _draw_bottom_bar(self, bar: np.ndarray,
                         num_cameras: int,
                         detection_rates: List[float],
                         is_recording: bool,
                         analysis_count: int):
        """
        하단 상태 바를 그립니다.

        표시 항목: FPS | 카메라 수 | 양쪽 감지율 | 녹화 상태 | 분석 횟수 | START/STOP 버튼

        처리 흐름:
            1. 바 배경을 짙은 회색으로 초기화한다.
            2. 좌측부터 FPS, 카메라 수, 감지율을 순서대로 출력한다.
            3. 녹화 중이면 깜빡이는 적색 원 + "REC" 텍스트를 표시한다.
            4. 분석 횟수를 출력한다.
            5. 우측 끝에 START/STOP 토글 버튼을 그리고, 캔버스 절대 좌표를 저장한다.

        Parameters
        ----------
        bar : np.ndarray
            하단 바 캔버스 (total_w × bar_h 크기의 슬라이스).
            canvas의 슬라이스이므로 in-place 수정이 canvas에 반영된다.
        num_cameras : int
            현재 활성화된 카메라 수 (1 또는 2)
        detection_rates : List[float]
            각 카메라의 포즈 감지율 (0.0~1.0).
            0.7 초과: 녹색, 0.3 초과: 노란색, 이하: 빨간색
        is_recording : bool
            녹화 중 여부. True이면 STOP 버튼과 REC 인디케이터를 표시한다.
        analysis_count : int
            시작 이후 누적된 생체역학 분석 횟수
        """
        # 짙은 회색 배경으로 채워 카메라 영상과 명확히 구분한다.
        bar[:] = (40, 40, 40)
        y = 28

        # FPS
        # 녹색으로 표시하여 시스템이 정상 작동 중임을 직관적으로 나타낸다.
        cv2.putText(bar, f"FPS: {self._current_fps:.1f}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1, cv2.LINE_AA)

        # 카메라 수
        # 듀얼 카메라(2대 이상)가 연결된 경우 녹색, 그렇지 않으면 노란색으로 상태를 알린다.
        cam_color = (0, 255, 0) if num_cameras >= 2 else (0, 200, 255)
        cv2.putText(bar, f"Cam: {num_cameras}", (130, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, cam_color, 1, cv2.LINE_AA)

        # 감지율
        # 카메라 수만큼 반복하여 각 카메라의 포즈 감지율을 가로로 나열한다.
        x = 230
        for i, rate in enumerate(detection_rates):
            # 감지율 임계값에 따라 3단계 색상으로 직관적인 상태를 표현한다.
            # rate > 0.7 → 녹색(양호), rate > 0.3 → 노란색(주의), 이하 → 빨간색(불량)
            color = (0, 200, 0) if rate > 0.7 else (0, 200, 255) if rate > 0.3 else (0, 0, 200)
            cv2.putText(bar, f"Det{i + 1}: {rate:.0%}", (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            x += 120

        # 녹화 상태 표시 (깜빡이는 REC 인디케이터)
        # time.time()을 2Hz로 나누어 0.5초 주기로 on/off를 반복하는 깜빡임 효과를 구현한다.
        if is_recording:
            blink = int(time.time() * 2) % 2 == 0
            if blink:
                # 적색 원 인디케이터: 녹화 중임을 강조한다.
                cv2.circle(bar, (x + 10, y - 5), 6, (0, 0, 255), -1)
            cv2.putText(bar, "REC", (x + 22, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
            x += 70

        # 분석 횟수
        # 누적 분석 횟수를 표시하여 시스템이 데이터를 얼마나 처리했는지 가시화한다.
        cv2.putText(bar, f"Analysis: {analysis_count}", (x + 20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        # ── START / STOP 버튼 (우측 끝) ──
        btn_w, btn_h = 90, self._bar_h - 14
        btn_x = self._total_w - btn_w - 10
        btn_y = 7
        # 녹화 중이면 파란색(STOP), 아니면 녹색(START)으로 버튼 색상을 전환한다.
        btn_color = (0, 0, 180) if is_recording else (0, 140, 0)
        btn_text = "STOP" if is_recording else "START"
        # 버튼 배경 채우기 (filled rectangle)
        cv2.rectangle(bar, (btn_x, btn_y), (btn_x + btn_w, btn_y + btn_h), btn_color, -1)
        # 연한 회색 테두리로 버튼 영역을 명확히 표시한다.
        cv2.rectangle(bar, (btn_x, btn_y), (btn_x + btn_w, btn_y + btn_h), (200, 200, 200), 1)
        # 텍스트를 버튼 중앙에 정렬하기 위해 텍스트 크기를 먼저 측정한다.
        text_size = cv2.getTextSize(btn_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        text_x = btn_x + (btn_w - text_size[0]) // 2
        text_y = btn_y + (btn_h + text_size[1]) // 2
        cv2.putText(bar, btn_text, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        # 캔버스 절대 좌표로 버튼 영역 저장 (마우스 히트 테스트용)
        # bar는 canvas[cam_h:] 슬라이스이므로, y좌표에 cam_h를 더해 절대 좌표로 변환한다.
        self._btn_bounds = (btn_x, self._cam_h + btn_y,
                            btn_x + btn_w, self._cam_h + btn_y + btn_h)

    def render(self,
               frames: List[Optional[np.ndarray]],
               annotated_frames: List[Optional[np.ndarray]],
               fused_angles: Optional[Dict[str, float]],
               confidence: Optional[Dict[str, float]],
               analysis_result: Optional[Dict],
               num_cameras: int = 1,
               detection_rates: Optional[List[float]] = None,
               is_recording: bool = False,
               analysis_count: int = 0,
               ) -> np.ndarray:
        """
        전체 HUD 화면을 렌더링합니다.

        한 프레임에 해당하는 전체 캔버스를 생성하고, 카메라 영상, 사이드 패널,
        하단 상태 바를 순서대로 합성하여 반환합니다.

        처리 흐름:
            1. FPS 카운터를 업데이트한다.
            2. detection_rates 기본값을 설정한다.
            3. 검은 배경의 빈 캔버스를 생성한다.
            4. 각 카메라 슬롯에 annotated_frame → frame → 빈 화면 우선순위로 배치한다.
               필요하면 cam_w × cam_h로 리사이즈한다.
            5. 카메라 라벨("Cam 1", "Cam 2")을 좌상단에 오버레이한다.
            6. 우측에 사이드 패널을 합성한다 (_draw_side_panel).
            7. 하단에 상태 바를 합성한다 (_draw_bottom_bar).
            8. 완성된 캔버스를 반환한다.

        Parameters
        ----------
        frames : List[Optional[np.ndarray]]
            원본 카메라 프레임 리스트. 스켈레톤이 없는 순수 원본 영상.
        annotated_frames : List[Optional[np.ndarray]]
            스켈레톤이 그려진 프레임 리스트. 이 값이 있으면 우선 사용된다.
        fused_angles : Dict[str, float] or None
            퓨전된 관절 각도. 두 카메라의 관절 각도를 신뢰도 가중 평균으로 합산한 값.
        confidence : Dict[str, float] or None
            관절별 신뢰도 점수 (0.0~1.0).
        analysis_result : Dict or None
            생체역학 분석 결과 딕셔너리.
        num_cameras : int, optional
            현재 활성 카메라 수 (기본값 1)
        detection_rates : List[float] or None, optional
            각 카메라의 포즈 감지율 (기본값 None → 모든 카메라 0.0)
        is_recording : bool, optional
            녹화 중 여부 (기본값 False)
        analysis_count : int, optional
            누적 분석 횟수 (기본값 0)

        Returns
        -------
        np.ndarray
            shape=(total_h, total_w, 3), dtype=uint8 인 BGR 이미지.
            show()에 그대로 전달하거나 파일로 저장할 수 있다.
        """
        self._update_fps()

        # detection_rates가 주어지지 않으면 카메라 수만큼 0.0으로 채운다.
        if detection_rates is None:
            detection_rates = [0.0] * num_cameras

        # 전체 캔버스 생성 (검은색 배경)
        # dtype=uint8로 OpenCV 이미지 표준 포맷을 사용한다.
        canvas = np.zeros((self._total_h, self._total_w, 3), dtype=np.uint8)

        # === 카메라 영상 배치 ===
        for i in range(2 if self._is_dual else 1):
            # 각 카메라 슬롯의 x 시작 좌표: 카메라 인덱스 × 카메라 폭
            x_offset = i * self._cam_w
            # annotated_frame 우선, 없으면 원본, 없으면 빈 화면
            # 우선순위: annotated_frame > raw frame > None(빈 화면)
            frame = None
            if i < len(annotated_frames) and annotated_frames[i] is not None:
                frame = annotated_frames[i]
            elif i < len(frames) and frames[i] is not None:
                frame = frames[i]

            if frame is not None:
                # 크기 맞추기
                # 카메라 해상도와 실제 프레임 크기가 다를 수 있어 강제로 리사이즈한다.
                if frame.shape[:2] != (self._cam_h, self._cam_w):
                    frame = cv2.resize(frame, (self._cam_w, self._cam_h))
                canvas[0:self._cam_h, x_offset:x_offset + self._cam_w] = frame
            else:
                # 빈 화면에 카메라 번호 표시
                # 신호가 없음을 빨간색 텍스트로 알린다.
                cv2.putText(canvas, f"Camera {i + 1}: No Signal",
                            (x_offset + 150, self._cam_h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 200), 2, cv2.LINE_AA)

            # 카메라 라벨 오버레이
            # Cam 1은 녹색(주 카메라), Cam 2는 청색 계열로 구분한다.
            label_color = (0, 255, 0) if i == 0 else (255, 100, 0)
            cv2.putText(canvas, f"Cam {i + 1}", (x_offset + 10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, label_color, 2, cv2.LINE_AA)

        # === 사이드 패널 ===
        # 카메라 영역 바로 오른쪽에 패널 시작점을 계산한다.
        panel_x = self._cam_w * (2 if self._is_dual else 1)
        # canvas의 뷰(슬라이스)를 전달하므로, _draw_side_panel 내부의 수정이 canvas에 반영된다.
        panel = canvas[0:self._cam_h, panel_x:panel_x + self._panel_w]
        self._draw_side_panel(panel, fused_angles, confidence, analysis_result)

        # === 하단 상태 바 ===
        # canvas의 하단 bar_h 행을 슬라이스로 전달한다.
        bar = canvas[self._cam_h:self._cam_h + self._bar_h, 0:self._total_w]
        self._draw_bottom_bar(bar, num_cameras, detection_rates,
                              is_recording, analysis_count)

        return canvas

    def setup_mouse_callback(self):
        """
        OpenCV 창에 마우스 콜백을 등록합니다.

        cv2.imshow()로 창이 생성된 이후에 호출해야 합니다.
        창 이름은 config.WINDOW_NAME을 사용합니다.
        """
        cv2.setMouseCallback(WINDOW_NAME, self._mouse_callback)

    def _mouse_callback(self, event, x, y, flags, param):
        """
        마우스 이벤트를 처리하여 START/STOP 버튼 클릭을 감지합니다.

        처리 흐름:
            1. 이벤트가 좌클릭(LBUTTONDOWN)인지 확인한다.
            2. _btn_bounds가 설정되어 있으면 히트 테스트를 수행한다.
            3. 클릭 좌표가 버튼 영역 안에 있으면 _btn_clicked 플래그를 True로 설정한다.

        Parameters
        ----------
        event : int
            OpenCV 마우스 이벤트 코드 (예: cv2.EVENT_LBUTTONDOWN)
        x : int
            마우스 커서의 캔버스 내 x 좌표
        y : int
            마우스 커서의 캔버스 내 y 좌표
        flags : int
            마우스 이벤트 플래그 (사용하지 않음)
        param : object
            콜백 파라미터 (사용하지 않음)
        """
        # 좌클릭 이벤트이고 버튼 영역이 이미 계산된 경우에만 처리한다.
        # 버튼이 아직 렌더링되지 않았으면 _btn_bounds가 None이므로 무시한다.
        if event == cv2.EVENT_LBUTTONDOWN and self._btn_bounds is not None:
            x1, y1, x2, y2 = self._btn_bounds
            # 포인트-인-렉탱글 히트 테스트: 클릭 좌표가 버튼 사각형 내부인지 확인
            if x1 <= x <= x2 and y1 <= y <= y2:
                self._btn_clicked = True

    def pop_btn_click(self) -> bool:
        """
        버튼 클릭 이벤트를 소비(consume)합니다.

        클릭이 발생했을 때 True를 반환하고 플래그를 즉시 초기화하여,
        동일한 클릭이 중복으로 처리되지 않도록 보장합니다.

        Returns
        -------
        bool
            버튼이 클릭되었으면 True (한 번만 반환), 아니면 False
        """
        # 클릭 플래그를 읽고 즉시 False로 초기화하여 이벤트를 단 한 번만 처리한다.
        if self._btn_clicked:
            self._btn_clicked = False
            return True
        return False

    def show(self, canvas: np.ndarray) -> int:
        """
        렌더링된 캔버스를 화면에 표시하고 키 입력을 반환합니다.

        처리 흐름:
            1. cv2.imshow()로 WINDOW_NAME 창에 canvas를 표시한다.
            2. cv2.waitKey(1)로 1ms 대기하며 키 이벤트를 처리한다.
            3. 눌린 키 코드를 반환한다.

        Parameters
        ----------
        canvas : np.ndarray
            render()의 반환값 (전체 HUD 이미지)

        Returns
        -------
        int
            눌린 키의 아스키 코드. 키 입력이 없으면 -1.
            예: ord('q') == 113 이면 q 키 입력
        """
        cv2.imshow(WINDOW_NAME, canvas)
        # waitKey(1): 1ms 대기. 0을 전달하면 키 입력 전까지 블로킹되므로 1을 사용한다.
        return cv2.waitKey(1)

    @property
    def canvas_size(self) -> tuple:
        """
        렌더링 캔버스 크기를 (width, height) 튜플로 반환합니다.

        Returns
        -------
        tuple
            (total_w, total_h) 형태의 캔버스 해상도
        """
        return (self._total_w, self._total_h)

    def destroy(self):
        """
        OpenCV 창을 모두 닫습니다.

        프로그램 종료 시 호출하여 창 리소스를 해제합니다.
        cv2.destroyAllWindows()는 생성된 모든 OpenCV 창을 닫는다.
        """
        cv2.destroyAllWindows()
