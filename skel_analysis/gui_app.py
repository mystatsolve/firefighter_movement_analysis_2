"""
gui_app.py - PyQt6 기반 소방관 포즈 분석 시스템 GUI
====================================================

[전체 시스템에서의 역할]
    이 파일은 소방관 포즈 분석 시스템의 최상위 그래픽 사용자 인터페이스(GUI)를 담당한다.
    백엔드 분석 로직(worker_thread.py의 AnalysisWorker)을 실시간으로 구동하며,
    OAK-D 깊이 카메라로부터 영상 프레임을 받아 화면에 표시하고,
    골격 분석 결과(관절 각도, 위험도, 근육 스트레스)를 패널에 업데이트한다.

[주요 클래스 목록]
    - RiskBar       : 0~4점 위험 점수를 색상 게이지로 시각화하는 커스텀 QWidget
    - VideoLabel    : 종횡비를 유지하며 numpy BGR 프레임을 실시간 표시하는 커스텀 QLabel
    - MainWindow    : 전체 GUI 메인 윈도우 (왼쪽 파라미터 패널 / 중앙 영상 / 오른쪽 분석 결과)

[주요 함수 목록]
    - _apply_dark_palette(app) : QApplication 전체에 Catppuccin Mocha 다크 팔레트 적용
    - _connect_worker(window)  : 워커 교체 시 시그널 재연결을 위한 보조 함수 (현재 pass)
    - main()                   : QApplication 생성, 창 초기화, 시그널 패치, 이벤트 루프 실행

[입력]
    - OAK-D 카메라 (depthai 라이브러리를 통해 AnalysisWorker 내부에서 접근)
    - 사용자 GUI 입력: 체중(kg), 외부 하중(kg), 작업 유형, 카메라 모드

[출력]
    - 실시간 영상 스트림 (가운데 패널)
    - 관절 각도, 전체 위험도, 부위별 위험도, 근육 스트레스 Top 3 (오른쪽 패널)
    - output/ 디렉토리에 녹화 영상 및 스냅샷 저장

실행:
    python gui_app.py

의존성:
    pip install PyQt6 opencv-python numpy
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import (Qt, QTimer, pyqtSignal, QSize)
from PyQt6.QtGui import (QFont, QImage, QPainter, QColor, QBrush, QPixmap,
                          QPen, QIcon)
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QGridLayout, QLabel, QPushButton, QDoubleSpinBox, QComboBox,
    QRadioButton, QButtonGroup, QGroupBox, QFrame, QStatusBar,
    QMessageBox, QListWidget, QListWidgetItem, QSplitter, QScrollArea,
    QSizePolicy, QSpacerItem,
)

from worker_thread import AnalysisWorker, test_cameras

# 분석 결과 파일(녹화, 스냅샷 등)이 저장되는 기본 출력 디렉토리
OUTPUT_DIR = Path("output")

# ─────────────────────────────────────────────────────────────────────────── #
# 다크 테마 스타일시트 (Catppuccin Mocha 팔레트 기반)
# Catppuccin Mocha는 어두운 배경(#1e1e2e)과 파스텔 계열 강조색을 사용하는
# 인기 있는 UI 색상 팔레트로, 장시간 모니터링 환경에서 눈의 피로를 줄여준다.
# ─────────────────────────────────────────────────────────────────────────── #
DARK_STYLE = """
/* ── base ── */
QMainWindow, QDialog { background-color: #1e1e2e; }
QWidget { background-color: #1e1e2e; color: #cdd6f4;
          font-family: 'Segoe UI', 'SF Pro Display', 'Noto Sans', sans-serif;
          font-size: 13px; }

/* ── group box ── */
QGroupBox {
    background-color: #181825;
    border: 1px solid #313244;
    border-radius: 8px;
    margin-top: 18px;
    padding: 8px 6px 6px 6px;
    font-weight: bold; font-size: 11px; color: #89b4fa;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px; padding: 0 6px;
}

/* ── labels ── */
QLabel { color: #cdd6f4; background: transparent; }
QLabel#val  { color: #89dceb; font-weight: bold; font-size: 14px; }
QLabel#dim  { color: #585b70; font-size: 11px; }
QLabel#head { color: #a6adc8; font-size: 11px; }

/* ── inputs ── */
QDoubleSpinBox, QSpinBox, QComboBox {
    background-color: #313244; color: #cdd6f4;
    border: 1px solid #45475a; border-radius: 5px;
    padding: 3px 8px; min-height: 28px;
    selection-background-color: #45475a;
}
QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus { border-color: #89b4fa; }
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button,
QSpinBox::up-button,       QSpinBox::down-button {
    background-color: #45475a; border: none; width: 18px; border-radius: 3px;
}
QComboBox::drop-down { border: none; width: 24px; }
QComboBox QAbstractItemView {
    background-color: #313244; color: #cdd6f4;
    border: 1px solid #45475a; selection-background-color: #585b70; outline: 0;
}

/* ── radio ── */
QRadioButton { color: #cdd6f4; spacing: 7px; }
QRadioButton::indicator { width: 15px; height: 15px; }
QRadioButton::indicator:unchecked {
    border: 2px solid #45475a; border-radius: 7px; background: #313244; }
QRadioButton::indicator:checked {
    border: 2px solid #89b4fa; border-radius: 7px; background: #89b4fa; }

/* ── buttons ── */
QPushButton {
    background-color: #313244; color: #cdd6f4;
    border: 1px solid #45475a; border-radius: 6px;
    padding: 5px 14px; min-height: 32px; font-weight: 500;
}
QPushButton:hover  { background-color: #45475a; border-color: #89b4fa; }
QPushButton:pressed { background-color: #585b70; }
QPushButton:disabled { color: #585b70; border-color: #313244; background: #1e1e2e; }

QPushButton#btn_start {
    background-color: #a6e3a1; color: #1e1e2e;
    font-weight: bold; border: none; font-size: 14px; min-width: 80px; }
QPushButton#btn_start:hover  { background-color: #b7f0b2; }
QPushButton#btn_start:disabled { background-color: #45475a; color: #585b70; }

QPushButton#btn_stop {
    background-color: #f38ba8; color: #1e1e2e;
    font-weight: bold; border: none; font-size: 14px; min-width: 80px; }
QPushButton#btn_stop:hover  { background-color: #ff9fbb; }
QPushButton#btn_stop:disabled { background-color: #45475a; color: #585b70; }

QPushButton#btn_rec_off {
    background-color: #313244; color: #f38ba8;
    border: 2px solid #f38ba8; font-weight: bold; }
QPushButton#btn_rec_off:hover { background-color: #3d2633; }

QPushButton#btn_rec_on {
    background-color: #f38ba8; color: #1e1e2e;
    border: 2px solid #f38ba8; font-weight: bold; }
QPushButton#btn_rec_on:hover { background-color: #ff9fbb; }

QPushButton#btn_connect {
    background-color: #313244; color: #a6e3a1;
    border: 1px solid #a6e3a1; }
QPushButton#btn_connect:hover { background-color: #1d3028; }

/* ── file list ── */
QListWidget {
    background-color: #11111b; color: #a6adc8;
    border: 1px solid #313244; border-radius: 4px;
    font-size: 11px; outline: 0;
}
QListWidget::item { padding: 3px 8px; }
QListWidget::item:hover    { background: #313244; }
QListWidget::item:selected { background: #45475a; color: #cdd6f4; }

/* ── status bar ── */
QStatusBar {
    background-color: #11111b; color: #a6adc8;
    font-size: 11px; border-top: 1px solid #313244;
}
QStatusBar::item { border: none; }

/* ── scroll ── */
QScrollBar:vertical { background: #181825; width: 7px; border-radius: 3px; }
QScrollBar::handle:vertical { background: #45475a; border-radius: 3px; min-height: 20px; }
QScrollBar::handle:vertical:hover { background: #585b70; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }

/* ── splitter ── */
QSplitter::handle { background: #313244; }
QSplitter::handle:horizontal { width: 2px; }

/* ── separator line ── */
QFrame[frameShape="4"] { background: #313244; max-height: 1px; border: none; }
QFrame[frameShape="5"] { background: #313244; max-width:  1px; border: none; }
"""

# ─────────────────────────────────────────────────────────────────────────── #
# 커스텀 위젯: 위험도 게이지 바
# 각 위험 단계(Normal/Low/Medium/High/Critical)에 대응하는 색상을 정의한다.
# Catppuccin Mocha 팔레트의 그린→옐로우→오렌지→레드 계열을 사용하여
# 직관적으로 위험 수준을 인지할 수 있도록 한다.
# ─────────────────────────────────────────────────────────────────────────── #
RISK_COLORS = {
    "Normal":   "#a6e3a1",  # 초록색: 정상 범위
    "Low":      "#a6e3a1",  # 초록색: 낮은 위험
    "Medium":   "#f9e2af",  # 노란색: 중간 위험 → 주의 필요
    "High":     "#fab387",  # 주황색: 높은 위험 → 즉각 주의 필요
    "Critical": "#f38ba8",  # 빨간색: 위험 → 즉시 작업 중단 권고
}


class RiskBar(QWidget):
    """
    위험 점수(0~4)를 기반으로 색상이 변하는 수평 게이지 바 위젯.

    Attributes:
        _level (str): 현재 위험 단계 문자열 ("Normal", "Low", "Medium", "High", "Critical")
        _score (float): 현재 위험 점수 (0.0 ~ 4.0 범위로 클리핑됨)

    사용 예시:
        bar = RiskBar(parent=self)
        bar.set_risk("High", 3.2)   # 위험 단계와 점수를 동시에 업데이트
    """

    def __init__(self, parent=None):
        """
        RiskBar 위젯 초기화.

        Parameters:
            parent (QWidget, optional): 부모 위젯. 기본값은 None.

        처리 흐름:
            1. QWidget 기본 초기화 수행
            2. 위험 단계를 "Normal", 점수를 0.0으로 초기화
            3. 위젯 높이를 12픽셀로 고정 (게이지 바 형태 유지)
        """
        super().__init__(parent)
        self._level = "Normal"
        self._score = 0.0
        # 게이지 바는 얇은 수평 막대 형태를 유지하도록 높이를 고정한다
        self.setFixedHeight(12)

    def set_risk(self, level: str, score: float):
        """
        위험 단계와 점수를 업데이트하고 위젯을 다시 그린다.

        Parameters:
            level (str): 위험 단계 문자열 ("Normal", "Low", "Medium", "High", "Critical")
            score (float): 위험 점수 (0.0 ~ 4.0; 범위 밖의 값은 자동 클리핑)

        처리 흐름:
            1. 위험 단계 문자열 저장
            2. 점수를 0.0~4.0 범위로 클리핑하여 저장
            3. update() 호출로 paintEvent 트리거
        """
        self._level = level
        # score가 0 미만이면 0, 4 초과이면 4로 강제 클리핑하여 게이지가 범위를 벗어나지 않도록 한다
        self._score = max(0.0, min(4.0, score))
        self.update()

    def paintEvent(self, _):
        """
        QPainter를 이용해 게이지 바를 직접 그리는 이벤트 핸들러.

        처리 흐름:
            1. QPainter 초기화 및 안티앨리어싱 활성화
            2. 위젯 전체 크기로 배경(어두운 회색 둥근 사각형) 그리기
            3. 위험 점수 비율에 따라 채워진 색상 막대 그리기
                # fill = w * score / 4.0
                # → score가 4.0일 때 막대가 전체 너비를 가득 채움
                # → score가 0.0일 때 막대가 표시되지 않음
            4. QPainter 종료
        """
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        # 반지름을 높이의 절반으로 설정하여 완전한 둥근 모서리(pill 형태)를 만든다
        r = h // 2
        # background: 배경을 어두운 회색 둥근 사각형으로 채워 게이지 트랙을 표현
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(QColor("#313244")))
        p.drawRoundedRect(0, 0, w, h, r, r)
        # fill: 점수에 비례하여 채워지는 색상 막대
        # fill = w * (score / 4.0) → score 4.0이면 전체 너비를 차지
        fill = int(w * self._score / 4.0)
        # 픽셀 수가 2 이하이면 시각적으로 너무 작아 그리지 않는다
        if fill > 2:
            p.setBrush(QBrush(QColor(RISK_COLORS.get(self._level, "#89b4fa"))))
            p.drawRoundedRect(0, 0, fill, h, r, r)
        p.end()


# ─────────────────────────────────────────────────────────────────────────── #
# 커스텀 위젯: 비디오 레이블
# ─────────────────────────────────────────────────────────────────────────── #
class VideoLabel(QLabel):
    """
    종횡비를 유지하며 numpy BGR 프레임을 실시간으로 표시하는 커스텀 QLabel 위젯.

    카메라 연결 전에는 "카메라 연결 대기 중…" 플레이스홀더 이미지를 표시하며,
    프레임이 수신되면 BGR → RGB 변환 후 QPixmap으로 변환하여 표시한다.

    Attributes:
        없음 (QLabel 기본 속성 외 추가 인스턴스 변수 없음)

    사용 예시:
        video = VideoLabel(parent=self)
        video.update_frame(bgr_frame)   # numpy ndarray (H, W, 3) BGR 형식
    """

    def __init__(self, parent=None):
        """
        VideoLabel 초기화.

        Parameters:
            parent (QWidget, optional): 부모 위젯. 기본값은 None.

        처리 흐름:
            1. QLabel 기본 초기화
            2. 중앙 정렬, 다크 배경 스타일 적용
            3. 최소 크기 640×200으로 설정
            4. 플레이스홀더 이미지 표시
        """
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background-color: #11111b; border-radius: 6px;")
        # 최소 크기를 지정하여 레이아웃이 축소되어도 영상 영역이 확보되도록 한다
        self.setMinimumSize(640, 200)
        self._placeholder()

    def _placeholder(self):
        """
        카메라 연결 전 표시되는 초기 플레이스홀더 이미지를 생성하고 설정한다.

        처리 흐름:
            1. 640×360 크기의 빈 픽스맵 생성 후 다크 배경색으로 채우기
            2. QPainter로 안내 텍스트 중앙에 그리기
            3. 생성된 픽스맵을 레이블에 적용
        """
        # 16:9 비율(640×360)로 플레이스홀더를 만들어 실제 영상과 레이아웃이 유사하게 보이도록 한다
        pix = QPixmap(640, 360)
        pix.fill(QColor("#11111b"))
        p = QPainter(pix)
        p.setPen(QPen(QColor("#45475a"), 2))
        p.setFont(QFont("Segoe UI", 14))
        p.drawText(pix.rect(), Qt.AlignmentFlag.AlignCenter,
                   "카메라 연결 대기 중…")
        p.end()
        self.setPixmap(pix)

    def update_frame(self, bgr: np.ndarray):
        """
        numpy BGR 배열을 받아 QPixmap으로 변환 후 현재 위젯 크기에 맞게 스케일링하여 표시한다.

        Parameters:
            bgr (np.ndarray): OpenCV 형식의 BGR 이미지 배열 (shape: H × W × 3, dtype: uint8)

        처리 흐름:
            1. 배열에서 높이(h), 너비(w) 추출
            2. BGR → RGB 색상 공간 변환 (Qt는 RGB 형식을 사용)
            3. numpy 배열 → QImage 변환 (stride = w * 3 바이트)
            4. QImage → QPixmap 변환
            5. 위젯 현재 크기에 맞춰 종횡비 유지 스무스 스케일링
            6. 스케일된 픽스맵을 레이블에 표시
        """
        h, w = bgr.shape[:2]
        # OpenCV는 BGR 순서를 사용하지만 Qt(QImage)는 RGB 순서를 기대하므로 반드시 변환해야 한다
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # w * 3: 한 행의 바이트 수(stride). RGB 각 채널이 1바이트이므로 너비 × 3
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qimg)
        # KeepAspectRatio: 가로세로 비율을 유지하며 위젯에 맞게 축소/확대
        # SmoothTransformation: 보간법을 사용해 스케일링 품질을 높임
        scaled = pix.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)


# ─────────────────────────────────────────────────────────────────────────── #
# 메인 윈도우
# ─────────────────────────────────────────────────────────────────────────── #
class MainWindow(QMainWindow):
    """
    소방관 포즈 분석 시스템의 메인 애플리케이션 윈도우.

    3단 스플리터 레이아웃으로 구성된다:
        - 왼쪽 패널: 분석 파라미터 입력 (체중, 외부 하중, 작업 유형, 카메라 모드)
        - 가운데 패널: 실시간 카메라 영상 표시
        - 오른쪽 패널: 분석 결과 (관절 각도, 전체 위험도, 부위별 위험도, 근육 스트레스)

    하단에는 시작/정지/녹화/스냅샷/폴더 버튼 바와 저장 파일 목록이 위치한다.

    Attributes:
        _worker (AnalysisWorker | None): 백그라운드 분석 워커 스레드. 실행 중이 아니면 None.
        _is_recording (bool): 현재 녹화 중 여부 플래그.
        _last_data (dict): 마지막으로 수신된 분석 결과 딕셔너리.
        _timer (QTimer): 33ms 간격으로 워커 큐를 드레인하는 타이머 (≈ 30 fps).
        _file_timer (QTimer): 5초 간격으로 저장 파일 목록을 갱신하는 타이머.
        _blink_timer (QTimer): 600ms 간격으로 녹화 표시 점(●)을 깜박이는 타이머.

    사용 예시:
        app = QApplication(sys.argv)
        win = MainWindow()
        win.show()
        app.exec()
    """

    def __init__(self):
        """
        MainWindow 초기화.

        처리 흐름:
            1. QMainWindow 기본 초기화 및 창 제목/크기 설정
            2. 내부 상태 변수 초기화 (_worker, _is_recording, _last_data)
            3. UI 위젯 구성 (_build_ui)
            4. 다크 스타일시트 적용 (_apply_style)
            5. 버튼 상태를 "미실행" 상태로 초기화 (_update_buttons)
            6. 저장 파일 목록 초기 로드 (_refresh_files)
            7. 큐 드레인 타이머(33ms) 및 파일 목록 갱신 타이머(5s) 설정 및 시작
        """
        super().__init__()
        self.setWindowTitle("Firefighter Pose Analysis System")
        # 최소 크기를 지정하여 패널들이 겹치지 않는 최소한의 공간을 보장한다
        self.setMinimumSize(1280, 780)
        self.resize(1440, 860)

        # 분석 워커 스레드: 실행 전에는 None으로 유지
        self._worker: AnalysisWorker | None = None
        # 녹화 상태 플래그: 버튼 UI 상태와 동기화됨
        self._is_recording = False
        # 마지막으로 받은 분석 데이터 캐시 (UI 갱신 등에 활용 가능)
        self._last_data: dict = {}

        self._build_ui()
        self._apply_style()
        self._update_buttons(running=False)
        self._refresh_files()

        # 큐 드레인 타이머 (33 ms ≈ 30 fps)
        # 워커 스레드가 큐에 쌓아둔 프레임/데이터를 주기적으로 메인 스레드에서 처리한다
        # 33ms 간격은 약 30fps에 해당하며, 영상이 부드럽게 보이도록 충분한 주기다
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._drain_queues)

        # 파일 목록 갱신 타이머 (5 s)
        # 녹화나 스냅샷으로 새 파일이 생성될 수 있으므로 5초마다 목록을 갱신한다
        self._file_timer = QTimer(self)
        self._file_timer.setInterval(5000)
        self._file_timer.timeout.connect(self._refresh_files)
        self._file_timer.start()

    # ================================================================ #
    # UI 구성
    # ================================================================ #
    def _build_ui(self):
        """
        메인 윈도우의 전체 UI 레이아웃을 구성한다.

        처리 흐름:
            1. 중앙 위젯 및 루트 수직 레이아웃 생성 (여백 없음)
            2. 하단 상태바 설정 (QStatusBar에 영구 레이블 추가)
            3. 수평 스플리터(왼쪽|가운데|오른쪽) 구성 및 초기 크기 비율 설정
            4. 하단 버튼 바 추가
            5. 최하단 저장 파일 목록 패널 추가
        """
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        # 루트 레이아웃의 여백을 0으로 설정하여 창 테두리까지 꽉 차도록 한다
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── 상단: 상태바 ──
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        # 상태바 오른쪽에 영구 레이블을 추가하여 실시간 분석 정보를 항상 표시한다
        self._lbl_status = QLabel("준비")
        self._status_bar.addPermanentWidget(self._lbl_status)

        # ── 중앙 스플리터 (왼쪽|가운데|오른쪽) ──
        # QSplitter를 사용하면 사용자가 마우스로 패널 크기를 직접 조절할 수 있다
        splitter = QSplitter(Qt.Orientation.Horizontal)
        # 패널이 완전히 접히는 것을 방지하여 항상 최소한의 영역을 유지한다
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_left_panel())
        splitter.addWidget(self._build_center_panel())
        splitter.addWidget(self._build_right_panel())
        # 초기 비율: 왼쪽 220px, 가운데 900px, 오른쪽 300px
        splitter.setSizes([220, 900, 300])
        root.addWidget(splitter, 1)

        # ── 하단: 버튼 바 ──
        root.addWidget(self._build_bottom_bar())

        # ── 최하단: 저장 파일 목록 ──
        root.addWidget(self._build_file_list())

    # ──────────────────────── 왼쪽 패널 ──────────────────────────────
    def _build_left_panel(self) -> QWidget:
        """
        분석 파라미터 입력 및 카메라 설정을 담당하는 왼쪽 패널 위젯을 생성한다.

        Returns:
            QWidget: 체중/외부하중/작업유형 스핀박스, 카메라 모드 라디오 버튼,
                     카메라 연결 확인 버튼을 포함하는 패널 위젯

        처리 흐름:
            1. 고정 너비 220px 위젯 생성
            2. "분석 파라미터" 그룹박스에 체중, 외부 하중, 작업 유형 입력 위젯 배치
            3. "카메라 모드" 그룹박스에 듀얼/단일 라디오 버튼 배치
            4. 카메라 연결 확인 버튼 추가
            5. 하단 여백(stretch) 추가로 위젯들을 상단에 정렬
        """
        w = QWidget()
        # 왼쪽 패널은 너비를 고정하여 영상 영역이 최대한 넓게 유지되도록 한다
        w.setFixedWidth(220)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 6, 10)
        lay.setSpacing(10)

        # 매개변수 그룹
        grp = QGroupBox("분석 파라미터")
        g = QGridLayout(grp)
        g.setSpacing(8)

        g.addWidget(QLabel("체중 (kg)"), 0, 0)
        self._spin_mass = QDoubleSpinBox()
        # 체중 범위: 30~200kg (실제 성인 소방관의 체중 범위를 포괄)
        self._spin_mass.setRange(30, 200); self._spin_mass.setValue(75)
        self._spin_mass.setSingleStep(0.5); self._spin_mass.setDecimals(1)
        g.addWidget(self._spin_mass, 0, 1)

        g.addWidget(QLabel("외부 하중 (kg)"), 1, 0)
        self._spin_load = QDoubleSpinBox()
        # 외부 하중 범위: 0~100kg (장비, 호스, 피해자 등 다양한 상황 대응)
        self._spin_load.setRange(0, 100); self._spin_load.setValue(0)
        self._spin_load.setSingleStep(0.5); self._spin_load.setDecimals(1)
        g.addWidget(self._spin_load, 1, 1)

        g.addWidget(QLabel("작업 유형"), 2, 0)
        self._combo_task = QComboBox()
        # 소방 현장에서 자주 발생하는 작업 유형을 정의
        # none: 일반 이동, lift: 들어올리기, pull: 당기기, carry: 운반, push: 밀기
        self._combo_task.addItems(["none", "lift", "pull", "carry", "push"])
        g.addWidget(self._combo_task, 2, 1)

        lay.addWidget(grp)

        # 카메라 모드 그룹
        grp2 = QGroupBox("카메라 모드")
        g2 = QVBoxLayout(grp2)
        self._radio_dual   = QRadioButton("듀얼 (OAK-D × 2)")
        self._radio_single = QRadioButton("단일 (OAK-D × 1)")
        # 기본값은 듀얼 모드: 두 대의 카메라로 더 정밀한 3D 포즈 추정이 가능
        self._radio_dual.setChecked(True)
        # QButtonGroup으로 묶어 하나만 선택되도록 상호 배타적 동작을 보장한다
        bg = QButtonGroup(self)
        bg.addButton(self._radio_dual)
        bg.addButton(self._radio_single)
        g2.addWidget(self._radio_dual)
        g2.addWidget(self._radio_single)
        lay.addWidget(grp2)

        # 연결 확인 버튼
        self._btn_connect = QPushButton("🔌  카메라 연결 확인")
        self._btn_connect.setObjectName("btn_connect")
        self._btn_connect.clicked.connect(self._check_cameras)
        lay.addWidget(self._btn_connect)

        # 입력 위젯들을 상단에 붙이고 남은 공간을 여백으로 채운다
        lay.addStretch()
        return w

    # ──────────────────────── 가운데 패널 ────────────────────────────
    def _build_center_panel(self) -> QWidget:
        """
        실시간 카메라 영상을 표시하는 가운데 패널 위젯을 생성한다.

        Returns:
            QWidget: VideoLabel(실시간 영상 표시 위젯)을 포함하는 패널 위젯

        처리 흐름:
            1. 가변 크기 위젯 생성
            2. "실시간 영상" 헤더 레이블 추가
            3. VideoLabel을 Expanding 정책으로 추가하여 공간을 최대한 차지하도록 설정
        """
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 10, 4, 6)
        lay.setSpacing(6)

        # 헤더 레이블은 "head" objectName으로 스타일이 적용됨 (작고 흐린 글씨)
        lbl = QLabel("실시간 영상")
        lbl.setObjectName("head")
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(lbl)

        self._video = VideoLabel()
        # Expanding 정책: 가능한 모든 수직/수평 공간을 차지하여 영상이 크게 표시됨
        self._video.setSizePolicy(QSizePolicy.Policy.Expanding,
                                  QSizePolicy.Policy.Expanding)
        # stretch factor 1로 영상이 나머지 패널보다 더 많은 공간을 차지하도록 한다
        lay.addWidget(self._video, 1)
        return w

    # ──────────────────────── 오른쪽 패널 ───────────────────────────
    def _build_right_panel(self) -> QWidget:
        """
        분석 결과(관절 각도, 위험도, 근육 스트레스)를 표시하는 오른쪽 패널 위젯을 생성한다.

        Returns:
            QWidget: QScrollArea로 감싸진 300px 고정 너비 패널.
                     관절 각도 6개, 전체 위험도 게이지, 부위별 위험도 8개,
                     근육 스트레스 Top 3를 포함한다.

        처리 흐름:
            1. 300px 고정 너비의 외부 컨테이너와 QScrollArea 생성
            2. "Joint Angles" 그룹박스: 6개 관절 각도 행 생성 및 _angle_rows 딕셔너리 초기화
            3. "Overall Risk" 그룹박스: 전체 위험도 레이블 및 RiskBar 초기화
            4. "Body Region Risks" 그룹박스: 8개 신체 부위별 레이블+RiskBar 초기화
            5. "Muscle Stress" 그룹박스: Top 3 근육 스트레스 행 초기화
            6. stretch 추가 후 외부 컨테이너 반환
        """
        w = QWidget()
        w.setFixedWidth(300)
        # QScrollArea로 감싸서 내용이 많아도 스크롤로 접근 가능하게 한다
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        # 수평 스크롤바는 비활성화하여 레이아웃이 수직으로만 확장되도록 한다
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(w)

        outer = QWidget()
        outer.setFixedWidth(300)
        ol = QVBoxLayout(outer)
        ol.setContentsMargins(6, 10, 10, 10)
        ol.setSpacing(10)
        ol.addWidget(scroll)

        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(10)

        # ── 관절 각도 ──
        grp_ang = QGroupBox("Joint Angles")
        ga = QGridLayout(grp_ang)
        ga.setSpacing(4)
        # _angle_rows: {관절명 → QLabel} 딕셔너리로 나중에 값만 업데이트할 수 있게 참조를 유지
        self._angle_rows: dict[str, QLabel] = {}
        joints = ["Knee", "Hip", "Trunk", "Shoulder", "Elbow", "Ankle"]
        for i, j in enumerate(joints):
            name_lbl = QLabel(j)
            name_lbl.setObjectName("head")  # 작고 흐린 글씨 스타일
            val_lbl = QLabel("—")
            val_lbl.setObjectName("val")    # 크고 강조된 청록색 글씨 스타일
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            ga.addWidget(name_lbl, i, 0)
            ga.addWidget(val_lbl, i, 1)
            # 단위 "°"는 별도 열에 배치하여 정렬을 깔끔하게 유지
            ga.addWidget(QLabel("°"), i, 2)
            self._angle_rows[j] = val_lbl
        lay.addWidget(grp_ang)

        # ── 종합 위험도 ──
        grp_risk = QGroupBox("Overall Risk")
        gr = QVBoxLayout(grp_risk)
        gr.setSpacing(4)
        self._lbl_overall = QLabel("—")
        self._lbl_overall.setObjectName("val")
        self._lbl_overall.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # 전체 위험도는 크고 굵은 글씨로 강조하여 가장 눈에 띄게 한다
        self._lbl_overall.setFont(QFont("Segoe UI", 18, QFont.Weight.Bold))
        self._bar_overall = RiskBar()
        gr.addWidget(self._lbl_overall)
        gr.addWidget(self._bar_overall)
        lay.addWidget(grp_risk)

        # ── 부위별 위험도 ──
        grp_body = QGroupBox("Body Region Risks")
        gb = QGridLayout(grp_body)
        gb.setSpacing(5)
        # _region_bars: {부위명 → (위험단계 레이블, RiskBar)} 딕셔너리
        self._region_bars: dict[str, tuple[QLabel, RiskBar]] = {}
        regions = ["Knee", "Knee/Thigh", "Hip", "Lumbar",
                   "Shoulder", "Shoulder/Back", "Elbow", "Ankle/Calf"]
        for i, r in enumerate(regions):
            lbl = QLabel(r)
            lbl.setObjectName("head")
            bar = RiskBar()
            lvl_lbl = QLabel("—")
            lvl_lbl.setObjectName("dim")  # 작고 흐린 글씨로 위험 단계 문자열 표시
            # 고정 너비로 레이아웃 정렬이 흔들리지 않도록 한다
            lvl_lbl.setFixedWidth(52)
            gb.addWidget(lbl,     i, 0)
            gb.addWidget(bar,     i, 1)
            gb.addWidget(lvl_lbl, i, 2)
            self._region_bars[r] = (lvl_lbl, bar)
        lay.addWidget(grp_body)

        # ── 근육 스트레스 Top 3 ──
        grp_mus = QGroupBox("Muscle Stress (Top 3)")
        gm = QGridLayout(grp_mus)
        gm.setSpacing(4)
        # _muscle_labels: [(근육명 레이블, 스트레스 값 레이블)] 리스트 (최대 3개)
        self._muscle_labels: list[tuple[QLabel, QLabel]] = []
        for i in range(3):
            n = QLabel("—"); n.setObjectName("head")
            v = QLabel("—"); v.setObjectName("val")
            v.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            gm.addWidget(n, i, 0)
            gm.addWidget(v, i, 1)
            # 단위 kPa를 별도 열에 배치하여 값과 단위를 시각적으로 분리
            gm.addWidget(QLabel("kPa"), i, 2)
            self._muscle_labels.append((n, v))
        lay.addWidget(grp_mus)

        # 위젯들을 상단에 모으고 남은 공간을 여백으로 채운다
        lay.addStretch()
        return outer

    # ──────────────────────── 하단 버튼 바 ──────────────────────────
    # ── 버튼 공통 인라인 스타일 (objectName 방식보다 신뢰도 높음) ──
    # objectName 기반 스타일은 플랫폼이나 스타일 엔진에 따라 무시될 수 있으므로
    # 인라인 setStyleSheet()를 사용하면 항상 적용되어 일관된 외관을 보장한다.
    _SS_BTN_BASE = (
        "QPushButton{border-radius:6px;padding:5px 16px;"
        "min-height:32px;min-width:80px;font-size:13px;font-weight:600;}"
    )
    # 시작 버튼: 초록 배경 → 긍정적 행동 유도
    _SS_START = _SS_BTN_BASE + (
        "QPushButton{background:#a6e3a1;color:#1e1e2e;border:none;}"
        "QPushButton:hover{background:#b8f0b2;}"
        "QPushButton:disabled{background:#45475a;color:#6c7086;border:none;}"
    )
    # 정지 버튼: 빨간 배경 → 주의를 요하는 행동임을 시각적으로 표현
    _SS_STOP = _SS_BTN_BASE + (
        "QPushButton{background:#f38ba8;color:#1e1e2e;border:none;}"
        "QPushButton:hover{background:#ff9fbb;}"
        "QPushButton:disabled{background:#45475a;color:#6c7086;border:none;}"
    )
    # 녹화 대기 버튼: 외곽선만 빨간색 → 녹화 중이 아님을 의미
    _SS_REC_OFF = _SS_BTN_BASE + (
        "QPushButton{background:#1e1e2e;color:#f38ba8;"
        "border:2px solid #f38ba8;}"
        "QPushButton:hover{background:#2d1f27;}"
        "QPushButton:disabled{color:#585b70;border-color:#45475a;background:#1e1e2e;}"
    )
    # 녹화 중 버튼: 빨간 채워진 배경 → 현재 녹화 중임을 강조
    _SS_REC_ON = _SS_BTN_BASE + (
        "QPushButton{background:#f38ba8;color:#1e1e2e;border:2px solid #f38ba8;}"
        "QPushButton:hover{background:#ff9fbb;}"
    )
    # 일반 버튼: 기본 다크 스타일
    _SS_PLAIN = _SS_BTN_BASE + (
        "QPushButton{background:#313244;color:#cdd6f4;border:1px solid #45475a;}"
        "QPushButton:hover{background:#45475a;border-color:#89b4fa;}"
        "QPushButton:disabled{color:#585b70;background:#1e1e2e;border-color:#313244;}"
    )

    def _build_bottom_bar(self) -> QWidget:
        """
        시작/정지/녹화/스냅샷/폴더 열기 버튼이 배치된 하단 버튼 바 위젯을 생성한다.

        Returns:
            QWidget: 56px 고정 높이의 버튼 바 위젯.
                     self._btn_start, self._btn_stop, self._btn_rec 참조를 저장한다.

        처리 흐름:
            1. 고정 높이 56px 위젯 및 다크 배경 스타일 설정
            2. 시작/정지/녹화/스냅샷/폴더 버튼 생성 및 각 핸들러 연결
            3. 오른쪽에 stretch + 녹화 상태 표시 점(●) 레이블 추가
            4. 녹화 깜박임 타이머 설정 (600ms 토글)
        """
        bar = QWidget()
        bar.setFixedHeight(56)
        # 버튼 바는 배경색을 살짝 더 어둡게 하고 상단 경계선으로 구분한다
        bar.setStyleSheet("background-color: #181825; border-top: 1px solid #313244;")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(16, 8, 16, 8)
        lay.setSpacing(10)

        self._btn_start = QPushButton("▶  시작")
        self._btn_start.setStyleSheet(self._SS_START)
        self._btn_start.clicked.connect(self._start_analysis)

        self._btn_stop = QPushButton("⏹  정지")
        self._btn_stop.setStyleSheet(self._SS_STOP)
        self._btn_stop.clicked.connect(self._stop_analysis)

        self._btn_rec = QPushButton("⏺  녹화")
        self._btn_rec.setStyleSheet(self._SS_REC_OFF)
        self._btn_rec.clicked.connect(self._toggle_record)

        btn_snap = QPushButton("📷  스냅샷")
        btn_snap.setStyleSheet(self._SS_PLAIN)
        btn_snap.clicked.connect(self._take_snapshot)

        btn_folder = QPushButton("📁  저장 폴더")
        btn_folder.setStyleSheet(self._SS_PLAIN)
        btn_folder.clicked.connect(self._open_folder)

        # 모든 버튼을 순서대로 레이아웃에 추가
        for b in (self._btn_start, self._btn_stop,
                  self._btn_rec, btn_snap, btn_folder):
            lay.addWidget(b)

        # 버튼 오른쪽에 여백을 채워 녹화 표시 점이 오른쪽 끝에 위치하도록 한다
        lay.addStretch()

        # 녹화 중일 때 빨간 점(●)을 오른쪽 끝에 표시한다
        self._lbl_rec_dot = QLabel("●")
        self._lbl_rec_dot.setStyleSheet("color: #f38ba8; font-size: 16px;")
        # 초기에는 숨김 상태 (녹화 시작 시에만 표시)
        self._lbl_rec_dot.setVisible(False)
        lay.addWidget(self._lbl_rec_dot)

        # 녹화 아이콘 깜박임 타이머
        # 600ms 간격으로 점의 가시성을 토글하여 시각적으로 녹화 중임을 강조한다
        self._blink_timer = QTimer(self)
        self._blink_timer.setInterval(600)
        self._blink_timer.timeout.connect(
            lambda: self._lbl_rec_dot.setVisible(
                not self._lbl_rec_dot.isVisible()
            )
        )

        return bar

    # ──────────────────────── 파일 목록 ─────────────────────────────
    def _build_file_list(self) -> QWidget:
        """
        output/ 디렉토리에 저장된 파일 목록을 표시하는 최하단 패널 위젯을 생성한다.

        Returns:
            QWidget: 90px 고정 높이의 파일 목록 패널.
                     더블클릭 시 파일을 OS 기본 앱으로 열 수 있다.

        처리 흐름:
            1. 90px 고정 높이, 다크 배경 위젯 생성
            2. "저장된 파일" 헤더 레이블 추가
            3. 60px 높이 QListWidget 생성 및 더블클릭 핸들러 연결
        """
        w = QWidget()
        w.setFixedHeight(90)
        # 파일 목록 영역은 배경을 가장 어둡게 하여 상단 콘텐츠 영역과 시각적으로 구분
        w.setStyleSheet("background-color: #11111b; border-top: 1px solid #313244;")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 4, 10, 4)
        lay.setSpacing(2)

        hdr = QLabel("저장된 파일")
        hdr.setObjectName("head")
        lay.addWidget(hdr)

        self._file_list = QListWidget()
        self._file_list.setFixedHeight(60)
        # 더블클릭 시 해당 파일을 OS 기본 앱(예: 동영상 플레이어)으로 열어준다
        self._file_list.itemDoubleClicked.connect(self._open_file)
        lay.addWidget(self._file_list)
        return w

    # ================================================================ #
    # 스타일
    # ================================================================ #
    def _apply_style(self):
        """
        전역 DARK_STYLE 스타일시트를 메인 윈도우에 적용한다.

        처리 흐름:
            1. setStyleSheet()로 Catppuccin Mocha 다크 테마 CSS를 윈도우 전체에 적용
        """
        self.setStyleSheet(DARK_STYLE)

    # ================================================================ #
    # 분석 제어
    # ================================================================ #
    def _build_cli_args(self):
        """
        GUI 입력값을 argparse.Namespace 객체로 변환하여 반환한다.

        GUI 입력값 → argparse.Namespace.

        Returns:
            argparse.Namespace: AnalysisWorker 생성자에 전달되는 파라미터 객체.
                - load (float): 외부 하중 (kg)
                - task (str): 작업 유형 문자열
                - body_mass (float): 체중 (kg)
                - single (bool): True이면 단일 카메라 모드
                - record (bool): 초기 녹화 여부 (항상 False로 시작, 이후 토글 가능)

        처리 흐름:
            1. GUI 위젯에서 현재 값을 읽어 argparse.Namespace에 매핑
            2. record는 False로 고정 (녹화는 버튼 토글로 별도 제어)
        """
        import argparse as _ap
        return _ap.Namespace(
            load      = self._spin_load.value(),
            task      = self._combo_task.currentText(),
            body_mass = self._spin_mass.value(),
            # 단일 카메라 모드 여부: 라디오 버튼이 single을 선택했을 때 True
            single    = self._radio_single.isChecked(),
            # 녹화는 시작 시 항상 Off로 초기화하고, 사용자가 토글 버튼으로 제어한다
            record    = False,
        )

    def _start_analysis(self):
        """
        분석 워커 스레드를 생성하고 시작한다.

        처리 흐름:
            1. 이미 실행 중이면 중복 실행 방지 (조기 반환)
            2. 녹화 상태를 False로 초기화하고 UI 갱신
            3. AnalysisWorker 생성 및 오류/완료 시그널 연결
            4. 워커 스레드 시작
            5. 큐 드레인 타이머 시작
            6. 버튼 상태를 "실행 중"으로 갱신
            7. 상태 메시지 표시
        """
        # 이미 워커가 실행 중이면 중복 시작을 방지한다
        if self._worker and self._worker.isRunning():
            return
        # 새로 시작할 때는 녹화 상태를 항상 초기화한다
        self._is_recording = False
        self._update_rec_ui()

        self._worker = AnalysisWorker(cli_args=self._build_cli_args())
        self._worker.error_occurred.connect(self._on_error)
        self._worker.finished_ok.connect(self._on_worker_done)
        self._worker.start()
        # 드레인 타이머를 시작하여 워커가 생성한 프레임/데이터를 화면에 반영하기 시작한다
        self._timer.start()
        self._update_buttons(running=True)
        self._set_status("분석 실행 중…")

    def _stop_analysis(self):
        """
        분석 워커 스레드에 정지 요청을 보내고, 최대 6초 대기 후 UI를 갱신한다.

        처리 흐름:
            1. 워커가 실행 중이면 정지 요청 후 최대 6000ms 대기
            2. 드레인 타이머 정지
            3. 녹화 상태 초기화 및 UI 갱신
            4. 버튼 상태를 "미실행"으로 갱신
            5. 상태 메시지 표시 및 파일 목록 갱신
        """
        if self._worker and self._worker.isRunning():
            self._worker.request_stop()
            # 최대 6초 대기: 워커가 안전하게 종료될 시간을 충분히 부여한다
            self._worker.wait(6000)
        self._timer.stop()
        # 분석 종료 시 녹화 상태도 함께 초기화하여 UI가 일관되게 유지되도록 한다
        self._is_recording = False
        self._update_rec_ui()
        self._update_buttons(running=False)
        self._set_status("정지")
        # 정지 후 새로 생성된 파일(녹화 등)이 있을 수 있으므로 목록을 갱신한다
        self._refresh_files()

    def _toggle_record(self):
        """
        녹화 시작/중지를 토글한다.

        처리 흐름:
            1. 워커가 실행 중이 아니면 경고 메시지 표시 후 반환
            2. 워커에 녹화 토글 요청 전송
            3. 내부 녹화 상태 플래그 반전
            4. 녹화 UI 상태 갱신
        """
        # 분석이 실행 중이어야 녹화가 의미 있다
        if not (self._worker and self._worker.isRunning()):
            QMessageBox.information(self, "알림", "분석을 먼저 시작하세요.")
            return
        self._worker.request_record_toggle()
        # 플래그를 토글하여 다음 호출 시 반대 동작이 수행되도록 한다
        self._is_recording = not self._is_recording
        self._update_rec_ui()

    def _update_rec_ui(self):
        """
        현재 녹화 상태(_is_recording)에 따라 녹화 버튼 스타일과 깜박임 점 상태를 갱신한다.

        처리 흐름:
            - 녹화 중일 때: 버튼을 채워진 빨간 스타일로 변경, 깜박임 타이머 시작, 점 표시
            - 녹화 중이 아닐 때: 버튼을 외곽선 스타일로 복원, 깜박임 타이머 정지, 점 숨김
        """
        if self._is_recording:
            # 녹화 중: 버튼이 활성화된 빨간 스타일로 변경
            self._btn_rec.setStyleSheet(self._SS_REC_ON)
            self._btn_rec.setText("⏺  녹화 중")
            self._blink_timer.start()
            self._lbl_rec_dot.setVisible(True)
        else:
            # 녹화 중이 아님: 버튼이 대기 스타일(빨간 외곽선)로 복원
            self._btn_rec.setStyleSheet(self._SS_REC_OFF)
            self._btn_rec.setText("⏺  녹화")
            self._blink_timer.stop()
            self._lbl_rec_dot.setVisible(False)

    def _take_snapshot(self):
        """
        현재 프레임을 스냅샷으로 저장하도록 워커에 요청한다.

        처리 흐름:
            1. 워커가 실행 중이면 스냅샷 저장 요청 전송 및 상태 메시지 표시
            2. 실행 중이 아니면 안내 메시지 표시
        """
        if self._worker and self._worker.isRunning():
            self._worker.request_snapshot()
            self._set_status("스냅샷 저장 요청")
        else:
            QMessageBox.information(self, "알림", "분석이 실행 중이 아닙니다.")

    def _open_folder(self):
        """
        output/ 저장 폴더를 OS 기본 파일 탐색기로 열어준다.

        처리 흐름:
            1. OUTPUT_DIR의 절대 경로를 문자열로 변환
            2. 폴더가 없으면 새로 생성 (exist_ok=True)
            3. 플랫폼별로 적절한 명령어 실행:
               - macOS: open 명령
               - Windows: os.startfile
               - Linux/기타: xdg-open 명령
        """
        folder = str(OUTPUT_DIR.resolve())
        # 폴더가 없을 경우를 대비해 자동 생성하여 오류를 방지한다
        OUTPUT_DIR.mkdir(exist_ok=True)
        # 플랫폼에 따라 파일 탐색기를 여는 방법이 다르므로 분기 처리한다
        if sys.platform == "darwin":
            subprocess.Popen(["open", folder])
        elif sys.platform == "win32":
            os.startfile(folder)
        else:
            subprocess.Popen(["xdg-open", folder])

    # ================================================================ #
    # 큐 드레인 → 화면 갱신
    # ================================================================ #
    def _drain_queues(self):
        """
        타이머 틱마다 호출되어 워커의 큐에서 데이터를 꺼내 처리한다.

        처리 흐름:
            1. 워커가 존재하면 drain() 호출
            2. drain()은 내부적으로 frame_ready, data_ready 시그널을 발행하며,
               해당 시그널은 main() 함수에서 _on_frame, _on_data 슬롯에 연결됨
        """
        if self._worker:
            self._worker.drain()
            # frame / data 시그널은 연결된 슬롯에서 처리
            # (이미 __init__ 에서 연결)

    # ================================================================ #
    # 워커 시그널 슬롯
    # ================================================================ #
    def _connect_worker_signals(self):
        """
        워커의 frame_ready 및 data_ready 시그널을 슬롯에 연결한다.

        처리 흐름:
            1. frame_ready 시그널 → _on_frame 슬롯 연결
            2. data_ready 시그널 → _on_data 슬롯 연결

        주의: 실제로는 main()의 _patched_start에서 연결되므로 이 메서드는 직접 호출되지 않는다.
        """
        self._worker.frame_ready.connect(self._on_frame)
        self._worker.data_ready.connect(self._on_data)

    def _on_frame(self, frame: np.ndarray):
        """
        워커로부터 새 프레임을 수신했을 때 호출되어 영상 레이블을 갱신한다.

        Parameters:
            frame (np.ndarray): BGR 형식의 카메라 프레임 (H × W × 3, uint8)
        """
        self._video.update_frame(frame)

    def _on_data(self, data: dict):
        """
        워커로부터 새 분석 결과를 수신했을 때 호출되어 오른쪽 패널을 갱신한다.

        Parameters:
            data (dict): 분석 결과 딕셔너리.
                주요 키: "fused_angles", "analysis_result",
                         "detection_rates", "fps", "analysis_count", "is_recording"

        처리 흐름:
            1. 수신 데이터를 _last_data에 캐시
            2. 분석 패널(관절 각도, 위험도, 근육 스트레스) 갱신
            3. 상태바 텍스트 갱신
        """
        # 마지막 데이터를 캐시하여 필요 시 재사용 가능하게 한다
        self._last_data = data
        self._update_analysis_panel(data)
        self._update_status_bar(data)

    def _on_error(self, msg: str):
        """
        워커에서 오류가 발생했을 때 호출되어 오류 메시지를 표시하고 UI를 초기화한다.

        Parameters:
            msg (str): 오류 메시지 문자열

        처리 흐름:
            1. 드레인 타이머 정지
            2. 버튼 상태를 "미실행"으로 갱신
            3. 오류 다이얼로그 표시
        """
        # 오류 발생 시 즉시 타이머를 정지하여 무효한 큐 드레인이 계속되지 않도록 한다
        self._timer.stop()
        self._update_buttons(running=False)
        QMessageBox.critical(self, "오류", f"분석 오류:\n{msg}")

    def _on_worker_done(self):
        """
        워커가 정상 완료되었을 때 호출되어 UI를 초기화하고 파일 목록을 갱신한다.

        처리 흐름:
            1. 드레인 타이머 정지
            2. 버튼 상태를 "미실행"으로 갱신
            3. 파일 목록 갱신 (완료 후 새로 저장된 파일 반영)
            4. 상태 메시지 "완료" 표시
        """
        self._timer.stop()
        self._update_buttons(running=False)
        # 워커가 완료되면서 생성한 파일(녹화, 스냅샷 등)을 목록에 반영한다
        self._refresh_files()
        self._set_status("완료")

    # ================================================================ #
    # 분석 패널 갱신
    # ================================================================ #
    def _update_analysis_panel(self, data: dict):
        """
        수신된 분석 결과 딕셔너리로 오른쪽 패널(관절 각도, 위험도, 근육 스트레스)을 갱신한다.

        Parameters:
            data (dict): _on_data에서 수신한 분석 결과 딕셔너리.
                - "fused_angles" (dict): 관절별 각도 값 (키: "Knee_Angle" 등)
                - "analysis_result" (dict): 종합 위험도, 부위별 위험도, 근육 위험도

        처리 흐름:
            1. fused_angles에서 6개 관절 각도를 읽어 _angle_rows 레이블 갱신
            2. overall_risk와 overall_score로 종합 위험도 레이블과 게이지 갱신
            3. body_risks로 8개 부위별 위험도 레이블과 게이지 갱신
            4. muscle_risks를 peak_stress_kPa 기준 내림차순 정렬 후 Top 3 표시
        """
        fused   = data.get("fused_angles") or {}
        result  = data.get("analysis_result") or {}

        # ── 관절 각도 ──
        # GUI 표시명(Knee 등)과 데이터 딕셔너리 키(Knee_Angle 등) 간의 매핑 테이블
        key_map = {
            "Knee":     "Knee_Angle",
            "Hip":      "Hip_Angle",
            "Trunk":    "Trunk_Angle",
            "Shoulder": "Shoulder_Angle",
            "Elbow":    "Elbow_Angle",
            "Ankle":    "Ankle_Angle",
        }
        for display_name, key in key_map.items():
            lbl = self._angle_rows.get(display_name)
            if lbl:
                val = fused.get(key)
                # 값이 있으면 소수점 1자리까지 표시, 없으면 "—"로 표시
                lbl.setText(f"{val:.1f}" if val is not None else "—")

        # ── 종합 위험도 ──
        overall = result.get("overall_risk", "—")
        score   = result.get("overall_score", 0)
        self._lbl_overall.setText(overall)
        # 위험 단계에 따라 레이블 색상을 동적으로 변경하여 직관적 인식을 돕는다
        color = RISK_COLORS.get(overall, "#89b4fa")
        self._lbl_overall.setStyleSheet(
            f"color: {color}; font-size: 18px; font-weight: bold; background: transparent;"
        )
        self._bar_overall.set_risk(overall, score)

        # ── 부위별 위험도 ──
        body = result.get("body_risks", {})
        for region, (lvl_lbl, bar) in self._region_bars.items():
            info = body.get(region)
            if info:
                lvl_lbl.setText(info["risk_level"])
                # 위험 단계에 따라 레이블 색상을 변경하여 신체 부위별 위험도를 직관적으로 표현
                lvl_lbl.setStyleSheet(
                    f"color: {RISK_COLORS.get(info['risk_level'], '#89b4fa')};"
                    "font-size: 11px; background: transparent;"
                )
                bar.set_risk(info["risk_level"], info["risk_score"])
            else:
                # 해당 부위 데이터가 없으면 기본값으로 초기화
                lvl_lbl.setText("—")
                bar.set_risk("Normal", 0)

        # ── 근육 스트레스 Top 3 ──
        # peak_stress_kPa 기준으로 내림차순 정렬하여 가장 스트레스가 높은 근육 3개를 선택
        muscles = sorted(
            result.get("muscle_risks", []),
            key=lambda m: m.get("peak_stress_kPa", 0),
            reverse=True,
        )[:3]
        for i, (n_lbl, v_lbl) in enumerate(self._muscle_labels):
            if i < len(muscles):
                m = muscles[i]
                # display_name이 있으면 우선 사용, 없으면 muscle_name을 사용
                n_lbl.setText(m.get("display_name", m.get("muscle_name", "?")))
                v_lbl.setText(f"{m['peak_stress_kPa']:.0f}")
                # 위험 단계에 따라 값 레이블 색상을 동적으로 변경
                v_lbl.setStyleSheet(
                    f"color: {RISK_COLORS.get(m.get('risk_level','Normal'), '#89b4fa')};"
                    "font-weight: bold; font-size: 13px; background: transparent;"
                )
            else:
                # Top 3에 채울 근육이 부족할 경우 기본값으로 초기화
                n_lbl.setText("—")
                v_lbl.setText("—")

    def _update_status_bar(self, data: dict):
        """
        수신된 데이터로 하단 상태바의 영구 레이블 텍스트를 갱신한다.

        Parameters:
            data (dict): 분석 결과 딕셔너리.
                - "detection_rates" (list[float]): 카메라별 인체 감지율 (0.0~1.0)
                - "fps" (float): 현재 처리 FPS
                - "analysis_count" (int): 누적 분석 횟수
                - "is_recording" (bool): 녹화 중 여부

        처리 흐름:
            1. 각 카메라별 감지율을 "Cam1: 95%" 형식으로 조합
            2. 녹화 중이면 "● REC  " 접두사 추가
            3. 분석 횟수, FPS와 함께 상태 레이블에 설정
        """
        rates = data.get("detection_rates", [])
        fps   = data.get("fps", 0)
        cnt   = data.get("analysis_count", 0)
        # 녹화 중이면 빨간 점과 "REC" 텍스트를 앞에 붙여 시각적으로 강조
        rec   = "● REC  " if data.get("is_recording") else ""
        # 각 카메라의 감지율을 백분율 형식으로 변환하여 " | "로 구분
        det   = "  |  ".join(
            f"Cam{i+1}: {r:.0%}" for i, r in enumerate(rates)
        )
        self._lbl_status.setText(
            f"{rec}{det}  |  Analysis: {cnt}  |  FPS: {fps:.1f}"
        )

    # ================================================================ #
    # 상태바 / 버튼 상태
    # ================================================================ #
    def _update_buttons(self, running: bool):
        """
        분석 실행 여부에 따라 버튼의 활성/비활성 상태를 갱신한다.

        Parameters:
            running (bool): True이면 분석 실행 중, False이면 미실행.

        처리 흐름:
            - running=True: 시작 버튼 비활성화, 정지/녹화 버튼 활성화
            - running=False: 시작 버튼 활성화, 정지/녹화 버튼 비활성화
        """
        # 실행 중일 때는 시작 버튼을 비활성화하여 중복 실행을 UI 레벨에서도 방지
        self._btn_start.setEnabled(not running)
        self._btn_stop.setEnabled(running)
        self._btn_rec.setEnabled(running)

    def _set_status(self, msg: str):
        """
        상태바 하단에 임시 메시지를 4초간 표시한다.

        Parameters:
            msg (str): 표시할 상태 메시지 문자열
        """
        # 4000ms(4초) 후 자동으로 사라지도록 타임아웃을 지정한다
        self.statusBar().showMessage(msg, 4000)

    # ================================================================ #
    # 카메라 연결 확인
    # ================================================================ #
    def _check_cameras(self):
        """
        연결된 OAK-D 카메라를 탐색하고 결과를 메시지 박스로 표시한다.

        처리 흐름:
            1. 확인 버튼 비활성화 및 "확인 중…" 텍스트로 변경 (진행 중 표시)
            2. processEvents()로 UI 즉시 갱신 (블로킹 탐색 전 반영)
            3. test_cameras() 호출하여 연결된 카메라 수와 ID 목록 획득
            4. 버튼 복원
            5. 결과에 따라 오류/경고/정보 메시지 박스 표시:
               - count < 0: depthai 임포트 오류
               - count == 0: 카메라 미감지
               - count > 0: 감지된 카메라 목록 표시
        """
        # 탐색 중에 버튼을 비활성화하여 중복 클릭을 방지한다
        self._btn_connect.setEnabled(False)
        self._btn_connect.setText("확인 중…")
        # processEvents()를 호출하여 버튼 텍스트 변경이 화면에 즉시 반영되도록 한다
        # (이 없으면 블로킹 함수 실행 중에 UI가 갱신되지 않아 사용자에게 응답 없음처럼 보인다)
        QApplication.processEvents()

        count, ids = test_cameras()

        # 탐색 완료 후 버튼을 원래 상태로 복원한다
        self._btn_connect.setEnabled(True)
        self._btn_connect.setText("🔌  카메라 연결 확인")

        if count < 0:
            # depthai 라이브러리 자체를 임포트할 수 없는 환경 (설치 문제 등)
            QMessageBox.critical(self, "오류",
                f"depthai 임포트 실패:\n{ids[0]}")
        elif count == 0:
            # 라이브러리는 정상이지만 카메라가 인식되지 않는 경우 (USB 연결 문제 등)
            QMessageBox.warning(self, "카메라 없음",
                "OAK-D 카메라가 감지되지 않았습니다.\nUSB 연결을 확인하세요.")
        else:
            # 감지된 카메라 각각을 "• ID" 형식으로 목록화하여 표시
            lines = "\n".join(f"  • {d}" for d in ids)
            QMessageBox.information(self, "연결 확인",
                f"{count}대 감지됨:\n{lines}")

    # ================================================================ #
    # 파일 목록
    # ================================================================ #
    def _refresh_files(self):
        """
        output/ 디렉토리의 파일 목록을 최신 수정 시각 기준으로 최대 15개 표시한다.

        처리 흐름:
            1. 기존 목록 초기화
            2. OUTPUT_DIR이 없으면 조기 반환
            3. 파일을 수정 시각 내림차순으로 정렬하여 최신 15개 선택
            4. 각 파일의 이름과 크기(KB 또는 MB)를 목록에 추가
        """
        self._file_list.clear()
        # 디렉토리가 없으면 (아직 아무것도 저장되지 않은 경우) 빈 목록을 유지
        if not OUTPUT_DIR.exists():
            return
        # 최신 파일이 위에 오도록 수정 시각(st_mtime) 기준 내림차순 정렬
        files = sorted(
            (f for f in OUTPUT_DIR.iterdir() if f.is_file()),
            key=lambda f: f.stat().st_mtime,
            reverse=True,
        )[:15]  # 최대 15개만 표시하여 목록이 너무 길어지지 않도록 제한
        for f in files:
            size = f.stat().st_size
            # 1MB 미만은 KB, 이상은 MB로 표시하여 가독성을 높인다
            # 1 MB = 1,048,576 bytes
            size_str = f"{size/1024:.0f} KB" if size < 1_048_576 else f"{size/1048576:.1f} MB"
            item = QListWidgetItem(f"  {f.name}  ({size_str})")
            self._file_list.addItem(item)

    def _open_file(self, item: QListWidgetItem):
        """
        파일 목록 항목을 더블클릭했을 때 해당 파일을 OS 기본 앱으로 열어준다.

        Parameters:
            item (QListWidgetItem): 더블클릭된 목록 항목

        처리 흐름:
            1. 항목 텍스트에서 파일명 파싱 (양쪽 공백 제거 후 "  "로 분리)
            2. OUTPUT_DIR에서 해당 파일 경로 생성
            3. 파일이 존재하면 플랫폼별 명령으로 열기
        """
        # 항목 텍스트 형식: "  {파일명}  ({크기})" → strip 후 "  "로 분리하여 파일명 추출
        name = item.text().strip().split("  ")[0]
        path = OUTPUT_DIR / name
        if path.exists():
            # 플랫폼별로 파일을 여는 방법이 다르므로 분기 처리한다
            if sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            elif sys.platform == "win32":
                os.startfile(str(path))
            else:
                subprocess.Popen(["xdg-open", str(path)])

    # ================================================================ #
    # 종료 확인 다이얼로그
    # ================================================================ #
    def closeEvent(self, event):
        """
        창 닫기 이벤트 핸들러. 분석 실행 중일 때 사용자에게 종료 확인을 요청한다.

        Parameters:
            event (QCloseEvent): 창 닫기 이벤트 객체

        처리 흐름:
            1. 워커가 실행 중이면 확인 다이얼로그 표시
               - "예": 분석 정지 후 창 닫기 허용 (event.accept)
               - "취소": 창 닫기 취소 (event.ignore)
            2. 워커가 실행 중이 아니면 즉시 닫기 허용 (event.accept)
        """
        if self._worker and self._worker.isRunning():
            reply = QMessageBox.question(
                self, "종료 확인",
                "분석이 실행 중입니다.\n데이터를 저장하고 종료하시겠습니까?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            )
            if reply == QMessageBox.StandardButton.Yes:
                # 종료 전에 분석을 안전하게 정지하여 데이터 손실을 방지한다
                self._stop_analysis()
                event.accept()
            else:
                # 사용자가 취소를 선택하면 창 닫기 이벤트를 무시한다
                event.ignore()
        else:
            # 분석이 실행 중이지 않으면 바로 닫아도 데이터 손실이 없다
            event.accept()


# ─────────────────────────────────────────────────────────────────────────── #
# 진입점
# ─────────────────────────────────────────────────────────────────────────── #
def _connect_worker(window: MainWindow):
    """
    워커 교체 시마다 시그널을 재연결하기 위한 보조 함수.

    Parameters:
        window (MainWindow): 시그널을 연결할 메인 윈도우 인스턴스

    주의: 현재는 pass(빈 구현)이며, 실제 시그널 연결은
          main()의 _patched_start 함수 내에서 워커 생성 직후 수행된다.
    """
    pass  # 시그널은 _start_analysis 에서 drain() 경유로 처리


def _apply_dark_palette(app: QApplication):
    """
    QApplication 전체에 Catppuccin Mocha 기반 다크 팔레트를 적용한다.

    플랫폼 기본 스타일(Fusion, Windows 등)과의 충돌 없이
    일관된 다크 테마를 보장하기 위해 QPalette를 직접 설정한다.

    Parameters:
        app (QApplication): 팔레트를 적용할 QApplication 인스턴스

    처리 흐름:
        1. QPalette 객체 생성
        2. Window, Text, Button, Highlight 등 주요 ColorRole에 Catppuccin Mocha 색상 적용
        3. app.setPalette()로 전역 팔레트 설정
    """
    from PyQt6.QtGui import QPalette
    p = QPalette()
    # Window/WindowText: 기본 배경(짙은 보라-회색)과 전경(밝은 라벤더) 색상
    p.setColor(QPalette.ColorRole.Window,          QColor("#1e1e2e"))
    p.setColor(QPalette.ColorRole.WindowText,      QColor("#cdd6f4"))
    # Base/AlternateBase: 입력 위젯의 배경 및 교대 배경 색상
    p.setColor(QPalette.ColorRole.Base,            QColor("#313244"))
    p.setColor(QPalette.ColorRole.AlternateBase,   QColor("#181825"))
    p.setColor(QPalette.ColorRole.Text,            QColor("#cdd6f4"))
    # Button/ButtonText: 버튼 배경 및 텍스트 색상
    p.setColor(QPalette.ColorRole.Button,          QColor("#313244"))
    p.setColor(QPalette.ColorRole.ButtonText,      QColor("#cdd6f4"))
    # Highlight/HighlightedText: 선택 영역 배경(파란색)과 선택된 텍스트 색상
    p.setColor(QPalette.ColorRole.Highlight,       QColor("#89b4fa"))
    p.setColor(QPalette.ColorRole.HighlightedText, QColor("#1e1e2e"))
    # ToolTip 색상: 툴팁 배경과 텍스트
    p.setColor(QPalette.ColorRole.ToolTipBase,     QColor("#1e1e2e"))
    p.setColor(QPalette.ColorRole.ToolTipText,     QColor("#cdd6f4"))
    app.setPalette(p)


def main():
    """
    애플리케이션 진입점. QApplication과 MainWindow를 생성하고 이벤트 루프를 시작한다.

    처리 흐름:
        1. QApplication 생성 및 앱 이름 설정
        2. 다크 팔레트 적용 (_apply_dark_palette)
        3. MainWindow 생성
        4. _start_analysis 메서드를 몽키패치하여 워커 생성 직후 시그널을 연결하는
           _patched_start로 교체한다:
           - 기존 _start_analysis 호출 후
           - 새로 생성된 워커의 frame_ready → _on_frame 연결
           - 새로 생성된 워커의 data_ready → _on_data 연결
        5. 버튼 클릭 시그널을 패치된 메서드에 재연결
        6. 창 표시 및 이벤트 루프 시작
    """
    app = QApplication(sys.argv)
    app.setApplicationName("Firefighter Pose Analysis")
    _apply_dark_palette(app)

    win = MainWindow()

    # drain 타이머가 발행하는 frame/data 시그널 연결 지점:
    # worker 생성 직후에 연결 (start_analysis 내부에서)
    # 원본 _start_analysis를 참조로 저장하여 패치 후에도 호출할 수 있게 한다
    _orig_start = win._start_analysis

    def _patched_start():
        """
        원본 _start_analysis를 호출한 뒤, 새로 생성된 워커의 시그널을 GUI 슬롯에 연결한다.

        MonkeyPatch 기법을 사용하여 MainWindow 클래스를 수정하지 않고
        시그널 연결 로직을 외부에서 주입한다.
        """
        _orig_start()
        # 워커가 정상적으로 생성된 경우에만 시그널을 연결한다
        if win._worker:
            win._worker.frame_ready.connect(win._on_frame)
            win._worker.data_ready.connect(win._on_data)

    # 인스턴스 메서드를 패치된 함수로 교체한다
    win._start_analysis = _patched_start
    # 버튼의 기존 연결을 끊고 패치된 메서드에 재연결하여 버튼 클릭 시 시그널이 연결되도록 한다
    win._btn_start.clicked.disconnect()
    win._btn_start.clicked.connect(win._start_analysis)

    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
