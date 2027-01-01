"""메인 창 (SONATLAS_UI_SPEC 5장 레이아웃).

    ┌ 메뉴 / 도구막대: 프로젝트명·열기·저장·폴더 / 재생 / 타임코드 / BPM / 분석 실행 ┐
    │ 좌: 프로젝트·트랙 │ 중앙: 눈금자·파형·피아노 롤 │ 우: 선택 음표·분석 설정 │
    └ 상태 표시줄: 진행률·취소·메시지 (로그는 아래 도크로 펼침) ┘

작업 흐름(프로젝트 생성·열기·저장·분석·내보내기)은 ProjectSession이 맡고, 이 클래스는 화면과 연결만 한다.
"""

from __future__ import annotations

import dataclasses
import logging
import os
from pathlib import Path

from PySide6.QtCore import QElapsedTimer, QProcess, QSettings, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QCloseEvent, QDesktopServices, QKeySequence, QUndoGroup
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QSplitter,
    QTabWidget,
    QToolButton,
    QWidget,
)

from amp import APP_DISPLAY_NAME, VERSION_LABEL
from amp.core.install_hints import ADDONS_MENU
from amp.core.install_hints import bundled as install_bundled
from amp.core.install_hints import launcher as install_launcher
from amp.core.install_hints import script as install_script
from amp.app import model_consent, theme
from amp.app.autosave import AutosaveManager, RecoveryEntry
from amp.app.cache_meter import CacheMeter
from amp.app.dialogs import (
    ExportDialog,
    NewProjectDialog,
    NoVocalRangesDialog,
    PitchRegionsDialog,
    ReanalysisDialog,
    RoformerModelDialog,
    StemImportDialog,
)
from amp.app.document import ProjectDocument
from amp.app.compare_controller import CompareController
from amp.app.export_controller import ExportController
from amp.app.hybrid_controller import HybridController
from amp.app.lite import lite_mode, separation_installed
from amp.app.model_compare_controller import ModelCompareController
from amp.app.quality_controller import QualityController
from amp.app.suggestions_controller import SuggestionsController
from amp.app.listening_controller import ListeningController
from amp.app.review_controller import ReviewController
from amp.app.lyrics_controller import LyricsController
from amp.app.vocal_controller import VocalDetailController
from amp.app.pianoroll.view import PianoRollView
from amp.app.player import AudioPlayer, PlaybackState
from amp.app.session import ProjectSession
from amp.app.theme import tokens as T
from amp.app.theme.icons import ICON_SIZE, icon
from amp.app.timeline import TimelineState
from amp.app.widgets.inspector import Inspector
from amp.app.widgets.keyboard import KEYBOARD_WIDTH, PianoKeyboard
from amp.app.widgets.log_panel import LogPanel
from amp.app.widgets.lyric_lane import LyricLane
from amp.app.widgets.lyrics_panel import LyricsPanel
from amp.app.widgets.ruler import TimeRuler
from amp.app.widgets.track_panel import INSTRUMENT_LABELS, ROW_HINTS, ROW_LABELS, TRACK_LABELS, TrackPanel
from amp.app.widgets.spectrogram import SpectrogramView
from amp.app.widgets.waveform import WaveformView
from amp.app.workers import TaskHandle, TaskRunner
from amp.audio.decoder import SUPPORTED_EXTENSIONS
from amp.core import privacy
from amp.core.errors import AmpError, EditError, ProjectFormatError
from amp.core.model import AnalysisResult
from amp.core.tempo import MAX_BPM, MIN_BPM, TempoMap
from amp.engine.merge import KEEP_EDITS, REPLACE_ALL, plan_reanalysis, summarize
from amp.engine.settings import SEPARATION_LABELS, AnalysisSettings, normalize_ranges
from amp.project.layout import PROJECT_FILE, is_project_folder
from amp.storage.project_file import PROJECT_EXTENSION, load_project

log = logging.getLogger(__name__)
STALL_TICK_MS = 100
STALL_LOG_MS = 500

AUDIO_FILTER = "오디오 파일 (" + " ".join(f"*{e}" for e in SUPPORTED_EXTENSIONS) + ")"
OPEN_FILTER = f"SONATLAS 프로젝트 ({PROJECT_FILE});;이전 형식 프로젝트 (*{PROJECT_EXTENSION})"
SNAP_CHOICES = (("스냅 끔", 0.0), ("1/4", 1.0), ("1/8", 0.5), ("1/16", 0.25), ("1/32", 0.125))
SETTINGS_KEY = "analysis/settings"
MODEL_FILES_KEY = "separation/roformer"  # 컴퓨터마다 다른 모델 파일 경로 (프로젝트에는 저장하지 않음)

HELP_TEXT = """<h3>조작 방법</h3>
<ul>
<li>새 프로젝트(오디오 열기) <b>Ctrl+O</b>, 프로젝트 열기 <b>Ctrl+Shift+O</b>, 저장 <b>Ctrl+S</b></li>
<li>재생/일시정지 <b>Space</b>, 정지 <b>Esc</b>(재생 시작 위치로), 처음으로 <b>Home</b></li>
<li>피아노 롤 넓게 쓰기: 오른쪽 패널 접기 <b>F9</b>, 왼쪽 패널 접기 <b>Shift+F9</b>. 둘째 도구 줄 끝의 두 단추와 같습니다.</li>
<li>'다음 할 일'(왼쪽 위)은 지금 상태에서 할 일 하나를 보여 줍니다. 아래 줄의 '고치는 것'은 음표를 옮기면 바뀌는 대상, '듣는 것'은 지금 들리는 소리입니다.</li>
<li>눈금자·파형 클릭/드래그: 재생 위치 이동. 왼쪽 트랙 줄을 누르면 그 트랙의 파형을 보여 줍니다.</li>
<li>트랙: 헤드폰 = 그 트랙만 듣기(솔로), 스피커 = 음소거, 막대 = 음량</li>
<li>음표 클릭: 선택, Ctrl+클릭: 선택 추가/해제, 빈 곳 드래그: 범위 선택</li>
<li>음표 드래그: 이동, 음표 양 끝 드래그: 길이 변경, 드래그 중 <b>Alt</b>: 스냅 해제</li>
<li>빈 곳 더블클릭: 음표 추가, 오른쪽 클릭: 분할·병합·삭제</li>
<li>↑↓: 반음 이동(Shift: 옥타브), ←→: 스냅 단위 이동, <b>Delete</b>: 삭제</li>
<li><b>Ctrl+E</b>: 재생 위치에서 선택 음표 분할, <b>Ctrl+M</b>: 선택 음표 병합</li>
<li>Ctrl+휠: 가로 확대, Ctrl+Shift+휠: 세로 확대, Shift+휠: 가로 스크롤</li>
</ul>
<h3>가사 (오른쪽 '노래 분석 &gt; 가사' 탭, 피아노 롤 아래 가사 레인)</h3>
<ul>
<li>가사 인식 <b>F6</b> (Whisper, 기본으로 정렬·음표 연결까지 이어서 함), 시간 정렬 <b>F7</b>, 바뀐 부분만 다시 정렬 <b>Shift+F7</b>, 가사 표시 켜기·끄기 <b>Ctrl+L</b></li>
<li><b>구간 다시 맞추기 Alt+F</b>: 음표나 음절을 고르고 누르면 그 구간의 가사 시각만 다시 맞춥니다. 들으면서 음절이 시작하는 순간에 <b>Alt+1</b>, <b>Alt+2</b>로 시작점을 찍고
<b>Alt+R</b>로 맞춘 뒤 <b>Alt+B</b>로 전후를 바꿔 듣고 <b>Alt+Enter</b>로 넣습니다. 찍을 음절은 Alt+←·→, 시작점 미세 이동은 Alt+↑·↓, 의심 구간 넘기기는 Alt+Shift+←·→입니다</li>
<li>가사 탭 편집기에서 고치고 [적용]: 바뀐 줄만 다시 나누고, 그대로인 음절의 시간·음표 연결은 남깁니다</li>
<li>가사 레인: 음절 클릭 = 그 위치로 이동, 막대 끌기 = 시간 이동, 양 끝 끌기 = 경계 조절(맞닿은 이웃도 함께),
더블클릭 = 그 음절부터 재생, 오른쪽 클릭 = 음표 연결·나누기·합치기·구간 반복 재생(<b>Ctrl+R</b>)</li>
<li>막대 테두리: 실선 = 모델 검출, 점선 = 추정, 굵은 선 = 직접 지정, 주황 ↻ = 다시 정렬 필요, ! = 정렬 신뢰도 낮음</li>
<li>음표 아래 글자: 그 음표에서 시작하는 음절('사랑' = 한 음표에 두 음절), '–'와 민트 선 = 같은 음절이 이어지는 멜리스마</li>
</ul>
<p>음표 구분: 꽉 찬 바이올렛 = 분석 원본 그대로, 점선 테두리 + 삼각 표식 = 수정함,
옅은 채움 + '+' = 직접 추가, 점 테두리 = 장식음. 민트 곡선 = 실제 피치.</p>
<h3>청취 도구 (STEP 5, 위쪽 두 번째 도구막대·재생 메뉴)</h3>
<ul>
<li>반복 구간: 파형을 끌어 고르기, 선택 음표 구간 반복(<b>Ctrl+Shift+R</b>), 가사 음절 '구간 반복', 시작·끝 직접 입력.
음표·음절로 정할 때는 '여유'만큼 앞뒤를 넓힙니다. 반복 켜기·끄기 <b>Alt+L</b>, 시작·끝 = 재생 위치 <b>Alt+[</b> / <b>Alt+]</b></li>
<li>속도 0.5·0.75·0.9·1배: 음높이를 유지합니다. 느리게 <b>Alt+,</b> 빠르게 <b>Alt+.</b> 정상 <b>Alt+/</b>.
반복 구간(없으면 재생 위치부터 60초)만 미리 늘리며, 화면의 재생 위치는 원본 시간입니다.</li>
<li>음표 미리 듣기: 음표를 누르거나 위아래로 옮기면 그 음높이를 내장 합성음으로 들려줍니다(가수 음색이 아님).
선택 음표 소리 듣기 <b>Alt+P</b>, 음표 소리를 보컬과 함께 재생 <b>Alt+M</b></li>
<li>보기 &gt; 파형·스펙트로그램: 숨기기·파형만·스펙트로그램만·둘 다·스펙트로그램 + 피치 곡선. 아래 가장자리를 끌어 높이 조절.
트랙 패널에서 고른 트랙(원본·보컬·반주)을 보여 줍니다.</li>
</ul>
<h3>보컬 분리 모델 비교 (STEP 5, 분석 &gt; 모델 비교 모드 <b>Ctrl+Shift+M</b>)</h3>
<ul>
<li>분석 &gt; 분리 모델 비교 실행: htdemucs·Mel-Band RoFormer를 하나씩 차례로 분리하고 같은 설정으로 채보합니다.
결과는 모델별로 stems/models/에 따로 남고, 같은 모델·설정이면 다시 계산하지 않습니다. GPU 메모리가 부족하면 CPU로 바꿀지 묻습니다.</li>
<li>A/B 전환 <b>Ctrl+B</b>: 재생 위치·반복 구간·속도를 유지한 채 짧게 크로스페이드합니다. '청취용 음량 맞춤'은 재생 음량만 바꿉니다.</li>
<li>스펙트로그램: A만·B만·좌우(가르는 선을 끌어 옮김)·위아래·차이. 두 쪽 모두 같은 dB 범위를 씁니다.</li>
<li>피아노 롤: A 음표 = 바이올렛 점선(행 위쪽), B 음표 = 민트 점점선(행 아래쪽). 비교용 그림이라 편집되지 않습니다.</li>
<li>'모델 차이' 탭과 검토 탭의 '모델 비교' 항목은 차이만 보여 줍니다. 정답 채보가 없으므로 어느 쪽이 정확하다고 판정하지 않습니다.</li>
<li>[A/B를 분석에 사용…]: 바뀔 항목을 먼저 보여 주고, 사용자 편집은 '수정 유지'로 지킵니다. 다른 모델 결과 파일은 지우지 않습니다.</li>
</ul>
<h3>Hybrid 보컬 (v0.6, 분석 &gt; Hybrid 편집 모드 <b>Ctrl+Shift+H</b>)</h3>
<ul>
<li>구간마다 분리 모델을 골라 하나의 보컬로 합칩니다. 파형 위 Hybrid 레인에서 경계를 끌어 옮기고, 오른쪽 클릭으로
나누기·합치기·모델 지정·지우기를 합니다. 모델 이름이 구간 안에 쓰이고, 검증이 필요한 구간은 빗금과 '!'로 표시합니다.</li>
<li>경계는 샘플 단위로 맞추고 기본 30ms 직선 교차(크로스페이드)로 잇습니다. 원본 분리 파일은 바꾸지 않습니다.</li>
<li>[전후 비교 듣기]: A = 지금 분석 소스, B = 새 Hybrid (Ctrl+B 전환). [분석 소스로 사용]: 바뀐 범위 근처의 피치만 다시
계산하고, 바뀔 항목을 보여 준 뒤 사용자 편집을 지키며 반영합니다.</li>
</ul>
<h3>오른쪽 탭 (v0.6.4)</h3>
<p>속성·분석 / 노래 분석(가사·검토·교정 제안·품질·악보 비교) / 악기(악기 소리·베이스 TAB) 세 묶음입니다.</p>
<h3>악기 소리 (v0.6.4, 오른쪽 '악기 &gt; 악기 소리' 탭)</h3>
<ul>
<li>드럼·베이스·나머지(Demucs htdemucs), 기타·피아노까지(htdemucs_6s)를 분리해 악기마다 WAV·MP3로 내보냅니다. 악보는 만들지 않습니다.</li>
<li>뽑은 악기는 왼쪽 트랙 패널에 줄(Drums·Bass·Guitar·Piano·Other)로 나옵니다. 반주에 이미 들어 있어 처음에는 음소거이고,
헤드폰 = 그 악기만, 음소거 풀기 = 지금 소리에 더하기. 재생 중에 바꿔도 끊기지 않습니다.</li>
<li>분리할 소리 (v0.6.7): 기본은 보컬 분석의 반주(보컬을 뺀 소리)라 악기 파일에 보컬이 덜 섞입니다. 원본을 고를 수도 있습니다.</li>
<li>트랙 창의 <b>전부 음소거</b>·묶음 <b>음소거</b>: 켜면 그 묶음이 들리지 않고(솔로도 끔), 다시 누르면 전 상태로 돌아갑니다.</li>
<li>이미 있는 악기 파일은 다시 만들지 않고, 보컬 분석에 쓰는 분리 결과와 보컬·반주 파일은 바꾸지 않습니다.</li>
</ul>
<h3>베이스 TAB (v0.6.3, 오른쪽 '악기 &gt; 베이스 TAB' 탭)</h3>
<ul>
<li>조율·최대 프렛·개방현·박자 격자를 고르고 <b>베이스 분석</b>(<b>F8</b>). 박 위치는 보컬 분석의 BPM·첫 박을 씁니다.
Demucs htdemucs의 베이스 소리를 쓰며, 없으면 한 번 다시 분리해 베이스만 더합니다(보컬·반주 파일은 그대로).</li>
<li><b>베이스 편집 모드</b>(<b>Ctrl+Shift+B</b>): 가운데 피아노 롤이 베이스로 바뀝니다. 편집·단축키는 보컬과 같고, 실행 취소는 보이는 쪽 기록만 되돌립니다.
다시 분석해도 고친 음표는 남습니다.</li>
<li>미리보기 TAB은 지금 음표로 만듭니다. 내보내기 &gt; 베이스 TAB 내보내기(GP5·텍스트). GP5에는 처음 BPM 하나만 들어갑니다.</li>
<li>내보내기 &gt; 베이스 소리 내보내기: 분리해 둔 베이스를 WAV(24bit)·MP3(320kbps)로 저장합니다.</li>
</ul>
<h3>화음 성부 (v0.7.4, 분석 &gt; 화음 분석 <b>Shift+F8</b>)</h3>
<ul>
<li>파형을 끌어 구간을 고르고 오른쪽 <b>화음 &gt; 구간 분석</b>에서 [새 구간으로 분석]. 그 구간만 여러 성부로 채보하고, 보컬을 다시 분리하지 않습니다.
성부 수를 알면 정해 주세요. 성부 번호는 표시용이며 가수가 누구인지는 판정하지 않습니다.
분리한 보컬이 없으면 원본으로 분석할지 먼저 묻습니다. 정한 수보다 적게 찾으면 검토 목록에 올립니다 (v0.7.4.1).</li>
<li><b>성부 피아노 롤</b>(<b>Ctrl+Shift+V</b>): 겹쳐 보기 · 나눠 보기 · 한 성부만 · 원래 보컬과 비교. 편집은 고른 성부에만 되고
Ctrl+Z도 그 구간의 기록만 되돌립니다. 메인 보컬 음표는 바뀌지 않습니다.</li>
<li>음표 표시: ? 검토 필요, ?? 불확실, ✓ 확정, × 제외, ↻ 재분석. 확률이 아니라 규칙으로 붙인 표시입니다. 두 성부가 같은 음을 부르는 곳(유니즌)과
성부가 엇갈리는 곳은 자주 틀리니 들어 보고 확인하세요.</li>
<li>성부 탭에서 병합 · 분할 · 교환 · 음표 옮기기 · 이름 · 색 · 잠금. 다시 분석하면 반영 방식을 고르고 바뀌는 내용을 먼저 봅니다.
고치거나 확정한 음표와 잠근 성부는 '편집 보호'에서 그대로 남습니다.</li>
<li><b>성부 연결 경고</b>(v0.7.4.5): 두 성부가 뒤바뀌어 이어졌을 수 있는 자리입니다. 피아노 롤 위쪽 줄의 <b>⇄ 뒤바뀜 의심</b>, <b>?⇄ 연결 불확실</b>이나 검토 목록에서 고르면
지금 연결과 교환했을 때를 나란히 보여 줍니다. <b>유지 · 교환 · 보류</b> 가운데 정하세요. 이전·다음 <b>Ctrl+Shift+PgUp · PgDn</b>, 그 자리 반복 <b>Ctrl+Shift+L</b>.
자동으로 바꾸지 않습니다. 합성 자료에서 경고의 절반 넘게가 틀렸고, 경고 없이 뒤바뀐 자리도 있습니다. 들어 보고 정하세요.
예전에 분석해 둔 구간은 구간 분석의 [성부 연결 검사]로 음표를 그대로 두고 검사할 수 있습니다.</li>
<li><b>같은 구간 비교</b>(구간 분석, v0.7.4.3): 같은 구간을 다른 분석 방식으로 다시 분석해 따로 보관하고 작업본의 바탕 결과와 견줍니다.
<b>음정·비교</b>에서 '두 결과를 나란히 보기'를 켜면 피아노 롤 두 개가 같이 움직입니다. 다음 차이 <b>Alt+PgDn</b>, 이전 차이 <b>Alt+PgUp</b>,
비교 끝내기 <b>Alt+End</b>. 어느 쪽이 맞는지는 판정하지 않습니다.</li>
<li><b>M0TET linear</b>(실험, v0.7.4.4): 신경망으로 다섯 성부까지 찾습니다. 모델 관리에서 직접 받은 <b>linear</b> 폴더를 고르고 PyTorch를 설치해야 켜집니다.
가중치는 <b>비상업용(CC BY-NC 4.0)</b>이며 앱이 내려받지 않습니다. 성부 번호는 가수 이름이나 인원이 아닙니다.
합성 자료에서는 기본 방식보다 성부 배정과 음표 경계가 나빴고 실제 노래에서는 재지 못했습니다. [같은 구간 비교]로 견줘 보고 쓰세요.</li>
<li>가이드는 음표를 합성음으로 만든 소리입니다. <b>원래 가수의 성부를 분리한 오디오가 아닙니다.</b></li>
<li><b>성부 음원 분리</b>(실험, v0.7.5, <b>화음 &gt; 음원 분리</b>): 고른 구간의 보컬을 신경망으로 나눠 추정 성부마다 듣고 WAV로 저장합니다.
모델 관리에서 직접 받은 폴더 두 개(<b>PQ-STFT 성부 채보기</b>, <b>VESPA 분리 헤드</b>)를 고르고 PyTorch를 설치해야 켜집니다. linear 폴더로 대신할 수 없습니다.
가중치는 <b>비상업용(CC BY-NC 4.0)</b>이며 앱이 내려받지 않습니다. 슬롯 번호는 가수 이름이나 인원이 아닙니다.<br>
[이 성부 다시 채보]의 결과는 따로 보관됩니다. 고른 성부에만, 바뀔 내용을 본 뒤 반영합니다. 실제 노래에서 분리 품질은 재지 못했습니다.
합성 자료에서는 성부가 엇갈리거나 같은 음·옥타브로 겹칠 때 자주 섞였고, 30초마다 이은 자리에서 딱 소리가 났습니다. 들어 보고 쓰세요.<br>
<b>30초 경계 클릭 고치기</b>(실험, v0.7.5.2): 이은 자리에서 튀는 슬롯만 앞뒤 23ms 안에서 다시 써 <b>경계 보정본</b>을 따로 만듭니다. 원본 파형·음표·가사는 그대로이고 모델을 다시 돌리지 않습니다.
[B 듣기]로 견줘 보고, 쓰려면 결과 목록에서 경계 보정본을 고르세요. 고치지 못한 자리는 원본 그대로 두고 이유를 적습니다. 합성 음원으로만 확인했습니다.</li>
<li><b>성부별 가사</b>(v0.7.6): <b>화음 &gt; 가사 인식</b>에서 성부를 고르고 [이 소리 듣기]로 확인한 뒤 [초안 만들기]를 누릅니다. 성부를 나눈 결과(음원 분리)가 있어야 합니다.
있는 글자는 그대로 두고 시간만 찾으려면 작업을 '기존 가사 시간 맞추기'로 바꾸세요. 결과는 초안으로만 남고, 고른 줄만 [고른 줄을 작업본에 넣기]로 들어갑니다. Ctrl+Z 한 번으로 돌아옵니다.
빠진 말과 지어낸 말이 모두 나올 수 있으니 들어 보고 고르세요. 실제 노래의 정확도는 재지 못했습니다.<br>
<b>화음 &gt; 성부 가사</b>에서는 모델 없이 직접 입력하고, 음표에 잇고, 발음을 고치고, 잠급니다. 직접 입력하거나 잠근 것은 다시 인식해도 바뀌지 않습니다.</li>
<li><b>분리한 WAV와 가이드 WAV는 다릅니다.</b> 이름이 <b>_separated.wav</b>나 <b>_separated_fixed.wav</b>(경계 보정본)로 끝나면 녹음에서 나눈 소리이고, <b>_guide.wav</b>로 끝나면 음표로 만든 합성음입니다.
분리하지 못했다고 가이드로 바꿔 넣지 않습니다.</li>
<li>내보내기 &gt; 화음 성부 내보내기: 성부별 또는 한 파일에 여러 트랙. MIDI·USTX·UFData·MusicXML·JSON·CSV·WAV(합성 가이드).
MIDI·UFData는 단일 보컬과 같은 <b>보컬 합성용 정리</b>(한 음표에 한 음절 등)를 성부마다 따로 할 수 있습니다 (v0.7.4.1).</li>
</ul>
<h3>내보내기 전에 확인하기 (v0.7.4.2)</h3>
<ul>
<li>내보내기 창의 미리보기는 <b>저장할 파일을 만들어 다시 읽은 것</b>입니다. 음표를 그림으로 비교하고, 바뀐 곳을 목록에서 골라 그 자리로 갈 수 있습니다.</li>
<li><b>음표 정리 방식</b>의 처음 값은 0.7.4.1과 같은 기존 방식입니다. '음절·호흡을 보고 정리'를 고르면 확정한 호흡·쉼표를 메우지 않고 고친 음표를 지킵니다.</li>
<li><b>보호 구간 레인</b>: 빈 곳을 끌면 구간이 생깁니다. 자동으로 찾은 호흡은 '후보'이며, 오른쪽 클릭으로 확정하거나 제외합니다.</li>
<li>프리셋과 설정은 [설정 저장]을 누르거나 파일을 내보낼 때 프로젝트에 남습니다. 프로젝트의 음표와 가사는 내보내도 바뀌지 않습니다.</li>
<li><b>음표에 적는 가사</b>(v0.7.6)를 '발음대로'로 바꾸면 USTX·UFData·MIDI·MusicXML에 소리 나는 대로 적습니다. 처음 값은 원문 그대로이고 프로젝트의 원문은 바뀌지 않습니다.</li>
<li>비브라토는 고를 때만 넣습니다. MusicXML에는 넣을 자리가 없어 빠지고, 그 사실이 변경 사항에 나옵니다.</li>
<li>MIDI·UFData가 받는 프로그램에서 같은 소리를 낸다는 뜻은 아닙니다. 짧은 구간을 먼저 불러와 들어 보세요.</li>
<li><b>VOX Factory 악보·WAV 다듬기</b>(실험): 넣을 악보를 저장해 VOX Factory에서 노래를 만들고, 받은 WAV를 고르면 이 프로젝트의 박자와 음높이에 맞춘 새 WAV를 저장합니다.
한 곡을 들으며 맞춘 기능입니다. 받은 WAV와 견줘 듣고 쓰세요.</li>
<li><b>보컬 리버브 제거</b>(실험): 분리한 보컬에서 울림과 뒤에 깔린 코러스를 줄인 새 WAV를 저장하고, 지우기 전과 번갈아 듣습니다. 모델 파일(913MB)은 직접 받아서 고릅니다.
프로젝트의 보컬과 음표는 바뀌지 않습니다. 같은 음으로 겹쳐 부른 코러스는 남습니다. 한 곡으로만 확인했습니다.</li>
</ul>
<h3>저장하면 잃는 것이 있을 때 (v0.7.4.3)</h3>
<ul>
<li>고친 음표가 겹쳐 짧아지거나 음표·가사가 빠질 파일은 저장하지 않고 먼저 묻습니다. [해당 음표로 이동]으로 가서 고치거나,
바뀔 길이를 보고 이번 파일만 줄이는 데 동의할 수 있습니다. 취소하면 원래 있던 파일도 그대로입니다.</li>
<li><b>분석 &gt; 화음 보호 구간 복구…</b>: 0.7.4나 0.7.4.1에서 저장하면 화음 성부의 보호 구간이 사라집니다.
이 버전에서 저장할 때 복구본을 함께 만들어 두며, 다시 열면 빠진 것을 보여 주고 고른 것만 되돌립니다. 그 사이에 고친 음표와 가사는 그대로 둡니다.</li>
</ul>
<h3>아직 없는 기능</h3>
<p>자음·모음 단위 시간은 아직 구현하지 않았습니다. 내보내기 &gt; 보컬 채보·가사 내보내기에서 USTX·UFData·MIDI·MusicXML·JSON·CSV·LRC로 저장합니다(조옮김·곡 음역 표시).
'샘플 데이터 생성'은 오디오 길이만 보고 고정 패턴을 만드는 시험용 기능입니다.</p>"""


def overlap_notice(rows, state_of) -> str:
    """v0.7.0 (명세 15.3): 원본·반주와 악기 트랙이 함께 들리면 같은 소리가 겹친다는 안내. 믹서 설정은 바꾸지 않는다.
    rows: 지금 쓸 수 있는 줄 이름들, state_of: 이름 → {"gain", "mute", "solo"}."""
    names = list(rows)
    st = {n: state_of(n) for n in names}
    solo = [n for n in names if st[n]["solo"]]
    heard = solo if solo else [n for n in names if not st[n]["mute"] and st[n]["gain"] > 0]
    inst = [n for n in heard if n in INSTRUMENT_LABELS]
    base = [n for n in heard if n in ("original", "instrumental")]
    if not inst or not base:
        return ""
    who = " · ".join(ROW_LABELS[n] for n in base + inst)
    return (f"같은 소리가 겹쳐 들립니다 ({who}): {'원본' if 'original' in base else '반주'}에 이미 악기 소리가 들어 있습니다. "
            "믹서 설정은 그대로 두었습니다.")


def local_time(iso: str) -> str:
    """자동 저장본에 적힌 UTC 시각을 이 컴퓨터의 시각으로."""
    from datetime import datetime

    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return str(iso or "모름")


class MainWindow(QMainWindow):
    def __init__(self, recovery_dir: str | None = None, autosave_interval_ms: int = 60_000,
                 projects_root: str | None = None) -> None:
        super().__init__()
        self.settings = QSettings()
        self.doc = ProjectDocument(self)
        self.timeline = TimelineState(self)
        self.runner = TaskRunner(self, max_threads=3)
        self.player = AudioPlayer(self)
        self.session = ProjectSession(self.doc, self.player, self.runner, self.settings, projects_root, self)
        self.cache_meter = CacheMeter(self)
        self.runner.activeCountChanged.connect(lambda _n: self.cache_meter.soon())  # 작업이 캐시를 늘렸을 수 있다
        self.autosave = AutosaveManager(self.doc, recovery_dir, autosave_interval_ms, self)
        self.autosave.failed.connect(lambda why: self.statusBar().showMessage(f"자동 저장을 하지 못했습니다. {why} 지금 작업은 화면에 그대로 있습니다. 1분 뒤에 다시 해 봅니다.", 30_000))
        # 화면 멈춤 감시 (진단용): 이벤트 루프가 0.5초 넘게 멈추면 그때 돌던 작업과 함께 로그 파일에 남긴다.
        # 실제 곡 F6 실행 중 한 번 0.75초 멈춤이 있었고 원인을 찾지 못해, 사용자 PC 로그로 잡으려는 것
        self._stall_clock = QElapsedTimer()
        self._stall_clock.start()
        self.stalls: list[tuple[int, str]] = []
        self._stall_timer = QTimer(self)
        self._stall_timer.setInterval(STALL_TICK_MS)
        self._stall_timer.timeout.connect(self._check_stall)
        self._stall_timer.start()
        from amp.app.stall_monitor import StallMonitor

        # v0.7.0 (명세 14.5): 100ms 이상 멈춤을 마지막 동작·작업 이름과 함께 기록 (보기 → 화면 멈춤 기록). 위 500ms 로그와 별개
        self.ui_stalls = StallMonitor(self)
        self.ui_stalls.start()
        self._time = 0.0
        self._tracked: list[TaskHandle] = []
        self._player_error_shown = False
        self._pending_ui: dict = {}
        self._pending_playback: dict = {}
        self._opened: tuple | None = None  # (프로젝트 폴더, 화면 상태, 재생 상태): 연 직후. 바뀐 것이 없으면 닫을 때 파일을 쓰지 않는다
        self._mute_snapshots: dict[str, dict] = {}  # v0.6.7 묶음 음소거 전 트랙 상태 (다시 누르면 되돌림)

        self._build_central()
        self._build_actions()
        self.lyrics = LyricsController(self)
        self.vocal = VocalDetailController(self)
        self.listening = ListeningController(self)
        self.review = ReviewController(self)
        self.compare = CompareController(self)
        self.exporter = ExportController(self)
        self.model_compare = ModelCompareController(self)
        self.hybrid = HybridController(self, self.model_compare)
        self.hybrid.lane_label.setFixedWidth(KEYBOARD_WIDTH)
        self.hybrid.lane_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hybrid.lane_label.setProperty("role", "secondary")
        self.center_grid.addWidget(self.hybrid.lane_label, 1, 0)
        self.center_grid.addWidget(self.hybrid.lane, 1, 1)
        self.hybrid.lane.hide()
        self.hybrid.lane_label.hide()
        self.song_tabs.addTab(self.review.panel, "검토")
        self.suggest = SuggestionsController(self)
        self.song_tabs.addTab(self.suggest.panel, "교정 제안")
        self.quality = QualityController(self)
        self.song_tabs.addTab(self.quality.panel, "품질")
        for seq, step, text in (("Ctrl+Alt+[", -1, "이전 교정 제안"), ("Ctrl+Alt+]", 1, "다음 교정 제안")):
            act = QAction(text, self)
            act.setShortcut(QKeySequence(seq))
            act.triggered.connect(lambda _c=False, s=step: self.suggest.go(s))
            self.addAction(act)
        self.song_tabs.addTab(self.compare.panel, "악보 비교")
        from amp.app.range_fit_controller import RangeFitController

        self.range_fit = RangeFitController(self)  # v0.8.7 고른 구간의 가사 시각만 다시 맞추기
        self._build_menus()
        self._build_toolbar()
        self.listen_toolbar = self.listening.build_toolbar()
        self._build_statusbar()
        self._build_log_dock()
        from amp.app.bass_controller import BassController

        self.bass = BassController(self)  # v0.6.3 베이스 TAB (오른쪽 탭·베이스 편집 모드)
        from amp.app.instrument_controller import InstrumentController

        self.instruments = InstrumentController(self)  # v0.6.4 악기 소리 (악기 탭)
        from amp.app.vocal_precision_controller import VocalPrecisionController

        self.precision = VocalPrecisionController(self)  # v0.7.0 노래 분석 → 보컬 정밀 (피치 모델 등)
        self._connect()
        from amp.app.harmony_controller import HarmonyController

        self.harmony = HarmonyController(self)  # v0.7.4 화음 구간 (성부별 피아노 롤). '화음' 탭은 처음 열 때 붙는다
        from amp.app.protect_controller import ProtectController
        from amp.app.protect_recovery_dialog import ProtectRecovery

        self.protect = ProtectController(self)  # v0.7.4.2 보호 구간 (호흡·쉼표). 메인 보컬과 화음 성부가 함께 쓴다
        self.protect_recovery = ProtectRecovery(self)  # v0.7.4.3 구버전이 버린 화음 보호 구간 되돌리기
        self.menu_analysis.addAction(self.protect_recovery.act)
        from amp.app.take_recovery_dialog import TakeRecovery

        self.take_recovery = TakeRecovery(self)  # v0.7.5.1 구버전이 재채보 결과를 구간 전체에 반영해 사라진 음표 되돌리기
        self.menu_analysis.addAction(self.take_recovery.act)
        self.menu_lanes.addAction(self.protect.act_lane)
        self.view.extend_menu = self.fill_roll_menu
        privacy.watch(self, MainWindow.private_texts)  # v0.8.6 로그에서 가릴 가사
        self.inspector.analysis.set_settings(AnalysisSettings.from_dict(self._stored_settings()))
        self._set_model_files(self._stored_model_files())
        self.lite = lite_mode()
        self._setup_pronunciation()
        saved_lanes = [k for k in str(self.settings.value("view/analysis_lanes", "") or "").split(",") if k]
        for k, a in self.lane_actions.items():  # v0.7.0 분석 레인: 처음에는 모두 꺼짐, 켠 줄은 다음 실행에도
            a.blockSignals(True)
            a.setChecked(k in saved_lanes)
            a.blockSignals(False)
        self._apply_analysis_lanes()
        self.analysis_lane.seekRequested.connect(self.seek)
        if self.lite:
            self._apply_lite()
        self._update_title()
        self._update_actions()
        self._sync_tempo_widgets()
        self._refresh_tracks()
        from amp.app import qt_korean
        from amp.app.guide_controller import GuideController
        from amp.app.widgets.fold import scrollable

        qt_korean.install()
        for tabs in (self.song_tabs, self.instrument_tabs):
            for i in range(tabs.count()):
                scrollable(tabs.widget(i))  # 낮은 화면에서 창이 화면보다 커지던 까닭 (최소 높이 816)
        self.guide = GuideController(self)  # v0.9.0 시작 화면, 다음 할 일, 듣는 것과 고치는 것
        self.start_page = self.guide.page
        self.guide.build_menu(self.view_menu, self.listen_toolbar)
        self.resize(1440, 860)
        geometry = self.settings.value("window/geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)
        sizes = self.settings.value("window/splitter")
        if sizes:
            self.splitter.setSizes([int(x) for x in sizes])
        self.guide.fit_window()

    def private_texts(self) -> list[str]:
        """지금 연 프로젝트의 가사. 로그가 이 글을 가린다."""
        out = privacy.lyric_texts(self.doc.lyrics)
        state = self.harmony.state
        for r in state.regions if state is not None else ():
            for v in r.voices:
                out += privacy.lyric_texts(v.lyrics)
        return out

    # --- 화면 구성 ----------------------------------------------------------------

    def _build_central(self) -> None:
        self.view = PianoRollView(self.doc, self.timeline)
        self.ruler = TimeRuler(self.timeline, lambda: self.doc.score.tempo)
        self.waveform = WaveformView(self.timeline)
        self.spectrogram = SpectrogramView(self.timeline)
        self.keyboard = PianoKeyboard(self.view, self.view.mapper)
        corner = QLabel("시간")
        corner.setFixedWidth(KEYBOARD_WIDTH)
        corner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        corner.setProperty("role", "secondary")
        self.wave_label = QLabel("파형")
        self.wave_label.setFixedWidth(KEYBOARD_WIDTH)
        self.wave_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.wave_label.setProperty("role", "secondary")

        center = QWidget()
        grid = QGridLayout(center)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(0)
        grid.addWidget(corner, 0, 0)
        grid.addWidget(self.ruler, 0, 1)
        # 1행: v0.6 Hybrid 구간 레인 (컨트롤러를 만든 뒤 넣는다)
        self.center_grid = grid
        grid.addWidget(self.wave_label, 2, 0)
        grid.addWidget(self.waveform, 2, 1)
        # STEP 5: 스펙트로그램 레인 (보기 > 파형·스펙트로그램). 같은 시간축, 아래 가장자리를 끌어 높이 조절
        self.spec_label = QLabel("스펙트로\n그램")
        self.spec_label.setFixedWidth(KEYBOARD_WIDTH)
        self.spec_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.spec_label.setProperty("role", "secondary")
        self.spec_label.setWordWrap(True)
        grid.addWidget(self.spec_label, 3, 0)
        grid.addWidget(self.spectrogram, 3, 1)
        self.spectrogram.setVisible(False)
        self.spec_label.setVisible(False)
        grid.addWidget(self.keyboard, 4, 0)
        grid.addWidget(self.view, 4, 1)
        # 가사 레인 (명세 5장: 피아노 롤 아래 '가사·음절 정렬 영역'). 파형·피아노 롤과 같은 시간축
        self.lyric_label = QLabel("가사")
        self.lyric_label.setFixedWidth(KEYBOARD_WIDTH)
        self.lyric_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lyric_label.setProperty("role", "secondary")
        self.lyric_lane = LyricLane(self.doc, self.timeline)
        grid.addWidget(self.lyric_label, 5, 0)
        grid.addWidget(self.lyric_lane, 5, 1)
        from amp.app.widgets.analysis_lane import AnalysisLane

        # v0.7.0 분석 레인 (비브라토·호흡·발성 경계). 처음에는 모두 꺼 둔다 (보기 → 분석 레인)
        self.analysis_lane_label = QLabel("분석")
        self.analysis_lane_label.setFixedWidth(KEYBOARD_WIDTH)
        self.analysis_lane_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.analysis_lane_label.setProperty("role", "secondary")
        self.analysis_lane = AnalysisLane(self.timeline)
        grid.addWidget(self.analysis_lane_label, 6, 0)
        grid.addWidget(self.analysis_lane, 6, 1)
        self.analysis_lane.hide()
        self.analysis_lane_label.hide()
        grid.setRowStretch(4, 1)
        grid.setColumnStretch(1, 1)

        self.tracks = TrackPanel()
        self.inspector = Inspector()
        self.lyrics_panel = LyricsPanel()
        # v0.6.4: 오른쪽 탭을 두 단계로 묶는다. 속성·분석 / 노래 분석(가사·검토·교정 제안·품질·악보 비교) / 악기
        self.right_tabs = QTabWidget()
        self.right_tabs.setDocumentMode(True)
        self.right_tabs.addTab(self.inspector, "속성·분석")
        self.song_tabs = QTabWidget()
        self.song_tabs.setDocumentMode(True)
        self.song_tabs.addTab(self.lyrics_panel, "가사")
        self.right_tabs.addTab(self.song_tabs, "노래 분석")
        self.instrument_tabs = QTabWidget()
        self.instrument_tabs.setDocumentMode(True)
        self.right_tabs.addTab(self.instrument_tabs, "악기")
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.addWidget(self.tracks)
        self.splitter.addWidget(center)
        self.splitter.addWidget(self.right_tabs)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([250, 900, 380])
        self.splitter.setChildrenCollapsible(False)
        self.setCentralWidget(self.splitter)

    def _action(self, text: str, slot, shortcut=None, checkable: bool = False, checked: bool = False,
                icon_name: str | None = None) -> QAction:
        a = QAction(text, self)
        if icon_name:
            a.setIcon(icon(icon_name))
        if shortcut is not None:
            if isinstance(shortcut, (list, tuple)):
                a.setShortcuts([QKeySequence(s) for s in shortcut])
            else:
                a.setShortcut(QKeySequence(shortcut))
        a.triggered.connect(lambda *_a, t=text: self.ui_stalls.note_action(t))  # 멈춤 기록의 '마지막 동작'
        if checkable:
            a.setCheckable(True)
            a.setChecked(checked)
            a.toggled.connect(slot)
        else:
            a.triggered.connect(slot)
        return a

    def _build_actions(self) -> None:
        A = self._action
        self.act_new = A("새 프로젝트 (오디오 열기)…", self.open_audio_dialog, QKeySequence.StandardKey.Open, icon_name="file-audio")
        self.act_open_project = A("프로젝트 열기…", self.open_project_dialog, "Ctrl+Shift+O", icon_name="folder-open")
        self.act_save = A("프로젝트 저장", self.save, QKeySequence.StandardKey.Save, icon_name="save")
        self.act_save_as = A("다른 이름으로 저장…", self.save_as, "Ctrl+Shift+S")
        self.act_keep_copy = A("원본 보존 사본 만들기…", self.keep_copy)
        self.act_keep_copy.setToolTip("저장된 프로젝트를 한 바이트도 고치지 않고 다른 폴더에 복사합니다. 구버전에서 열기 전에 남겨 두세요")
        self.act_open_folder = A("프로젝트 폴더 열기", self.open_project_folder, icon_name="folder")
        self.act_relink = A("원본 다시 연결…", self.relink_audio_dialog, icon_name="link")
        self.act_change_root = A("기본 프로젝트 위치 변경…", self.change_projects_root)
        self.act_quit = A("종료", self.close, "Ctrl+Q")

        # v0.6.3: 보컬 문서와 베이스 문서의 실행 취소 기록을 묶고, 보이는 피아노 롤 쪽 기록을 쓴다
        self.undo_group = QUndoGroup(self)
        self.undo_group.addStack(self.doc.undo_stack)
        self.undo_group.setActiveStack(self.doc.undo_stack)
        self.act_undo = self.undo_group.createUndoAction(self, "실행 취소")
        self.act_undo.setShortcut(QKeySequence.StandardKey.Undo)
        self.act_undo.setIcon(icon("undo-2"))
        self.act_redo = self.undo_group.createRedoAction(self, "다시 실행")
        self.act_redo.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        self.act_redo.setIcon(icon("redo-2"))
        self.act_delete = A("삭제", self.delete_selected, [QKeySequence.StandardKey.Delete, "Backspace"], icon_name="trash-2")
        self.act_split = A("재생 위치에서 분할", self.split_selected_at_playhead, "Ctrl+E", icon_name="scissors")
        from amp.app.syllable_actions import SPLIT_SCOPES, split_notes

        self.split_syllable_actions = {k: A(text, lambda _on=False, k=k: split_notes(self, k)) for k, text in SPLIT_SCOPES.items()}  # v0.7.4.2
        self.act_merge = A("선택한 음표 병합", self.merge_selected, "Ctrl+M", icon_name="merge")
        self.act_select_all = A("모두 선택", self.select_all, QKeySequence.StandardKey.SelectAll)
        self.act_revert = A("분석 원본으로 되돌리기", self.revert_to_analysis, icon_name="rotate-ccw")

        self.act_analyze = A("보컬 분석 실행", self.run_analysis, "F5", icon_name="wand-sparkles")
        self.act_redetect = A("음표만 다시 검출", self.redetect_notes, "Shift+F5", icon_name="refresh-cw")
        self.act_reseparate = A("보컬 분리 다시 실행", self.reseparate)
        self.act_import_stems = A("외부 분리 결과 가져오기…", self.import_stems_dialog, icon_name="file-audio")
        self.act_cancel_analysis = A("분석 취소", self.session.cancel_analysis, icon_name="x")
        self.act_clear_cache = A("캐시 비우기", self.clear_cache)
        self.act_compare_runs = A("최근 두 실행 비교 보고서", self.compare_recent_runs)
        self.act_no_vocal = A("보컬 없는 구간…", self.edit_no_vocal_ranges)
        self.act_pitch_regions = A("피치 다시 찾기 구간 (겹친 목소리)…", self.edit_pitch_regions)
        self.act_probe = A("GPU 확인", self.probe_gpu, icon_name="cpu")
        self.act_sample = A("샘플 데이터 생성 (시험용, 실제 분석 아님)", self.run_sample_analysis)
        self.act_analysis_select = A("분석 선택…", self.choose_analysis, "Ctrl+F5")  # v0.7.0
        self.act_analysis_export = A("분석 결과 내보내기 (JSON·CSV·TXT·PNG·구간 WAV)…", self.export_analysis)
        self.act_validation = A("검증 자료 만들기…", self.edit_validation)
        self.act_models = A("모델 관리…", self.show_model_manager)
        self.act_ui_stalls = A("화면 멈춤 기록…", self.show_ui_stalls)
        self.lane_actions = {}
        from amp.app.widgets.analysis_lane import ROWS as LANE_ROWS

        for key, label in LANE_ROWS:
            self.lane_actions[key] = A(f"{label} 레인", lambda _on=False: self._apply_analysis_lanes(), checkable=True)

        self.act_export = A("오디오 내보내기…", lambda: self.export_dialog([]), "Ctrl+Shift+E", icon_name="download")

        self.act_play = A("재생", self.toggle_play, "Space", icon_name="play")
        self.act_stop = A("정지", self.stop, "Esc", icon_name="square")
        self.act_home = A("처음으로", lambda: self.seek(0.0), "Home", icon_name="skip-back")

        self.act_zoom_in = A("가로 확대", lambda: self.timeline_view().zoom_time(1.25), ["Ctrl+=", "Ctrl++"], icon_name="zoom-in")
        self.act_zoom_out = A("가로 축소", lambda: self.timeline_view().zoom_time(0.8), "Ctrl+-", icon_name="zoom-out")
        self.act_zoom_fit = A("전체 보기", lambda: self.timeline_view().zoom_to_fit(), "Ctrl+0", icon_name="maximize-2")
        self.act_bass_analyze = A("베이스 분석 (TAB)", lambda: self.bass.analyze(), "F8", icon_name="wand-sparkles")
        self.act_bass_edit = A("베이스 편집 모드", lambda on: self.bass.set_active(on), "Ctrl+Shift+B", checkable=True)
        self.act_bass_gp5 = A("베이스 TAB 내보내기 (GP5)…", lambda: self.bass.export_gp5())
        self.act_bass_text = A("베이스 TAB 내보내기 (텍스트)…", lambda: self.bass.export_text())
        self.act_bass_audio = A("베이스 소리 내보내기 (WAV·MP3)…", lambda: self.bass.export_audio())
        self.act_show_notes = A("음표 표시", self._show_notes, checkable=True, checked=True)
        self.act_show_curve = A("피치 곡선 표시", self._show_curve, checkable=True, checked=True)
        self.act_follow = A("재생 위치 따라가기", self._set_follow, checkable=True, checked=True)
        self.act_help = A("조작법 및 구현 현황", self.show_help, "F1", icon_name="info")
        self.act_about = A("정보", self.show_about)
        self.act_addons = A(f"{ADDONS_MENU}…", self.open_addons)
        self.act_addons.setVisible(install_bundled())  # Setup.exe로 설치한 판에만 (저장소 판은 .bat·셸 스크립트)

    def _build_menus(self) -> None:
        mb = self.menuBar()
        m = mb.addMenu("프로젝트(&P)")
        self.menu_project = m
        m.addAction(self.act_new)
        m.addAction(self.act_open_project)
        self.recent_menu = m.addMenu("최근 프로젝트")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        m.addSeparator()
        for a in (self.act_save, self.act_save_as, self.act_keep_copy, None, self.act_open_folder, self.act_relink, self.act_change_root,
                  None, self.act_quit):
            m.addSeparator() if a is None else m.addAction(a)
        m = mb.addMenu("편집(&E)")
        m.aboutToShow.connect(self._update_actions)  # 가사나 반복 구간만 바뀌면 선택이 그대로라 상태가 갱신되지 않는다
        for a in (self.act_undo, self.act_redo, None, self.act_delete, self.act_split, self.act_merge, None,
                  self.act_select_all, None, self.act_revert):
            m.addSeparator() if a is None else m.addAction(a)
            if a is self.act_split:
                sub = m.addMenu("음절마다 나누기")
                sub.addActions(list(self.split_syllable_actions.values()))
        m = mb.addMenu("재생(&L)")
        for a in (self.act_play, self.act_stop, self.act_home):
            m.addAction(a)
        self.menu_play = m
        m = mb.addMenu("분석(&A)")
        self.menu_analysis = m
        for a in (self.act_analyze, self.act_analysis_select, self.act_redetect, self.act_reseparate, self.act_import_stems,
                  self.act_cancel_analysis, None, self.act_no_vocal, self.act_pitch_regions, self.act_compare_runs,
                  self.act_probe, self.act_models, self.act_clear_cache, None, self.act_validation, self.act_sample, None,
                  self.act_bass_analyze, self.act_bass_edit):
            m.addSeparator() if a is None else m.addAction(a)
        self.model_compare.build_menu(m)
        self.hybrid.build_menu(m)
        self.lyrics.build_menu(mb)
        m = mb.addMenu("내보내기(&X)")
        self.menu_export = m
        m.addAction(self.act_export)
        m.addAction(self.exporter.act)
        m.addAction(self.exporter.act_vox)
        m.addAction(self.exporter.act_dry)
        m.addAction(self.act_analysis_export)
        m.addSeparator()
        m.addAction(self.act_bass_gp5)
        m.addAction(self.act_bass_text)
        m.addAction(self.act_bass_audio)
        m = mb.addMenu("보기(&V)")
        for a in (self.act_zoom_in, self.act_zoom_out, self.act_zoom_fit, None, self.act_show_notes,
                  self.act_show_curve, self.act_follow):
            m.addSeparator() if a is None else m.addAction(a)
        self.listening.build_menu(self.menu_play, m)
        self.compare.build_menu(self.menu_project, m)
        m.addSeparator()
        self.vocal.build_menu(m, self.lyrics.menu)
        lanes = self.menu_lanes = m.addMenu("분석 레인")
        for a in self.lane_actions.values():
            lanes.addAction(a)
        self.view_menu = m
        m = mb.addMenu("도움말(&H)")
        m.addAction(self.act_help)
        m.addAction(self.act_ui_stalls)
        m.addAction(self.act_addons)
        m.addAction(self.act_about)

    def _build_toolbar(self) -> None:
        tb = self.addToolBar("도구")
        self.main_toolbar = tb
        tb.setObjectName("main")
        tb.setMovable(False)
        tb.setIconSize(ICON_SIZE)
        self.project_label = QLabel("프로젝트 없음")
        self.project_label.setObjectName("panelTitle")
        self.project_label.setMinimumWidth(90)
        self.project_label.setMaximumWidth(220)
        tb.addWidget(self.project_label)
        for a in (self.act_new, self.act_open_project, self.act_save, self.act_open_folder):
            tb.addAction(a)
        self.analyze_button = QToolButton()  # v0.9.0: 맨 끝에 있어 창 폭 1440에서도 넘침 메뉴로 밀리던 것을 앞으로
        self.analyze_button.setDefaultAction(self.act_analyze)
        self.analyze_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.analyze_button.setProperty("primary", True)
        self.analyze_button.setIcon(icon("wand-sparkles", T.BG_PRIMARY))
        tb.addWidget(self.analyze_button)
        tb.addSeparator()
        for a in (self.act_home, self.act_play, self.act_stop):
            tb.addAction(a)
        self.time_label = QLabel()
        self.time_label.setObjectName("timecode")
        self.time_label.setMinimumWidth(300)
        tb.addWidget(self.time_label)
        tb.addSeparator()
        tb.addWidget(QLabel(" BPM "))
        self.bpm_spin = QDoubleSpinBox()
        self.bpm_spin.setRange(MIN_BPM, MAX_BPM)
        self.bpm_spin.setDecimals(2)
        self.bpm_spin.setKeyboardTracking(False)
        self.bpm_spin.valueChanged.connect(self._on_bpm_changed)
        tb.addWidget(self.bpm_spin)
        self.bpm_state = QLabel()
        self.bpm_state.setProperty("role", "secondary")
        tb.addWidget(self.bpm_state)
        self.bpm_double = QToolButton()
        self.bpm_double.setText("×2")
        self.bpm_double.setToolTip("BPM 두 배 (추정이 절반으로 나왔을 때)")
        self.bpm_double.clicked.connect(lambda: self._scale_bpm(2.0))
        self.bpm_half = QToolButton()
        self.bpm_half.setText("½")
        self.bpm_half.setToolTip("BPM 절반 (추정이 두 배로 나왔을 때)")
        self.bpm_half.clicked.connect(lambda: self._scale_bpm(0.5))
        tb.addWidget(self.bpm_double)
        tb.addWidget(self.bpm_half)
        tb.addWidget(QLabel(" 첫 박 "))
        self.beat_offset = QDoubleSpinBox()
        self.beat_offset.setRange(0.0, 10.0)
        self.beat_offset.setDecimals(3)
        self.beat_offset.setSingleStep(0.01)
        self.beat_offset.setSuffix(" s")
        self.beat_offset.setKeyboardTracking(False)
        self.beat_offset.setToolTip("박자선 위치를 맞춥니다 (마디 첫 박은 자동으로 판정하지 않습니다)")
        self.beat_offset.valueChanged.connect(self._on_offset_changed)
        tb.addWidget(self.beat_offset)
        sig = QLabel(" 4/4 ")
        sig.setToolTip("박자는 4/4로 가정합니다")
        tb.addWidget(sig)
        self.snap_combo = QComboBox()
        self.snap_combo.setToolTip("격자 (스냅 단위)")
        for label, value in SNAP_CHOICES:
            self.snap_combo.addItem(label, value)
        self.snap_combo.setCurrentIndex(3)
        self.snap_combo.currentIndexChanged.connect(lambda _i: self._set_snap(float(self.snap_combo.currentData())))
        tb.addSeparator()
        self.compare_button = QToolButton()
        self.compare_button.setDefaultAction(self.model_compare.act_mode)
        self.compare_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self._compare_tb = tb.addWidget(self.compare_button)
        self.hybrid_button = QToolButton()
        self.hybrid_button.setDefaultAction(self.hybrid.act_mode)
        self.hybrid_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self._hybrid_tb = tb.addWidget(self.hybrid_button)
        self._update_time_label(0.0)

    def _build_statusbar(self) -> None:
        sb = self.statusBar()
        self.selection_label = QLabel()
        self.hover_label = QLabel()
        self.hover_label.setFont(theme.mono_font(12))
        self.analysis_label = QLabel()
        legend = self.legend = QLabel("음표: ■ 원본  ▧ 수정(점선·삼각)  □ 추가(+)  ┄ 장식음   피치 곡선: ━")
        legend.setToolTip("원본·수정·추가는 테두리와 표식으로도 구분합니다")
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFixedWidth(200)
        self.progress.setTextVisible(False)
        self.progress.hide()
        self.progress_label = QLabel()
        self.progress_label.hide()
        self.cancel_button = QToolButton()
        self.cancel_button.setText("취소")
        self.cancel_button.setIcon(icon("x", size=14))
        self.cancel_button.clicked.connect(self._cancel_tracked)
        self.cancel_button.hide()
        self.log_button = QToolButton()
        self.log_button.setText("로그")
        self.log_button.setCheckable(True)
        sb.addWidget(self.selection_label, 1)
        sb.addWidget(self.hover_label)
        sb.addPermanentWidget(self.progress_label)
        sb.addPermanentWidget(self.progress)
        sb.addPermanentWidget(self.cancel_button)
        sb.addPermanentWidget(legend)
        sb.addPermanentWidget(self.analysis_label)
        sb.addPermanentWidget(self.log_button)

    def _build_log_dock(self) -> None:
        self.log_panel = LogPanel()
        self.log_panel.attach()
        self.log_dock = QDockWidget("로그", self)
        self.log_dock.setObjectName("log")
        self.log_dock.setWidget(self.log_panel)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.log_dock)
        self.log_dock.hide()
        self.log_button.toggled.connect(self.log_dock.setVisible)
        self.log_dock.visibilityChanged.connect(self.log_button.setChecked)
        self.view_menu.addSeparator()
        self.view_menu.addAction(self.log_dock.toggleViewAction())

    def _connect(self) -> None:
        self.player.positionChanged.connect(self._on_position)
        self.player.stateChanged.connect(self._on_player_state)
        self.player.errorOccurred.connect(self._on_player_error)
        self.ruler.seekRequested.connect(self.seek)
        self.waveform.seekRequested.connect(self.seek)
        self.view.selectionInfoChanged.connect(self.selection_label.setText)
        self.view.hoverInfoChanged.connect(self.hover_label.setText)
        self.view.roll.selectionChanged.connect(self._on_selection_changed)
        self.view.editFailed.connect(self._show_status_error)
        self.doc.dirtyChanged.connect(self._update_title)
        self.doc.filePathChanged.connect(self._update_title)
        self.doc.projectReset.connect(self._on_project_reset)
        self.doc.analysisChanged.connect(self._on_analysis_changed)
        self.doc.tempoChanged.connect(self._sync_tempo_widgets)
        self.doc.notesReplaced.connect(lambda *_: self._on_selection_changed())
        self.doc.notesReplaced.connect(lambda *_: self.listening.notes_changed())
        self.doc.analysisChanged.connect(self.listening.notes_changed)
        self.doc.analysisChanged.connect(lambda: self.listening.set_lane_mode(self.listening.lane_mode))
        self.doc.projectReset.connect(self.listening.notes_changed)
        self.waveform.regionSelected.connect(lambda a, b: self.listening.set_region(a, b, enable=True))
        self.spectrogram.seekRequested.connect(self.seek)
        self.view.notePreviewRequested.connect(self.listening.preview_pitch)
        self.view.roll.selectionChanged.connect(self.compare.show_selected)
        self.session.tracksChanged.connect(self.review.schedule)
        self.session.closed.connect(self.spectrogram.forget)

        s = self.session
        s.opened.connect(self._on_session_opened)
        s.audioReady.connect(self._on_audio_ready)
        s.tracksChanged.connect(self._refresh_tracks)
        s.originalChanged.connect(self._refresh_project_panel)
        s.message.connect(lambda text, ms: self.statusBar().showMessage(text, ms))
        s.error.connect(self._show_error)
        s.notice.connect(lambda title, text: QMessageBox.information(self, title, text))
        s.analysisReady.connect(self._on_analysis_ready)
        s.stemsImported.connect(self._on_stems_imported)
        s.busyChanged.connect(lambda _b: self._update_actions())
        s.taskStarted.connect(self._track)

        for row in self.tracks.rows.values():
            row.soloToggled.connect(lambda name, on: (self.player.set_track_state(name, solo=on), self._sync_group_mutes()))
            row.muteToggled.connect(lambda name, on: (self.player.set_track_state(name, mute=on), self._sync_group_mutes()))
            row.volumeChanged.connect(lambda name, g: self.player.set_track_state(name, gain=g))
            row.exportRequested.connect(lambda name: self.export_dialog([name]))
            row.revealRequested.connect(self.reveal_track)
            row.selected.connect(self._show_track_waveform)
        self.tracks.groupMuteToggled.connect(self._on_group_mute)
        self.doc.projectReset.connect(self._mute_snapshots.clear)
        self.tracks.open_folder.clicked.connect(self.open_project_folder)
        self.tracks.relink.clicked.connect(self.relink_audio_dialog)

        a = self.inspector.analysis
        a.runRequested.connect(self.run_analysis)
        a.redetectRequested.connect(self.redetect_notes)
        a.reseparateRequested.connect(self.reseparate)
        a.clearCacheRequested.connect(self.clear_cache)
        self.cache_meter.changed.connect(a.set_cache_size)
        a.probeRequested.connect(self.probe_gpu)
        a.noVocalEditRequested.connect(self.edit_no_vocal_ranges)
        a.pitchRegionsEditRequested.connect(self.edit_pitch_regions)
        a.modelFilesRequested.connect(self.choose_model_files)
        a.settingsChanged.connect(self._on_analysis_settings_changed)
        self.view.noVocalRangeRequested.connect(self.mark_no_vocal)

    # --- 상태 갱신 ----------------------------------------------------------------

    def _stored_settings(self) -> dict:
        v = self.settings.value(SETTINGS_KEY)
        return v if isinstance(v, dict) else {}

    def _update_title(self, *_args) -> None:
        folder = self.session.folder
        name = folder.name if folder else "프로젝트 없음"
        self.setWindowTitle(f"{name}[*] - {APP_DISPLAY_NAME}" + (" (가벼운 모드)" if getattr(self, "lite", False) else ""))
        self.setWindowModified(self.doc.is_dirty)
        self.project_label.setText(f"{name}{' •' if self.doc.is_dirty else ''}")
        self.project_label.setToolTip("저장하지 않은 변경이 있습니다" if self.doc.is_dirty else "저장됨")

    # --- 오른쪽 탭 (v0.6.4 두 단계) ------------------------------------------------

    def show_side_panel(self, widget) -> None:
        """오른쪽 패널을 보이게 한다. 묶음 탭(노래 분석·악기) 안에 있으면 바깥 탭도 함께 고른다."""
        if hasattr(self, "guide"):
            self.guide.reveal()
        for i in range(self.right_tabs.count()):
            page = self.right_tabs.widget(i)
            if page is widget:
                self.right_tabs.setCurrentIndex(i)
                return
            if isinstance(page, QTabWidget) and page.indexOf(widget) >= 0:
                page.setCurrentWidget(widget)
                self.right_tabs.setCurrentIndex(i)
                return

    def side_panel(self):
        """지금 보이는 오른쪽 패널 (묶음 탭이면 그 안에서 고른 패널)."""
        page = self.right_tabs.currentWidget()
        return page.currentWidget() if isinstance(page, QTabWidget) else page

    def _side_path(self) -> list[str]:
        i = self.right_tabs.currentIndex()
        path = [self.right_tabs.tabText(i)]
        page = self.right_tabs.widget(i)
        if isinstance(page, QTabWidget):
            path.append(page.tabText(page.currentIndex()))
        return path

    def _show_side_path(self, path) -> None:
        outer = {self.right_tabs.tabText(i): i for i in range(self.right_tabs.count())}
        names = [str(p) for p in path or ()]
        if names and names[-1] not in outer:  # 안쪽 탭 이름만 있어도 찾는다 (이전 버전 저장값)
            for i in range(self.right_tabs.count()):
                page = self.right_tabs.widget(i)
                if isinstance(page, QTabWidget):
                    for j in range(page.count()):
                        if page.tabText(j) == names[-1]:
                            page.setCurrentIndex(j)
                            self.right_tabs.setCurrentIndex(i)
                            return
        if names and names[0] in outer:
            self.right_tabs.setCurrentIndex(outer[names[0]])
            page = self.right_tabs.widget(outer[names[0]])
            if isinstance(page, QTabWidget) and len(names) > 1:
                for j in range(page.count()):
                    if page.tabText(j) == names[1]:
                        page.setCurrentIndex(j)

    def roll_view(self):
        """지금 편집하는 피아노 롤 (보컬, v0.6.3 베이스 편집 모드의 베이스, v0.7.4 화음의 고른 성부)."""
        bass, harmony = getattr(self, "bass", None), getattr(self, "harmony", None)
        if harmony is not None and harmony.active and harmony.view is not None:
            return harmony.view
        return bass.view if bass is not None and bass.active else self.view

    def roll_doc(self):
        bass, harmony = getattr(self, "bass", None), getattr(self, "harmony", None)
        if harmony is not None and harmony.active and harmony.doc is not None:
            return harmony.doc
        return bass.doc if bass is not None and bass.active else self.doc

    def timeline_view(self):
        """가로 위치·배율을 움직이는 뷰. 화음 나눠 보기에서는 편집하는 뷰와 다를 수 있다."""
        harmony = getattr(self, "harmony", None)
        return harmony.timeline_view() if harmony is not None and harmony.active else self.roll_view()

    def _set_snap(self, beats: float) -> None:
        self.view.set_snap_beats(beats)
        if hasattr(self, "harmony"):
            self.harmony.set_snap(beats)

    def _show_notes(self, on: bool) -> None:
        self.view.roll.set_notes_visible(on)
        if hasattr(self, "harmony"):
            self.harmony.set_layers_visible(notes=on)

    def _show_curve(self, on: bool) -> None:
        self.view.roll.curve_item.setVisible(on)
        if hasattr(self, "harmony"):
            self.harmony.set_layers_visible(curve=on)

    def _update_actions(self) -> None:
        n_sel = len(self.roll_view().selected_ids())
        has_audio = self.session.audio is not None
        is_open = self.session.is_open
        busy = self.session.busy
        has_pitch = self.doc.project.analysis is not None and self.doc.project.analysis.pitch_curve is not None
        self.act_delete.setEnabled(n_sel > 0)
        self.act_split.setEnabled(n_sel > 0)
        self.act_merge.setEnabled(n_sel >= 2)
        lyr = not self.roll_doc().lyrics.is_empty
        for k, a in self.split_syllable_actions.items():
            a.setEnabled(lyr and (k != "selected" or n_sel > 0) and (k != "loop" or self.player.loop_region is not None))
        self.act_revert.setEnabled(self.doc.project.analysis is not None)
        self.act_analyze.setEnabled(has_audio and is_open and not busy)
        self.act_reseparate.setEnabled(has_audio and is_open and not busy)
        self.act_import_stems.setEnabled(has_audio and is_open and not busy)
        self.model_compare.update_actions(has_audio, is_open, busy)
        self.hybrid.update_actions(has_audio, is_open, busy)
        self.act_redetect.setEnabled(has_pitch and not busy)
        self.act_sample.setEnabled(has_audio and not busy)
        self.act_cancel_analysis.setEnabled(busy)
        self.act_play.setEnabled(has_audio)
        self.act_stop.setEnabled(has_audio)
        for a in (self.act_save, self.act_save_as, self.act_keep_copy, self.act_open_folder, self.act_clear_cache, self.act_export,
                  self.act_compare_runs, self.act_no_vocal, self.act_pitch_regions):
            a.setEnabled(is_open)
        self.act_relink.setEnabled(is_open and self.session.folder.meta.original.mode == "link")
        panel = self.inspector.analysis
        panel.run.setEnabled(self.act_analyze.isEnabled())
        panel.redetect.setEnabled(self.act_redetect.isEnabled())
        panel.reseparate.setEnabled(self.act_reseparate.isEnabled())
        panel.clear_cache.setEnabled(is_open)
        self.cache_meter.watch(self.session.folder.paths.cache if is_open else None)  # 용량은 화면 밖에서 잰다
        if hasattr(self, "lyrics"):
            self.lyrics.update_actions()
        if hasattr(self, "instruments"):
            self.instruments.update_actions()
        if hasattr(self, "bass"):
            self.act_bass_analyze.setEnabled(has_audio and is_open and not busy)
            self.bass.panel.analyze.setEnabled(self.act_bass_analyze.isEnabled())
            has_bass = bool(self.bass.doc.score.notes())
            self.act_bass_gp5.setEnabled(has_bass)
            self.act_bass_text.setEnabled(has_bass)
            self.act_bass_audio.setEnabled(is_open and not busy)
            self.bass.panel.export_audio.setEnabled(is_open and not busy)
        if hasattr(self, "harmony"):
            self.harmony.update_actions(has_audio, is_open, busy)

    def _update_analysis_label(self) -> None:
        a = self.doc.project.analysis
        if a is None:
            self.analysis_label.setText("분석 결과 없음")
            self.analysis_label.setToolTip("")
        elif a.is_placeholder:
            self.analysis_label.setText(f"<b style='color:{T.WARNING}'>⚠ 샘플 데이터 (실제 분석 아님)</b>")
            self.analysis_label.setToolTip("\n".join(f"{k}: {m.name} {m.version}" for k, m in a.models.items()))
        else:
            sep = a.models.get("separation")
            self.analysis_label.setText(f"분석: {sep.name if sep else '-'} · pYIN · 음표 {len(a.notes)}개")
            self.analysis_label.setToolTip("\n".join(f"{k}: {m.name} {m.version}" for k, m in a.models.items())
                                           + ("\n\n" + "\n".join(a.warnings) if a.warnings else ""))

    def _sync_tempo_widgets(self) -> None:
        tempo = self.doc.score.tempo
        for w, v in ((self.bpm_spin, tempo.initial_bpm), (self.beat_offset, tempo.first_beat_time)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        a = self.doc.project.analysis
        if a is None:
            self.bpm_state.setText("기본값")
            self.bpm_state.setToolTip("")
        elif tempo == a.tempo:
            reliable = a.tempo_info.get("reliable")
            cands = ", ".join(f"{c:.1f}" for c in a.tempo_candidates) or "-"
            self.bpm_state.setText("추정" if not a.is_placeholder else "샘플")
            self.bpm_state.setToolTip(f"자동 추정값입니다. 정확하다고 판정하지 않았습니다.\n후보(원래·2배·절반): {cands}"
                                      + ("" if reliable else "\n박을 충분히 찾지 못했습니다."))
        else:
            self.bpm_state.setText("수동")
            self.bpm_state.setToolTip("사용자가 정한 템포입니다.")
        self.ruler.update()
        self._update_time_label(self.current_time())

    def _on_project_reset(self) -> None:
        self._update_title()
        self._update_actions()
        self._update_analysis_label()
        self._sync_tempo_widgets()
        self.view.center_on_content()
        self._on_selection_changed()

    def _on_analysis_changed(self) -> None:
        self._update_actions()
        self._update_analysis_label()
        self._sync_tempo_widgets()
        self._on_selection_changed()

    def _on_selection_changed(self) -> None:
        self._update_actions()
        notes = []
        for nid in self.view.selected_ids():
            if nid in self.doc.score:
                notes.append(self.doc.score.get(nid))
        self.inspector.note_info.show_notes(notes, self.doc.project)

    def _on_bpm_changed(self, value: float) -> None:
        self._guard(lambda: self.doc.set_bpm(value))
        self._sync_tempo_widgets()

    def _on_offset_changed(self, value: float) -> None:
        t = self.doc.score.tempo
        self._guard(lambda: self.doc.set_tempo(TempoMap.constant(t.initial_bpm, value, t.beats_per_bar)))

    def _scale_bpm(self, factor: float) -> None:
        bpm = self.doc.score.tempo.initial_bpm * factor
        if MIN_BPM <= bpm <= MAX_BPM:
            self._guard(lambda: self.doc.set_bpm(bpm))
            self._sync_tempo_widgets()

    def _set_follow(self, on: bool) -> None:
        self.view.follow_playhead = on
        if hasattr(self, "harmony"):
            self.harmony.sync_follow()

    # --- 프로젝트·트랙 패널 ----------------------------------------------------------------

    def _refresh_project_panel(self) -> None:
        f = self.session.folder
        p = self.tracks
        if f is None:
            p.project_name.setText("프로젝트 없음")
            p.project_info.setText("오디오를 열면 프로젝트 폴더가 만들어집니다.")
            p.project_info.setToolTip("")
            p.original_state.setText("")
            p.relink.hide()
            return
        o = f.meta.original
        p.project_name.setText(f.name)
        root = str(f.root)
        p.project_info.setText(f"{root if len(root) <= 40 else '…' + root[-38:]}\n원본: {'프로젝트에 복사' if o.mode == 'copy' else '외부 파일 연결'} · {o.file_name}")
        p.project_info.setToolTip(root)
        st = self.session.original
        state = st.state if st else "missing"
        text = {"ok": "✓ 원본 확인됨", "changed": "⚠ 원본이 바뀌었습니다", "missing": "✕ 원본을 찾을 수 없습니다"}[state]
        p.original_state.setText(text)
        p.original_state.setProperty("state", {"ok": "ok", "changed": "warn", "missing": "error"}[state])
        p.original_state.style().unpolish(p.original_state)
        p.original_state.style().polish(p.original_state)
        p.relink.setVisible(o.mode == "link" or state != "ok")
        p.relink.setEnabled(True)
        self._update_actions()

    def _refresh_tracks(self) -> None:
        s = self.session
        for name, row in self.tracks.rows.items():
            audio = s.track_audio(name)
            if name == "original":
                if audio is not None:
                    o = s.folder.meta.original if s.folder else None
                    info = f"{o.file_name if o else ''}\n{audio.duration:.1f}s · {audio.sample_rate}Hz · {audio.channels}ch"
                    row.set_available(True, info, "✓ 원본", "ok")
                else:
                    row.set_available(False, "오디오 없음", "—", "muted")
            elif audio is not None:
                m = s.manifest
                rel = f"stems/{m.files[name]['path']}" if m is not None and name in m.files else f"stems/{name}.wav"
                if m is not None and m.model == "mel_roformer":
                    dev = str(m.model_info.get("device", ""))
                    info = (f"{rel}\n{audio.duration:.1f}s · RoFormer ({m.model_info.get('checkpoint', '')})"
                            f" · {dev.upper()}")
                    row.set_available(True, info, "✓ 분리됨", "ok")
                elif m is not None and m.model == "external":
                    src = m.model_info.get("tool") or m.model_info.get(f"{name}_file") or m.model_info.get("vocals_file", "")
                    if name == "instrumental" and m.model_info.get("instrumental") == "original_minus_vocals":
                        src = "원본 − 가져온 보컬"
                    info = f"{rel}\n{audio.duration:.1f}s · 가져옴: {src}"
                    row.set_available(True, info, "✓ 가져옴", "ok")
                else:
                    dev = m.model_info.get("device", "") if m else ""
                    info = f"{rel}\n{audio.duration:.1f}s · {m.model if m else ''} · {dev.upper()}"
                    row.set_available(True, info, "✓ 분리됨", "ok")
            else:
                reason = s.stems_reason or "분리 전"
                row.set_available(False, reason + " — 보컬 분석을 실행하면 만들어집니다", "분리 전" if reason == "분리 전" else "⚠ 무효",
                                  "muted" if reason == "분리 전" else "warn")
            st = self.player.track_state(name)
            row.set_controls(st["solo"], st["mute"], st["gain"])
        sel = self.tracks.selected_track
        inst_shown = sel in self.tracks.inst_rows and not self.tracks.inst_rows[sel].isHidden()
        if sel not in self.player.tracks and not inst_shown:
            self.tracks.select("original")
        self._sync_group_mutes()
        self._show_track_waveform(self.tracks.selected_track)
        self._update_actions()

    # --- 묶음 음소거 (v0.6.7) ----------------------------------------------------------

    def _on_group_mute(self, group: str, on: bool) -> None:
        """전부·원본/분리 트랙·악기 묶음을 음소거한다(솔로도 끔). 끄면 누르기 전 상태로, 그 상태가 없으면 소리를 켠다.
        '전부'를 그냥 풀 때는 원본·분리 트랙만 켠다 (악기는 반주에 이미 들어 있어 함께 켜면 같은 소리가 겹친다)."""
        rows = self.tracks.group_rows(group)
        if on:
            self._mute_snapshots[group] = {n: self.player.track_state(n) for n in rows}
            changes = {n: {"mute": True, "solo": False} for n in rows}
        else:
            snap = self._mute_snapshots.pop(group, None)
            if snap:
                changes = {n: {"mute": snap[n]["mute"], "solo": snap[n]["solo"]} for n in rows if n in snap}
            else:
                changes = {n: {"mute": False} for n in rows if group != "all" or n not in INSTRUMENT_LABELS}
        self.player.set_track_states(changes)
        for n in changes:
            if n in INSTRUMENT_LABELS:
                self.instruments.sync(n)  # 들려야 하면 불러 올리고, 아니면 내린다
            else:
                st = self.player.track_state(n)
                self.tracks.rows[n].set_controls(st["solo"], st["mute"], st["gain"])
        self._sync_group_mutes()

    def _sync_group_mutes(self) -> None:
        """묶음 단추 표시 = 그 묶음이 모두 들리지 않는가. 사용자가 줄 하나를 다시 켜면 단추가 풀리고 되돌릴 상태도 버린다."""
        for group in ("all", "main", "inst"):
            rows = self.tracks.group_rows(group)
            silent = bool(rows) and all(self.player.track_state(n)["mute"] and not self.player.track_state(n)["solo"]
                                        for n in rows)
            self.tracks.set_group_checked(group, silent)
            if not silent:
                self._mute_snapshots.pop(group, None)
        self.tracks.set_overlap_notice(overlap_notice(self.tracks.group_rows("all"), self.player.track_state))

    def sync_wave_label(self) -> None:
        """맨 위 파형의 왼쪽 이름. 화음 성부의 분리 파형을 보이는 동안은 트랙 이름을 쓰지 않는다 (v0.7.6)."""
        self.wave_label.setText("성부 (분리)" if self.waveform.shows_voice else ROW_HINTS[self.tracks.selected_track])

    def _show_track_waveform(self, name: str) -> None:
        self.tracks.select(name)
        inst = name in INSTRUMENT_LABELS  # v0.6.6 악기 트랙: 파형·소리는 악기 소리 컨트롤러가 불러 둔다
        peaks = self.instruments.peaks(name) if inst else self.session.peaks.get(name)
        audio = self.instruments.audio(name) if inst else self.session.track_audio(name)
        from PySide6.QtGui import QColor

        self.waveform.set_peaks(peaks, QColor(T.TRACK_COLORS[name]), f"{ROW_LABELS[name]}" if peaks else "")
        self.sync_wave_label()
        self.spectrogram.set_source(ROW_LABELS[name], audio)  # 파형과 같은 트랙

    def reveal_track(self, name: str) -> None:
        path = self.session.track_path(name)
        if path is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).parent)))

    # --- 재생 -----------------------------------------------------------------

    def current_time(self) -> float:
        return self.player.position() if self.player.has_audio else self._time

    def toggle_play(self) -> None:
        if self.session.audio is not None:
            self.player.toggle()

    def stop(self) -> None:
        self.player.stop()

    def seek(self, t: float) -> None:
        if self.player.has_audio:
            self.player.seek(t)
        else:
            self._on_position(max(0.0, t))

    def _on_position(self, t: float) -> None:
        self._time = t
        self.harmony.sep.set_playhead(t)
        if self.harmony.active:
            self.harmony.set_playhead(t)
        else:
            self.roll_view().set_playhead(t)
        self.waveform.set_playhead(t)
        if self.spectrogram.isVisible():
            self.spectrogram.set_playhead(t)
        self.ruler.set_playhead(t)
        self.lyrics.on_position(t)
        self._update_time_label(t)

    def _update_time_label(self, t: float) -> None:
        def fmt(x: float) -> str:
            m, s = divmod(max(x, 0.0), 60)
            return f"{int(m):02d}:{s:06.3f}"

        bar, beat = self.doc.score.tempo.bar_beat(t)
        total = self.session.audio.duration if self.session.audio else 0.0
        self.time_label.setText(f"{fmt(t)} / {fmt(total)}   {bar}.{beat:.2f}")

    def _on_player_state(self, state: PlaybackState) -> None:
        playing = state is PlaybackState.PLAYING
        self.act_play.setText("일시정지" if playing else "재생")
        self.act_play.setIcon(icon("pause" if playing else "play"))

    def _on_player_error(self, message: str) -> None:
        self.statusBar().showMessage(message, 8000)
        if not self._player_error_shown:
            self._player_error_shown = True
            QMessageBox.warning(self, "재생 오류", message)

    def _check_stall(self) -> None:
        late = int(self._stall_clock.restart()) - STALL_TICK_MS
        if late >= STALL_LOG_MS:
            what = self.progress_label.text() if self._tracked else "작업 없음"
            self.stalls.append((late, what))
            del self.stalls[:-20]
            log.warning("화면 이벤트 루프가 %dms 멈췄습니다 (진행 중: %s)", late, what)

    # --- 백그라운드 작업 표시 ----------------------------------------------------------

    def _track(self, handle: TaskHandle, label: str) -> None:
        self._tracked.append(handle)
        self.ui_stalls.task = label
        handle.progress.connect(lambda f, msg, h=handle: self._on_task_progress(h, f, msg))
        handle.ended.connect(lambda h=handle: self._on_task_ended(h))
        self.progress.setValue(0)
        self.progress_label.setText(label)
        for w in (self.progress, self.progress_label, self.cancel_button):
            w.show()

    def _on_task_progress(self, handle: TaskHandle, fraction: float, message: str) -> None:
        if self._tracked and self._tracked[-1] is handle:
            self.progress.setValue(int(fraction * 1000))
            if message:
                self.progress_label.setText(message)

    def _on_task_ended(self, handle: TaskHandle) -> None:
        if handle in self._tracked:
            self._tracked.remove(handle)
        if not self._tracked:
            for w in (self.progress, self.progress_label, self.cancel_button):
                w.hide()
            self.ui_stalls.task = ""
        self._update_actions()

    def _cancel_tracked(self) -> None:
        if self._tracked:
            self._tracked[-1].cancel()

    def _show_status_error(self, message: str) -> None:
        self.statusBar().showMessage(message, 5000)

    def _show_error(self, title: str, message: str, details: str = "") -> None:
        from amp.app import remedy

        box = QMessageBox(QMessageBox.Icon.Critical, title, message, parent=self)
        if details:
            box.setDetailedText(details)
        found = remedy.find(title, message)  # v0.9.0: 까닭과 함께 지금 할 수 있는 일을 단추로 보인다
        todo = None
        if found is not None and (act := getattr(self, found.action, None)) is not None and act.isEnabled():
            box.setInformativeText(found.text)
            todo = box.addButton(found.button, QMessageBox.ButtonRole.ActionRole)
        elif found is not None:
            box.setInformativeText(found.text)
        box.addButton(QMessageBox.StandardButton.Close)
        box.setEscapeButton(QMessageBox.StandardButton.Close)
        box.exec()
        if todo is not None and box.clickedButton() is todo:
            act.trigger()

    # --- 프로젝트 ---------------------------------------------------------------

    def open_audio_dialog(self) -> None:
        if not self.maybe_save():
            return
        start = self.settings.value("paths/last_dir", "")
        path, _ = QFileDialog.getOpenFileName(self, "오디오 열기 (새 프로젝트)", start, AUDIO_FILTER)
        if not path:
            return
        self.settings.setValue("paths/last_dir", os.path.dirname(path))
        existing = self.session.existing_projects_for(path)
        dlg = NewProjectDialog(path, self.session.projects_root, existing, self)
        if dlg.exec() != NewProjectDialog.DialogCode.Accepted:
            return
        choice = dlg.choice()
        if choice.open_existing:
            self.session.open_folder(choice.open_existing)
            return
        self.create_project_from_audio(path, choice.name, choice.mode, choice.parent)

    def create_project_from_audio(self, path: str, name: str | None = None, mode: str = "copy",
                                  parent: str | None = None) -> TaskHandle:
        return self.session.create_from_audio(path, name, mode, parent)

    def open_project_dialog(self) -> None:
        if not self.maybe_save():
            return
        path, _ = QFileDialog.getOpenFileName(self, "프로젝트 열기", self.session.projects_root, OPEN_FILTER)
        if path:
            self.open_project(path)

    def open_project(self, path: str) -> bool:
        """project.json 또는 프로젝트 폴더를 연다. .ampproj(이전 형식)는 새 폴더로 변환한다."""
        p = Path(path)
        if p.suffix.lower() == PROJECT_EXTENSION:
            answer = QMessageBox.question(
                self, "이전 형식 프로젝트",
                f"{p.name}은(는) 이전 형식입니다. SONATLAS 프로젝트 폴더로 변환해 엽니다.\n"
                "원래 파일은 그대로 두고, 새 폴더의 backup/에 사본도 남깁니다. 계속할까요?")
            if answer != QMessageBox.StandardButton.Yes:
                return False
            return self.session.import_legacy(str(p))
        root = p.parent if p.name == PROJECT_FILE else p
        if not is_project_folder(root):
            self._show_error("프로젝트를 열 수 없습니다", f"SONATLAS 프로젝트 폴더가 아닙니다: {root}")
            return False
        return self.session.open_folder(str(root))

    def _fill_recent(self) -> None:
        self.recent_menu.clear()
        items = self.session.recent()
        if not items:
            a = self.recent_menu.addAction("(없음)")
            a.setEnabled(False)
        for p in items:
            self.recent_menu.addAction(p, lambda p=p: self.maybe_save() and self.open_project(p))

    def _on_session_opened(self) -> None:
        self.harmony.project_closed()
        self.listening.project_closed()  # 이전 프로젝트의 미리 듣기·늘린 오디오·음표 소리 트랙 정리
        f = self.session.folder
        self._pending_ui = dict(f.meta.ui) if f else {}
        self._pending_playback = dict(f.meta.playback) if f else {}
        self._opened = None
        panel = self.inspector.analysis
        if f and f.meta.analysis_settings:
            panel.set_settings(AnalysisSettings.from_dict(f.meta.analysis_settings))
        else:  # 보컬 없는 구간은 곡마다 다르므로 이전 프로젝트 것을 가져오지 않는다
            panel.set_settings(dataclasses.replace(panel.settings(), no_vocal_ranges=(), pitch_regions=()))
        self.view.roll.set_no_vocal_ranges(panel.settings().no_vocal_ranges)
        self._sync_stem_mask(panel.settings())
        self._apply_ui_state(self._pending_ui)
        self._refresh_project_panel()
        self._refresh_tracks()
        self._update_title()

    def reveal_time(self, t: float) -> None:
        """t가 화면 밖이면 가로로 스크롤해 보이게 한다."""
        view = self.timeline_view() if self.harmony.active else self.view
        a, b = view.visible_time_range()
        if not (a <= t <= b):
            bar = view.horizontalScrollBar()
            bar.setValue(int(view.mapper.time_to_x(t) - view.viewport().width() / 3))

    def reveal_span(self, a: float, b: float, t: float) -> None:
        """[a, b]초가 다 보이게 가로로 스크롤한다. 확대해 두어 다 들어가지 않으면 t를 가운데 둔다. 확대 비율은 그대로 둔다."""
        view = self.timeline_view() if self.harmony.active else self.view
        lo, hi = view.visible_time_range()
        if not (lo <= a and b <= hi):
            mid = (a + b) / 2 if b - a <= hi - lo else t
            view.horizontalScrollBar().setValue(int(view.mapper.time_to_x(mid) - view.viewport().width() / 2))

    def zoom_to_span(self, a: float, b: float) -> None:
        """[a, b]초가 화면 너비를 채우게 확대하고 그곳으로 옮긴다."""
        view = self.timeline_view() if self.harmony.active else self.view
        a, b = max(0.0, a), max(a + 0.2, b)
        view.zoom_time(view.viewport().width() / (b - a) / max(1e-6, self.timeline.px_per_sec), a)
        view.horizontalScrollBar().setValue(int(view.mapper.time_to_x(a)))

    def _on_audio_ready(self) -> None:
        audio = self.session.audio
        self.view.roll.set_audio_duration(audio.duration)
        self.bass.set_audio_duration(audio.duration)
        self.harmony.set_audio_duration(audio.duration)
        self.lyric_lane.duration = audio.duration
        for name, st in (self._pending_playback.get("tracks") or {}).items():
            self.player.set_track_state(name, gain=float(st.get("gain", 1.0)), mute=bool(st.get("mute", False)),
                                        solo=bool(st.get("solo", False)))
        self.instruments.sync_all()  # 저장해 둔 악기 트랙 상태(음소거 해제·솔로)면 그 악기를 불러 둔다
        if not self._pending_ui:
            self.view.zoom_to_fit()
        else:
            self._apply_ui_state(self._pending_ui)
        self.seek(float(self._pending_playback.get("position", 0.0) or 0.0))
        self._refresh_tracks()
        self._update_actions()
        QTimer.singleShot(0, self._remember_opened)  # 스크롤 복원(_apply_ui_state의 singleShot) 다음에 돈다

    def _remember_opened(self) -> None:
        if self.session.folder is not None and self.session.audio is not None:
            self._opened = (self.session.folder, self._ui_state(), self._playback_state())

    def _workspace_changed(self, folder) -> bool:
        """작업 공간·재생 위치를 project.json에 다시 적어야 하는가. 열어 보기만 했으면 아니다 (v0.7.4.1)."""
        if self._opened is None or self._opened[0] is not folder:
            return False  # 상태를 다 되살리기 전에 닫았다. 저장된 배치를 처음 값으로 덮지 않는다
        now = (self._ui_state(), self._playback_state())
        return now != self._opened[1:] and now != (folder.meta.ui, folder.meta.playback)

    def _ui_state(self) -> dict:
        return {
            "px_per_sec": self.view.mapper.px_per_sec,
            "row_height": self.view.mapper.row_height,
            "scroll_x": self.view.horizontalScrollBar().value(),
            "scroll_y": self.view.verticalScrollBar().value(),
            "view_h": self.view.viewport().height(),
            "show_notes": self.act_show_notes.isChecked(),
            "show_pitch": self.act_show_curve.isChecked(),
            "snap_beats": float(self.snap_combo.currentData()),
            "follow": self.act_follow.isChecked(),
            "waveform_track": self.tracks.selected_track,
            "splitter": self.splitter.sizes(),
            "show_lyrics": self.lyrics.act_show.isChecked(),
            "right_panel": self._side_path(),
        }

    def _playback_state(self) -> dict:
        return {"position": self.current_time(),
                "tracks": {n: self.player.track_state(n) for n in (*TRACK_LABELS, *INSTRUMENT_LABELS)}}

    def _apply_ui_state(self, ui: dict) -> None:
        if not ui:
            return
        try:
            if "px_per_sec" in ui:
                self.view.zoom_time(float(ui["px_per_sec"]) / self.view.mapper.px_per_sec, 0.0)
            if "row_height" in ui:
                self.view.zoom_pitch(float(ui["row_height"]) / self.view.mapper.row_height)
            self.act_show_notes.setChecked(bool(ui.get("show_notes", True)))
            self.act_show_curve.setChecked(bool(ui.get("show_pitch", True)))
            self.act_follow.setChecked(bool(ui.get("follow", True)))
            self.lyrics.act_show.setChecked(bool(ui.get("show_lyrics", True)))
            if ui.get("right_panel"):
                self._show_side_path(ui["right_panel"])
            elif "right_tab" in ui:  # 0.6.3까지: 한 줄 탭의 번호
                old = ("속성·분석", "가사", "검토", "교정 제안", "품질", "악보 비교", "베이스 TAB")
                i = int(ui.get("right_tab", 0))
                self._show_side_path([old[i]] if 0 <= i < len(old) else [])
            idx = self.snap_combo.findData(float(ui.get("snap_beats", 0.25)))
            if idx >= 0:
                self.snap_combo.setCurrentIndex(idx)
            if ui.get("splitter"):
                self.splitter.setSizes([int(x) for x in ui["splitter"]])
            QTimer.singleShot(0, lambda: self._restore_scroll(ui))
        except (TypeError, ValueError):
            log.warning("작업 공간 상태를 복원하지 못했습니다: %s", ui)

    def _restore_scroll(self, ui: dict) -> None:
        v = self.view
        v.horizontalScrollBar().setValue(int(ui.get("scroll_x", 0)))
        now = v.viewport().height()
        v.verticalScrollBar().setValue(int(ui.get("scroll_y", 0)) + (int(ui.get("view_h", now)) - now) // 2)  # 창 높이가 달라도 보던 높이가 가운데
        if not v.content_in_view():  # v0.9.0: 큰 화면에서 저장한 곡을 작은 화면에서 열면 음표가 하나도 안 보이던 것
            v.center_on_content()

    def save(self) -> bool:
        args = (self._ui_state(), self._playback_state(), self.inspector.analysis.settings().to_dict())
        ok = self.session.save(*args)
        if not ok and self.session.last_conflict:
            answer = QMessageBox.question(
                self, "저장 충돌",
                "프로젝트를 연 뒤에 다른 곳(다른 프로그램이나 공유 폴더의 다른 컴퓨터)에서 바뀐 파일이 있습니다:\n"
                + ", ".join(self.session.last_conflict)
                + "\n\n덮어쓰면 그쪽에서 바꾼 내용이 사라집니다. 덮어쓸까요?\n"
                "'아니요'를 누르면 저장하지 않습니다. 지금 작업은 '다른 이름으로 저장'으로 따로 남길 수 있습니다.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if answer == QMessageBox.StandardButton.Yes:
                ok = self.session.save(*args, force=True)
            else:
                self.statusBar().showMessage("저장하지 않았습니다 (저장 충돌).", 8000)
        if ok:
            self.guide.mark_saved()
            self.autosave.discard()
            self._remember_opened()
            self.harmony.saved()
        return ok

    def save_as(self) -> None:
        if not self.session.is_open:
            return
        parent = QFileDialog.getExistingDirectory(self, "새 프로젝트를 만들 위치", self.session.projects_root)
        if not parent:
            return
        self.session.save_as(parent, f"{self.session.folder.name} 사본", self._ui_state(), self._playback_state())

    def keep_copy(self) -> None:
        if not self.session.is_open:
            return
        folder = self.session.folder
        parent = QFileDialog.getExistingDirectory(self, "원본 보존 사본을 둘 위치", str(folder.root.parent))
        if parent:
            self.session.keep_copy(parent, f"{folder.name} 원본 보존 사본")

    def open_project_folder(self) -> None:
        if self.session.folder is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.session.folder.root)))

    def relink_audio_dialog(self) -> None:
        f = self.session.folder
        if f is None:
            return
        start = os.path.dirname(f.meta.original.path) if f.meta.original.mode == "link" else str(f.root)
        path, _ = QFileDialog.getOpenFileName(self, "원본 다시 연결", start, AUDIO_FILTER)
        if path:
            self.session.relink(path)

    def change_projects_root(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "기본 프로젝트 위치", self.session.projects_root)
        if d:
            self.session.set_projects_root(d)
            self.statusBar().showMessage(f"새 프로젝트는 {d}에 만듭니다.", 6000)

    def maybe_save(self) -> bool:
        if not self.doc.is_dirty:
            return True
        answer = QMessageBox.question(
            self, "저장하지 않은 변경", "저장하지 않은 변경 사항이 있습니다. 저장하시겠습니까?",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Save:
            return self.save()
        return answer == QMessageBox.StandardButton.Discard

    # --- 복구 -----------------------------------------------------------------

    def check_recovery(self) -> None:
        entries = AutosaveManager.find_orphans(self.autosave.directory)
        if not entries:
            return
        latest = entries[0]
        answer = self._ask_recovery(entries)
        if answer == "restore":
            self.restore(latest)  # 나머지 자동 저장본은 남겨 다음에 다시 묻는다
        elif answer == "delete":
            for e in entries:
                AutosaveManager.remove_entry(e)

    def _ask_recovery(self, entries) -> str:
        """"restore" / "later" / "delete". 창을 그냥 닫으면 later다. 지우는 것은 '지우기'를 누르고 한 번 더 확인했을 때뿐이다.

        0.8.7까지는 '아니요'를 누르거나 창을 닫으면 자동 저장본을 모두 지웠고, 둘 이상이면 복구해도 나머지를 지웠다 (v0.9.0)."""
        latest = entries[0]
        target = latest.original_path or "저장하지 않은 작업"
        box = QMessageBox(QMessageBox.Icon.Question, "작업 복구", f"지난번에 앱이 갑자기 닫혔습니다. 저장하지 않은 작업이 자동 저장본으로 남아 있습니다.\n\n{target}\n자동 저장한 때: {local_time(latest.saved_at)}", parent=self)
        box.setInformativeText("'나중에'를 누르면 자동 저장본을 그대로 두고 다음에 켤 때 다시 묻습니다." + (f"\n자동 저장본이 {len(entries) - 1}개 더 있습니다. 가장 최근 것부터 복구합니다." if len(entries) > 1 else ""))
        go = box.addButton("복구", QMessageBox.ButtonRole.AcceptRole)
        later = box.addButton("나중에", QMessageBox.ButtonRole.RejectRole)
        drop = box.addButton("지우기…", QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(go)
        box.setEscapeButton(later)
        box.exec()
        if box.clickedButton() is go:
            return "restore"
        if box.clickedButton() is drop and QMessageBox.question(self, "자동 저장본 지우기", f"자동 저장본 {len(entries)}개를 지웁니다. 되돌릴 수 없습니다. 지울까요?", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                                                  QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
            return "delete"
        return "later"

    def restore(self, entry: RecoveryEntry) -> None:
        try:
            recovered = load_project(entry.project_path)
        except ProjectFormatError as e:
            kept = AutosaveManager.set_aside(entry)
            self._show_error("복구하지 못했습니다", f"{e}\n\n자동 저장본은 지우지 않았습니다: {kept}\n프로젝트의 마지막 저장본은 그대로입니다.")
            return
        folder, notes = entry.original_path, []
        if folder and is_project_folder(folder) and self.session.open_folder(folder):
            recovered.audio = self.doc.project.audio
            recovered.harmony = self.session.folder.attach_protect(recovered.harmony, notes)  # 구버전이 만든 자동 저장본일 수 있다
            self.doc.reset(recovered, folder, dirty=True)
        else:
            self.doc.reset(recovered, None, dirty=True)
        AutosaveManager.remove_entry(entry)
        self.statusBar().showMessage(" ".join(["자동 저장본을 복구했습니다. 확인한 뒤 저장해 주세요.", *notes]), 10000)

    # --- 편집 -----------------------------------------------------------------

    def _guard(self, fn) -> None:
        try:
            fn()
        except EditError as e:
            self.statusBar().showMessage(str(e), 5000)

    def delete_selected(self) -> None:
        self._guard(lambda: self.roll_doc().delete_notes(self.roll_view().selected_ids()))

    def split_selected_at_playhead(self) -> None:
        self._guard(lambda: self.roll_doc().split_notes_at(self.roll_view().selected_ids(), self.current_time()))

    def merge_selected(self) -> None:
        self._guard(lambda: self.roll_doc().merge_notes(self.roll_view().selected_ids()))

    def select_all(self) -> None:
        v = self.roll_view()
        v.roll.select_ids(list(v.roll.items_by_id))

    def revert_to_analysis(self) -> None:
        self._guard(self.doc.revert_to_analysis)

    # --- 분석 -----------------------------------------------------------------

    def run_analysis(self) -> None:
        s = self.inspector.analysis.settings()
        if self._ensure_model_files(s, force=False):
            self.session.run_analysis(self.inspector.analysis.settings())  # 물음의 대답으로 설정이 바뀌었을 수 있다

    def reseparate(self) -> None:
        s = self.inspector.analysis.settings()
        if s.separation == "none":
            QMessageBox.information(self, "보컬 분리 다시 실행", "분석 설정의 보컬 분리가 '분리 안 함'입니다. "
                                    "Demucs나 RoFormer를 고른 뒤 다시 실행하세요.")
            return
        if not self._ensure_model_files(s, force=True):
            return
        label = SEPARATION_LABELS.get(s.separation, s.separation)
        text = f"기존 분리 결과(stems/)를 쓰지 않고 {label}(으)로 다시 분리합니다. 새 결과가 완성된 뒤에 기존 파일을 바꿉니다."
        if s.separation == "mel_roformer":
            text += " RoFormer는 Demucs보다 오래 걸립니다(GPU 권장)."
        manifest = self.session.manifest
        if manifest is not None and manifest.model == "external":
            text += " 지금 쓰는 결과는 다른 프로그램에서 가져온 것이라, 바꾸기 전에 backup/ 폴더에 복사해 둡니다."
        answer = QMessageBox.question(self, "보컬 분리 다시 실행", text + " 계속할까요?")
        if answer == QMessageBox.StandardButton.Yes:
            self.session.run_analysis(s, force_separation=True)

    # --- RoFormer 모델 파일 ------------------------------------------------------

    def _stored_model_files(self) -> dict:
        v = self.settings.value(MODEL_FILES_KEY)
        return {k: str(v.get(k) or "") for k in ("checkpoint", "config")} if isinstance(v, dict) else {}

    def _set_model_files(self, files: dict, status: str = "") -> None:
        files = {k: str(files.get(k) or "") for k in ("checkpoint", "config")} if files else {}
        self.session.model_files = files
        self.settings.setValue(MODEL_FILES_KEY, files)
        ckpt = files.get("checkpoint", "")
        if ckpt and not status and not os.path.isfile(ckpt):
            status = "⚠ 파일이 없습니다. 다시 고르세요."
        self.inspector.analysis.set_model_files(files, status)

    def choose_model_files(self) -> bool:
        dlg = RoformerModelDialog(self.session.model_files, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return False
        files = dlg.values()
        self._set_model_files(files, "확인 중… (모델 파일을 읽는 데 몇 초 걸립니다)")
        self._check_model_files(files)
        return True

    def _check_model_files(self, files: dict) -> None:
        handle = self.session.check_model_files(files)
        panel = self.inspector.analysis

        def done(info: dict) -> None:
            if self.session.model_files != files:
                return
            c = info.get("config") or {}
            parts = [f"✓ 확인됨: 파라미터 {info.get('params', 0) / 1e6:.1f}M", "스테레오" if c.get("stereo") else "모노",
                     f"대역 {c.get('num_bands')}개", f"{int(c.get('chunk_size') or 0) / 44100:.0f}초 조각"]
            panel.set_model_files(files, " · ".join(parts + list(info.get("notes") or [])))

        def failed(message: str, _detail: str) -> None:
            if self.session.model_files == files:
                panel.set_model_files(files, f"⚠ {message}")

        handle.finished.connect(done)
        handle.failed.connect(failed)

    def _ensure_model_files(self, s: AnalysisSettings, force: bool) -> bool:
        """RoFormer로 새로 분리해야 하는데 모델 파일이 없으면 고르게 한다. 고르지 않으면 False."""
        if s.separation in model_consent.DEMUCS:
            if self.session.busy or self.session.audio is None:
                return True  # 세션이 까닭을 알린다
            if not separation_installed() and model_consent.must_separate(self.session, s.separation, force):
                return self._no_separation(force)
            return model_consent.allow_separation(self, s.separation, force)
        if s.separation != "mel_roformer" or self.session.model_files.get("checkpoint"):
            return True
        m = self.session.manifest
        if not force and m is not None and m.model in ("mel_roformer", "external"):
            return True  # 있는 분리 결과를 쓰므로 모델 파일이 필요 없다
        return self.choose_model_files()

    def _no_separation(self, force: bool) -> bool:
        """분리 프로그램이 없다. 할 일을 고르게 하고, 분리 없이 하겠다면 설정을 바꾸고 이어서 분석한다."""
        what = model_consent.without_separation(self)
        if what == "none" and not force:
            box = self.inspector.analysis.separation
            box.setCurrentIndex(box.findData("none"))
            self.statusBar().showMessage("보컬 분리를 '분리 안 함'으로 바꾸고 원본으로 분석합니다. 분석 설정에서 되돌릴 수 있습니다.", 8000)
            return True
        if what == "import":
            self.import_stems_dialog()
        elif what == "install":
            self.open_addons()
        return what == "run"

    def import_stems_dialog(self) -> None:
        folder = self.session.folder
        if folder is None or self.session.audio is None or self.session.busy:
            return
        start = str(self.settings.value("import_stems_dir", "") or "")
        dlg = StemImportDialog(start, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        vocals, inst, tool = dlg.values()
        self.settings.setValue("import_stems_dir", os.path.dirname(vocals))
        self.session.import_stems(vocals, inst, tool)

    def _on_stems_imported(self, rep) -> None:
        self._update_actions()
        text = rep.summary()
        if rep.warnings:
            text += "\n\n주의:\n" + "\n".join(f"• {w}" for w in rep.warnings)
        settings = self.inspector.analysis.settings()
        if settings.separation == "none":
            text += ("\n\n분석 설정의 보컬 분리가 '분리 안 함'이라 지금은 가져온 보컬이 분석에 쓰이지 않습니다. "
                     "Demucs나 RoFormer로 바꾸면 분리를 다시 하지 않고 가져온 결과를 씁니다.")
        if self.doc.project.analysis is None and settings.separation != "none":
            QMessageBox.information(self, "분리 결과를 가져왔습니다",
                                    text + "\n\n보컬 분석 실행(F5)을 하면 가져온 보컬로 피치·음표를 계산합니다.")
            return
        if settings.separation == "none":
            QMessageBox.information(self, "분리 결과를 가져왔습니다", text)
            return
        answer = QMessageBox.question(
            self, "분리 결과를 가져왔습니다",
            text + "\n\n지금 음표는 이전 보컬로 계산한 것입니다. 새 보컬로 피치·음표를 다시 분석할까요? "
            "(직접 고친 음표를 어떻게 할지는 다음 창에서 고릅니다)")
        if answer == QMessageBox.StandardButton.Yes:
            self.run_analysis()

    def redetect_notes(self) -> None:
        self.session.redetect(self.inspector.analysis.settings())

    # --- 보컬 없는 구간 ----------------------------------------------------------

    def _on_analysis_settings_changed(self, s: AnalysisSettings) -> None:
        if hasattr(self, "review"):
            self.review.schedule()
        # 프로그램 기본 설정에는 곡마다 다른 보컬 없는 구간을 넣지 않는다 (프로젝트 저장 때 project.json에 남는다)
        self.settings.setValue(SETTINGS_KEY, {**s.to_dict(), "no_vocal_ranges": [], "pitch_regions": []})
        self.view.roll.set_no_vocal_ranges(s.no_vocal_ranges)
        self._sync_stem_mask(s)

    def _sync_stem_mask(self, s: AnalysisSettings) -> None:
        """보컬 없는 구간을 보컬·반주 트랙(재생·파형·내보내기)에도 적용한다. 분석 결과에는 영향이 없다."""
        self.session.set_no_vocal_mask(s.no_vocal_ranges if s.mute_no_vocal else ())

    def _apply_no_vocal(self, ranges) -> None:
        panel = self.inspector.analysis
        if tuple(ranges) == panel.settings().no_vocal_ranges:
            return
        panel.set_no_vocal_ranges(ranges)
        analysis = self.doc.project.analysis
        if analysis is not None and analysis.pitch_curve is not None and not self.session.busy:
            self.redetect_notes()  # 직접 고친 음표는 재분석 반영 규칙(수정 유지)대로 남는다
        else:
            self.statusBar().showMessage("보컬 없는 구간을 바꿨습니다. 다음 분석부터 적용됩니다.", 8000)

    def mark_no_vocal(self, start: float, end: float) -> None:
        current = self.inspector.analysis.settings().no_vocal_ranges
        self._apply_no_vocal(normalize_ranges([*current, (start, end)]))

    def edit_no_vocal_ranges(self) -> None:
        audio = self.session.audio
        dlg = NoVocalRangesDialog(self.inspector.analysis.settings().no_vocal_ranges,
                                  audio.duration if audio is not None else 0.0, self.player.position(), self)
        if dlg.exec() == NoVocalRangesDialog.DialogCode.Accepted:
            self._apply_no_vocal(dlg.ranges())

    # --- v0.7.0 분석 레인·분석 선택·모델 관리·화면 멈춤 기록 ---------------------------------

    def _apply_analysis_lanes(self) -> None:
        rows = [k for k, a in self.lane_actions.items() if a.isChecked()]
        self.analysis_lane.set_rows(rows)
        self.analysis_lane_label.setVisible(bool(rows))
        self.settings.setValue("view/analysis_lanes", ",".join(rows))
        if rows:
            self.sync_analysis_lane()

    def fill_roll_menu(self, menu, note, t: float) -> None:
        """v0.7.4.2: 보컬·성부 피아노 롤의 오른쪽 클릭 메뉴에 함께 붙는 항목."""
        view = self.roll_view()
        ids = view.selected_ids()
        notes = [n for i in ids if (n := self.roll_doc().score.get(i)) is not None]
        span = view.roll.loop_region if len(notes) < 2 else (min(n.end for n in notes), max(n.start for n in notes))
        self._update_actions()
        menu.addMenu("음절마다 나누기").addActions(list(self.split_syllable_actions.values()))
        self.protect.fill_menu(menu, span if span and span[1] > span[0] else None, t)

    def sync_analysis_lane(self) -> None:
        if hasattr(self, "protect"):
            self.protect.refresh()  # 새 음향 분석의 호흡 후보
        prec = getattr(self, "precision", None)
        self.analysis_lane.set_result(prec.acoustics.res if prec is not None else None)

    def choose_analysis(self) -> None:
        from amp.app.analysis_dialog import AnalysisChain, AnalysisDialog, context_for

        if not self.session.is_open or self.session.audio is None:
            self._show_status_error("먼저 오디오를 열거나 프로젝트를 여세요.")
            return
        if self.session.busy:
            self._show_status_error("다른 작업이 끝난 뒤에 고르세요.")
            return
        dlg = AnalysisDialog(self, context_for(self))
        if dlg.exec() != AnalysisDialog.DialogCode.Accepted:
            return
        self.analysis_chain = AnalysisChain(self, dlg.plan())
        self.analysis_chain.start()

    def export_analysis(self) -> None:
        from amp.app.analysis_export_dialog import AnalysisExportDialog, run_export

        f = self.session.folder
        if f is None or self.session.audio is None:
            self._show_status_error("먼저 오디오를 열거나 프로젝트를 여세요.")
            return
        region = self.player.loop_region if self.player.loop_enabled else None
        tracks = {n for n in TRACK_LABELS if self.session.track_audio(n) is not None}
        dlg = AnalysisExportDialog(self, str(f.paths.exports), region, tracks)
        if dlg.exec() != AnalysisExportDialog.DialogCode.Accepted:
            return
        choice = dlg.choice()
        if not choice["folder"]:
            return
        handle = self.runner.submit("분석 결과 내보내기", run_export(self, choice))
        self._track(handle, "분석 결과 내보내기")

        def done(out):
            written, skipped = out
            msg = f"분석 결과 파일 {len(written)}개를 썼습니다: {choice['folder']}"
            if skipped:
                msg += " · 건너뜀: " + "; ".join(f"{k} ({v})" for k, v in skipped.items())
            self.statusBar().showMessage(msg, 15000)
            self.last_analysis_export = out

        handle.finished.connect(done)
        handle.failed.connect(lambda msg, _tb: self._show_status_error(f"분석 결과를 내보내지 못했습니다: {msg}"))

    def edit_validation(self) -> None:
        from amp.app.validation_dialog import ValidationDialog

        if self.session.folder is None or self.session.audio is None:
            self._show_status_error("먼저 오디오를 열거나 프로젝트를 여세요.")
            return
        ValidationDialog(self).exec()

    def show_model_manager(self, model_id: str = "") -> None:
        from amp.app.model_manager_dialog import ModelManagerDialog

        dlg = ModelManagerDialog(self, self.session.model_registry(save=False))
        dlg.select(model_id if isinstance(model_id, str) else "")
        dlg.exec()

    def show_ui_stalls(self) -> None:
        mon = self.ui_stalls
        s = mon.summary()
        recent = list(mon.records)[-8:]
        lines = [f"100ms 이상 멈춤 {s['count']}번 (가장 긴 것 {s['worst_ms']:.0f}ms · 200ms 이상 {s['over_200ms']} · "
                 f"500ms 이상 {s['over_500ms']})", "타이머 간격(25ms)만큼 오차가 있습니다. '마지막 동작'은 단서일 뿐 원인 판정이 아닙니다.", ""]
        lines += [f"{r.at[11:23]}  {r.duration_ms:.0f}ms  · 마지막 동작: {r.context or '-'} · 작업: {r.task or '-'}" for r in recent]
        box = QMessageBox(self)
        box.setWindowTitle("화면 멈춤 기록")
        box.setText("\n".join(lines))
        save = box.addButton("파일로 저장…", QMessageBox.ButtonRole.ActionRole)
        box.addButton("닫기", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is save:
            path, _f = QFileDialog.getSaveFileName(self, "화면 멈춤 기록 저장", "sonatlas-ui-stalls.json", "JSON (*.json)")
            if path:
                try:
                    mon.save(path)
                    self.statusBar().showMessage(f"저장했습니다: {path}", 6000)
                except OSError as e:
                    self._show_status_error(f"저장하지 못했습니다: {e}")

    def _setup_pronunciation(self) -> None:
        """v0.7.0: 설치된 발음 자료로 영어(CMUdict)·일본어 한자(MeCab+UniDic) 변환기를 켠다.
        프로젝트 발음 사전은 lyrics.json에, 공통 사전은 앱 설정 폴더에 있다. 가벼운 모드에서는 변환기를 켜지 않는다."""
        from amp.lyrics import pronunciation as pron
        from amp.lyrics.pronunciation import english as pron_en

        from amp.app.session import app_data_dir
        from amp.lyrics.pronunciation import common as pron_common

        if problem := pron_common.use(app_data_dir("dictionary", pron_common.FILE)):  # v0.7.6: 사용자 공통 발음 사전
            self._show_status_error(problem)
        if self.lite:
            return
        try:
            p = pron_en.find_installed()
            if p is not None and pron.enable_english(p):
                log.info("영어 발음 사전 사용: %s", p)
                import threading

                # 사전 읽기(약 1~2초)를 화면 스레드 밖에서 미리 해 둔다. 그 전에 영어 가사를 고치면 그때 읽는다
                threading.Thread(target=pron.preload, name="pron-preload", daemon=True).start()
        except Exception as e:  # noqa: BLE001 - 발음 사전 문제로 앱이 멈추지 않게 (13.3)
            log.warning("영어 발음 사전을 켜지 못했습니다: %s", e)
        try:
            if pron.enable_kanji():
                log.info("일본어 한자 읽기(MeCab+UniDic) 사용")
        except Exception as e:  # noqa: BLE001
            log.warning("일본어 한자 읽기를 켜지 못했습니다: %s", e)

    def _apply_lite(self) -> None:
        """가벼운 모드 (크롬북 등): 메모리·디스크를 많이 쓰는 기능의 메뉴·단추를 숨긴다. 프로젝트 형식은 같다."""
        for a in (self.model_compare.act_mode, self.model_compare.act_run, self.model_compare.act_ab, self.exporter.act_dry,
                  self.hybrid.act_mode, self.act_probe, self._compare_tb, self._hybrid_tb):
            a.setVisible(False)
        installed = separation_installed()
        if not installed:
            self.act_reseparate.setVisible(False)
        self.inspector.analysis.set_lite(True, installed)
        self.lyrics_panel.set_lite(True)
        log.info("가벼운 모드로 실행 (보컬 분리 설치: %s)", "예" if installed else "아니오")

    def edit_pitch_regions(self) -> None:
        """v0.6.1: 여러 소리가 겹쳐 음표가 빠진 구간을 목소리 음역을 정해 다시 찾는다. 바꾸면 분석을 다시 돌린다
        (분리·곡 전체 피치는 캐시를 쓰고 지정 구간만 새로 계산). 직접 고친 음표는 '수정 유지'로 남는다."""
        audio = self.session.audio
        panel = self.inspector.analysis
        dlg = PitchRegionsDialog(panel.settings().pitch_regions, audio.duration if audio is not None else 0.0,
                                 self.player.loop_region, self.player.position(), self)
        if dlg.exec() != PitchRegionsDialog.DialogCode.Accepted or tuple(dlg.regions()) == panel.settings().pitch_regions:
            return
        panel.set_pitch_regions(dlg.regions())
        if self.doc.project.analysis is not None and not self.session.busy and self.session.folder is not None:
            self.statusBar().showMessage("피치 다시 찾기 구간을 적용해 다시 분석합니다 (분리·곡 전체 피치는 캐시 사용).", 8000)
            self.run_analysis()
        else:
            self.statusBar().showMessage("피치 다시 찾기 구간을 바꿨습니다. 다음 분석부터 적용됩니다.", 8000)

    def run_sample_analysis(self) -> None:
        self.session.run_sample()

    def _on_analysis_ready(self, result: AnalysisResult) -> None:
        summary = summarize(self.doc.project)
        mode = KEEP_EDITS
        if summary.has_edits:
            preview = plan_reanalysis(self.doc.project, result, KEEP_EDITS)
            dlg = ReanalysisDialog(summary, len(result.notes), len(preview.kept), len(preview.dropped), self)
            if dlg.exec() != ReanalysisDialog.DialogCode.Accepted or dlg.mode is None:
                self.statusBar().showMessage("새 분석 결과를 반영하지 않았습니다.", 6000)
                return
            mode = dlg.mode
        elif self.doc.project.analysis is None and len(self.doc.score) == 0:
            mode = REPLACE_ALL
        plan = self.doc.apply_analysis(result, mode)
        note = " — 샘플 데이터이며 실제 분석 결과가 아닙니다." if result.is_placeholder else ""
        kept = f", 사용자 편집 {len(plan.kept)}개 유지" if plan.kept else ""
        self.statusBar().showMessage(f"음표 {len(plan.added)}개를 반영했습니다{kept}{note}", 10000)
        if result.warnings:
            QMessageBox.warning(self, "분석 안내", "\n".join(result.warnings))
        self.view.center_on_content()

    def compare_recent_runs(self) -> None:
        try:
            path, cmp = self.session.compare_recent_runs()
        except AmpError as e:
            QMessageBox.information(self, "실행 비교", str(e))
            return
        QMessageBox.information(
            self, "실행 비교",
            f"{cmp.a.run_id} → {cmp.b.run_id}\n"
            f"음표 {len(cmp.a.notes)}개 → {len(cmp.b.notes)}개 (일치 {len(cmp.matched)}, 음높이만 바뀜 "
            f"{len(cmp.pitch_changed)}, 사라짐 {len(cmp.only_a)}, 새로 생김 {len(cmp.only_b)})\n\n"
            f"보고서: {path}")

    def clear_cache(self) -> None:
        answer = QMessageBox.question(self, "캐시 비우기",
                                      "cache/ 폴더의 중간 결과를 지웁니다. 원본·분리 결과·분석 결과·편집 내용·내보낸 파일은 "
                                      "그대로입니다. 다음 분석은 피치 추출을 다시 계산합니다. 계속할까요?")
        if answer == QMessageBox.StandardButton.Yes:
            self.session.clear_cache()
            self.cache_meter.soon()
            self._update_actions()

    def probe_gpu(self) -> None:
        handle = self.session.probe()
        label = self.inspector.analysis.device_info

        def done(info: dict) -> None:
            if info.get("error"):
                label.setText(f"⚠ {info['error']}  {install_script('separation')} 으로 설치할 수 있습니다.")
            elif info.get("cuda"):
                label.setText(f"✓ GPU 사용 가능: {info.get('gpu')} (CUDA {info.get('cuda_version')}, PyTorch {info.get('torch')})")
            elif info.get("hint"):
                label.setText(f"⚠ {info['hint']}")
            else:
                label.setText(f"CPU로 실행합니다. CUDA를 쓸 수 없습니다 (PyTorch {info.get('torch')}).")

        handle.finished.connect(done)

    # --- 내보내기 -----------------------------------------------------------------

    def export_dialog(self, preselect: list[str]) -> None:
        f = self.session.folder
        if f is None:
            return
        available = {n: self.session.track_audio(n) is not None for n in TRACK_LABELS}
        dlg = ExportDialog(f.name, available, str(f.paths.exports), preselect or ["vocals", "instrumental"], self,
                           no_vocal_ranges=len(self.session._applied_mask))
        if dlg.exec() != ExportDialog.DialogCode.Accepted:
            return
        jobs = dlg.jobs()
        if not jobs:
            return
        existing = [j.path for j in jobs if os.path.exists(j.path)]
        if existing:
            answer = QMessageBox.question(self, "덮어쓰기 확인", "같은 이름의 파일이 있습니다. 덮어쓸까요?\n"
                                          + "\n".join(Path(p).name for p in existing))
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.session.export([(j.track, j.path) for j in jobs], dlg.options())

    # --- 기타 -----------------------------------------------------------------

    def show_help(self) -> None:
        QMessageBox.information(self, "조작법 및 구현 현황", HELP_TEXT)

    def open_addons(self) -> None:
        """추가 기능 설치 창(SONATLAS.exe --addons)을 띄운다. 파일이 사용 중이면 설치가 실패할 수 있어 먼저 알린다."""
        exe = install_launcher()
        if exe is None:
            self._show_error("추가 기능 설치", "SONATLAS.exe를 찾지 못했습니다. SONATLAS Setup을 다시 실행해 주세요.")
            return
        answer = QMessageBox.question(self, ADDONS_MENU, "보컬 분리·가사 인식 등을 설치하는 창을 엽니다. 인터넷에서 수백 MB~수 GB를 받습니다.\n"
                                      "설치가 끝나면 SONATLAS를 다시 시작해야 쓸 수 있습니다. 계속할까요?")
        if answer == QMessageBox.StandardButton.Yes and not QProcess.startDetached(exe, ["--addons"])[0]:
            self._show_error("추가 기능 설치", f"설치 창을 열지 못했습니다.\n{exe}")

    def show_about(self) -> None:
        QMessageBox.about(self, "정보", f"<b>{APP_DISPLAY_NAME}</b> {VERSION_LABEL}<br>"
                          "Python + PySide6 보컬 분리·자동 채보 편집기 (개발 중)<br><br>"
                          "글꼴: Pretendard, JetBrains Mono (SIL OFL 1.1) · 아이콘: Lucide (ISC)<br>"
                          "보컬 분리: Demucs htdemucs (MIT), Mel-Band RoFormer 계산 코드(MIT, 가중치 미포함) · 피치·BPM: librosa (ISC)<br>"
                          "가사 인식: OpenAI Whisper (MIT) · 가사 정렬: MMS_FA 가중치 (CC-BY-NC 4.0, 비상업적 이용)")

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if not self.maybe_save():
            event.ignore()
            return
        self.exporter.close_dialog()
        if self.harmony.export_dlg is not None:
            self.harmony.export_dlg.reject()
        self.settings.setValue("window/geometry", self.saveGeometry())
        self.settings.setValue("window/splitter", self.splitter.sizes())
        f = self.session.folder
        if f is not None and self._workspace_changed(f):  # 작업 공간·재생 위치만 기록 (음표 내용은 저장 여부를 따른다)
            try:
                f.meta.ui = self._ui_state()
                f.meta.playback = self._playback_state()
                f.write_meta()
            except Exception:  # noqa: BLE001 - 닫기를 막지 않는다
                log.exception("작업 공간 상태 저장 실패")
        self.listening.shutdown()
        self.player.shutdown()
        if not self.runner.shutdown(5000):
            log.warning("백그라운드 작업이 5초 안에 끝나지 않았습니다.")
        self.session.close()
        self.autosave.shutdown()
        self.log_panel.detach()
        event.accept()
