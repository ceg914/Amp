"""오른쪽 '화음' 탭의 '가사 인식' 쪽 (v0.7.6). 위젯은 값을 보여 주고 신호만 보낸다. 상태를 바꾸는 일은 VoiceLyricsController가 한다.

위쪽: 어떤 성부의 어떤 소리로 무슨 일을 할지 고르고 돌린다. 아래쪽: 보관한 초안을 지금 작업본과 견줘 고른 줄만 넣는다.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from amp.app import theme
from amp.app.model_consent import MMS_NOTICE
from amp.app.widgets.harmony_panel import _page, button, fill, fmt_time, hint, table, warn_label
from amp.engine.harmony import lyric_plan as LP
from amp.lyrics import budget as BG
from amp.lyrics import draft as DR

LANGUAGES = {"auto": "자동 (모델이 판단)", "ko": "한국어", "ja": "일본어", "en": "영어"}
JOBS = {DR.ASR: "가사 인식 (새 초안)", DR.ALIGN: "기존 가사 시간 맞추기", DR.BOUNDS: "발성 경계 검토"}
JOB_HINTS = {DR.ASR: "Whisper로 새 초안을 만듭니다. 있는 가사는 읽지도 바꾸지도 않습니다.",
             DR.ALIGN: "글자는 그대로 두고 음절 시간 후보만 찾습니다. 가사 인식(Whisper)은 다시 하지 않습니다. 직접 정한 시각은 기준으로 삼고 바꾸지 않습니다.",
             DR.BOUNDS: "음절의 시작·끝과 다시 소리 낸 자리를 파형에서 재어 제안합니다. 모델을 쓰지 않습니다."}
WHOLE, LOOP = "region", "loop"
SPANS = {WHOLE: "화음 구간 전체", LOOP: "반복 구간"}
TARGETS = {"all": "모든 음절", "changed": "시간이 없거나 바뀐 음절", "selected": "'성부 가사' 표에서 고른 음절",
           "risk": "크게 어긋났을 구간만 짧게 잘라 다시 (실험)"}
READY, CHECK, NONE = "✓ 준비됨", "? 듣고 확인", "✕ 쓸 수 없음"
MINUTES = {0: "자동", 3: "3분", 5: "5분", 10: "10분", 20: "20분", 30: "30분", 60: "60분"}  # 성부 하나의 인식 시간 (v0.7.6.1)
CHECK_ROLE = Qt.ItemDataRole.CheckStateRole


def check_table(headers: tuple[str, ...], stretch: int) -> QTableWidget:
    t = table(headers, stretch)
    t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    return t


def fill_checks(t: QTableWidget, rows: list[tuple], data: list, on: list[bool | None]) -> None:
    """첫 칸에 고르는 상자를 둔다. None이면 고를 수 없는 줄."""
    fill(t, rows, data)
    t.blockSignals(True)
    for r, v in enumerate(on):
        it: QTableWidgetItem = t.item(r, 0)
        if v is None:
            it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
        else:
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if v else Qt.CheckState.Unchecked)
    t.blockSignals(False)
    t.resizeColumnToContents(0)
    t.setColumnWidth(0, t.columnWidth(0) + 14)


def checked(t: QTableWidget) -> list:
    return [t.item(r, 0).data(Qt.ItemDataRole.UserRole) for r in range(t.rowCount()) if t.item(r, 0).data(CHECK_ROLE) is not None and t.item(r, 0).checkState() == Qt.CheckState.Checked]


class VoiceLyricsPage(QWidget):
    choiceChanged = Signal()  # 소리·범위·성부 표를 바꿨다
    planChanged = Signal()  # 넣을 줄을 바꿨다

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        page, lay = _page()
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(page)
        lay.addWidget(hint("성부마다 분리해 둔 소리로 가사를 인식하거나 시간을 맞춥니다. 결과는 초안으로만 보관하고, 고른 줄만 작업본에 넣습니다. "
                           "모델이나 소리가 없어도 '성부 가사' 쪽에서 직접 입력하고 음표에 이을 수 있습니다."))
        self.work_box = box = QGroupBox("소리에서 만들기")
        v = QVBoxLayout(box)
        self.form = f = QFormLayout()
        self.job, self.source, self.span, self.target, self.language = (QComboBox() for _ in range(5))
        for c, items in ((self.job, JOBS), (self.span, SPANS), (self.target, TARGETS), (self.language, LANGUAGES)):
            for k, label in items.items():
                c.addItem(label, k)
        self.source.setToolTip("어느 분리 결과의 파형을 쓸지. 경계 보정본(L1)은 직접 골랐을 때만 씁니다")
        self.source.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.source.setMinimumContentsLength(14)
        f.addRow("작업", self.job)
        f.addRow("분리 결과", self.source)
        f.addRow("범위", self.span)
        self.target.setToolTip("시간 맞추기에서 새로 찾을 음절. '짧게 잘라 다시'는 개발에 쓰지 않은 자료에서 더 정확해지지 않았습니다. 들어 보고 고르세요")
        f.addRow("대상", self.target)
        f.addRow("언어", self.language)
        r = QHBoxLayout()
        self.recognizer = hint("")
        self.choose_model = button("모델 바꾸기…", "인식에 쓸 모델을 고르고 이용 조건을 봅니다. 기본은 Whisper입니다")
        r.addWidget(self.recognizer, 1)
        r.addWidget(self.choose_model)
        self.model_row = r
        f.addRow("인식 모델", r)
        self.minutes, self.retries, self.second = QComboBox(), QComboBox(), QComboBox()
        for k, label in MINUTES.items():
            self.minutes.addItem(label, k)
        for k in range(BG.RANGES["retries"][0], BG.RANGES["retries"][1] + 1):
            self.retries.addItem(f"{k}번" + (" (기본)" if k == BG.DEFAULT.retries else " (0.7.6과 같음)" if k == BG.LIKE_076.retries else ""), k)
        self.retries.setCurrentIndex(self.retries.findData(BG.DEFAULT.retries))
        self.minutes.setToolTip("성부 하나의 인식에 쓸 가장 긴 시간. 다 쓰면 거기까지의 초안을 보관하고 듣지 못한 구간을 따로 적습니다. 자동은 첫 30초를 듣는 데 걸린 시간에 맞춥니다. 모델을 불러오는 시간은 넣지 않습니다")
        self.retries.setToolTip("확신이 낮은 창을 다시 듣는 횟수. 같은 말만 되풀이한 시도는 세지 않습니다. 늘리면 오래 걸리고, 말이 더 나온다고 맞는 것은 아닙니다")
        f.addRow("최대 시간", self.minutes)
        f.addRow("창마다 다시 듣기", self.retries)
        for on, label in ((0, "글자가 없는 구간만"), (1, "되풀이해 부른 자리와 짧은 줄까지")):  # v0.8.1
            self.second.addItem(label + (" (기본)" if bool(on) == BG.DEFAULT.thin else ""), on)
        self.second.setCurrentIndex(self.second.findData(int(BG.DEFAULT.thin)))
        self.second.setToolTip("받아쓴 뒤 한 번 더 들을 자리.\n글자가 없는 구간만: 0.8.0과 같습니다.\n되풀이해 부른 자리와 짧은 줄까지: 소리는 긴데 글자가 몇 없는 줄과 어떤 낱말도 맡지 못한 소리를 "
                               "소절마다 짧게 끊어 다시 듣습니다. 같은 구절을 여러 번 부른 노래에서 빠진 줄이 줄지만, 그만큼 오래 걸리고 틀린 글자가 더해질 수 있습니다")
        f.addRow("빠진 데 다시 듣기", self.second)
        v.addLayout(f)
        self.job_hint = hint("")
        v.addWidget(self.job_hint)
        self.align_terms = hint(MMS_NOTICE)  # 고르는 자리에서 이용 조건을 보인다 (v0.8.6)
        self.align_terms.setVisible(False)
        self.job.currentIndexChanged.connect(lambda _i: self.align_terms.setVisible(self.job.currentData() == DR.ALIGN))
        v.addWidget(self.align_terms)
        self.voices = check_table(("성부", "소리", "상태"), 1)
        self.voices.setToolTip("작업할 성부. 여럿을 고르면 하나씩 차례로 하고 결과도 따로 보관합니다")
        v.addWidget(self.voices)
        self.detail = hint("")
        self.detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.detail)
        self.doubt = warn_label()
        v.addWidget(self.doubt)
        r = QHBoxLayout()
        self.hear = button("이 소리 듣기", "고른 성부에 쓸 분리 파형만 반복해서 들려줍니다")
        self.confirm = button("이 성부가 맞음", "듣고 난 뒤에 누를 수 있습니다. 슬롯이나 성부가 바뀌면 다시 확인합니다")
        self.fix_map = button("슬롯 바꾸기…", "'음원 분리' 쪽에서 이 성부와 이을 슬롯을 고칩니다")
        for b in (self.hear, self.confirm, self.fix_map):
            r.addWidget(b)
        v.addLayout(r)
        self.model_state = hint("")
        v.addWidget(self.model_state)
        r = QHBoxLayout()
        self.run = button("초안 만들기", "고른 성부의 초안을 만듭니다. 작업본은 바꾸지 않습니다", primary=True)
        self.cancel = button("취소", "지금 하는 성부를 멈춥니다. 이미 끝난 성부의 초안은 남습니다")
        r.addWidget(self.run, 1)
        r.addWidget(self.cancel)
        v.addLayout(r)
        r = QHBoxLayout()
        self.common = button("나누지 않은 보컬로 공통 초안…", "성부별 파형을 쓸 수 없을 때만 씁니다. 어느 성부가 부른 말인지 알 수 없어 성부별 인식으로 세지 않습니다")
        self.models = button("모델 관리…")
        r.addWidget(self.common, 1)
        r.addWidget(self.models)
        v.addLayout(r)
        self.status = hint("")
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.status)
        lay.addWidget(box)

        self.draft_box = box = QGroupBox("초안 비교와 넣기")
        v = QVBoxLayout(box)
        r = QHBoxLayout()
        self.drafts = QComboBox()
        self.drafts.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.drafts.setMinimumContentsLength(14)
        self.drafts.setToolTip("이 화음 구간에 보관한 초안. 새로 만든 것부터 나옵니다")
        self.remove = button("지우기…", "고른 초안 파일을 프로젝트에서 지웁니다")
        self.compare = button("비교…", "보관한 다른 초안과 같은 시간축에 나란히 놓고 봅니다")
        r.addWidget(self.drafts, 1)
        r.addWidget(self.compare)
        r.addWidget(self.remove)
        v.addLayout(r)
        self.info = hint("")
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.info)
        self.into_row = QWidget()
        r = QHBoxLayout(self.into_row)
        r.setContentsMargins(0, 0, 0, 0)
        self.into = QComboBox()
        self.into.setToolTip("공통 초안을 넣을 성부. 그 성부가 실제로 이 말을 부르는지는 확인하지 않았습니다")
        r.addWidget(QLabel("넣을 성부"))
        r.addWidget(self.into, 1)
        v.addWidget(self.into_row)
        self.stale = warn_label()
        v.addWidget(self.stale)
        self.plan = check_table(("넣기", "초안", "지금", "시각"), 1)
        self.plan.setSelectionMode(QAbstractItemView.SelectionMode.ContiguousSelection)  # v0.8.3: 이어진 음절을 골라 그 구간만 다시 맞춘다
        self.plan.setMinimumHeight(190)
        v.addWidget(self.plan)
        self.why = hint("")
        self.why.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.why)
        r = QHBoxLayout()
        self.only_review = QCheckBox("확인할 줄만")
        self.only_review.setToolTip("깨끗하게 더할 수 있는 줄과 이미 같은 줄을 감춥니다")
        self.part = QComboBox()
        for text, key in (("시작과 끝", LP.BOTH), ("끝만", LP.END), ("시작만", LP.START)):
            self.part.addItem(text, key)
        self.part.setToolTip("경계 검토의 제안 가운데 넣을 쪽. 합성 합창에서 끝은 이 제안을 받는 편이 나았고, 분리한 소리의 시작은 그대로 두는 편이 조금 나았습니다")
        self.loop = button("이 자리 반복", "고른 줄의 자리를 반복해서 듣습니다. 줄을 두 번 눌러도 됩니다")
        r.addWidget(self.only_review)
        r.addWidget(self.part)
        r.addWidget(self.loop)
        v.addLayout(r)
        self.risk_box = QWidget()  # v0.8.1: 크게 어긋났을 구간을 하나씩 넘기며 듣고 고친다
        q = QVBoxLayout(self.risk_box)
        q.setContentsMargins(0, 0, 0, 0)
        r = QHBoxLayout()
        self.risk_prev = button("◀ 이전", "앞의 의심 구간으로 가서 반복합니다")
        self.risk_next = button("다음 ▶", "다음 의심 구간으로 가서 반복합니다")
        self.risk_state = QLabel("")
        self.risk_state.setWordWrap(True)
        r.addWidget(self.risk_prev)
        r.addWidget(self.risk_state, 1)
        r.addWidget(self.risk_next)
        q.addLayout(r)
        self.risk_why = hint("")
        self.risk_why.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        q.addWidget(self.risk_why)
        r = QHBoxLayout()
        self.pin_of = QComboBox()
        self.pin_of.setToolTip("이 구간에서 시작을 직접 정할 음절. 구간의 첫 음절과 끝 음절을 정하면 가장 잘 맞습니다")
        self.pin_here = button("재생 위치를 시작으로", "고른 음절이 지금 재생 위치에서 시작한다고 정합니다. 가사는 바꾸지 않습니다")
        self.pin_clear = button("정한 시작 지우기", "아직 다시 맞추지 않은 시작점을 지웁니다")
        for b in (self.pin_of, self.pin_here, self.pin_clear):
            r.addWidget(b)
        q.addLayout(r)
        r = QHBoxLayout()
        self.refit = button("이 구간만 다시 맞추기", "이 구간의 음절만 새로 놓아 새 초안을 만듭니다. 앞뒤 음절과 직접 정한 시각은 움직이지 않습니다. 앞의 초안은 그대로 남습니다")
        self.only_changed = button("바뀐 음절만 고르기", "방금 다시 맞춘 음절만 넣기로 고릅니다")
        self.go_back = button("앞의 초안으로", "이 구간을 고치기 전의 초안을 다시 엽니다")
        for b in (self.refit, self.only_changed, self.go_back):
            r.addWidget(b)
        q.addLayout(r)
        v.addWidget(self.risk_box)
        self.spots_label = hint("확인할 자리: 두 번 누르면 그 자리로 가서 초안을 만든 파형을 반복합니다. 여기 없는 줄도 틀릴 수 있습니다")
        v.addWidget(self.spots_label)
        self.spots = table(("때", "까닭"), 1)
        self.spots.setToolTip("가사로 넣지 않았거나 의심할 까닭이 있는 자리. 여기 적힌 것은 자동 판단이라 틀릴 수 있습니다")
        v.addWidget(self.spots)
        self.leak_box = QWidget()
        q = QVBoxLayout(self.leak_box)
        q.setContentsMargins(0, 0, 0, 0)
        r = QHBoxLayout()
        self.leak_run = button("다른 성부와 견주기", "이 초안의 줄마다 다른 성부가 같은 때에 부른 말, 소리 크기, 음, 파형을 견줘 새어 든 말인지 살핍니다. 가사를 옮기거나 지우지 않습니다")
        self.leak_state = hint("")
        r.addWidget(self.leak_run)
        r.addWidget(self.leak_state, 1)
        q.addLayout(r)
        self.leaks = table(("판정", "이 성부의 말", "상대", "때"), 1)
        q.addWidget(self.leaks)
        self.leak_why = hint("")
        self.leak_why.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        q.addWidget(self.leak_why)
        r = QHBoxLayout()
        self.leak_mine = button("이 성부 듣기", "고른 줄의 자리를 이 성부의 파형으로 반복합니다")
        self.leak_other = button("상대 듣기", "같은 자리를 상대 성부의 파형으로 반복합니다")
        self.leak_pick = button("넣기에서 빼기", "이 줄을 작업본에 넣을 줄에서 빼거나 다시 넣습니다. 초안의 글자는 그대로 둡니다")
        self.leak_give = button("상대 가사에 더하기", "이 줄을 상대 성부의 작업본 가사에 시각과 함께 더하고, 이 성부에는 넣지 않습니다. 상대에게 이미 있는 가사는 그대로 둡니다. 실행 취소할 수 있습니다")
        for b in (self.leak_mine, self.leak_other, self.leak_pick, self.leak_give):
            r.addWidget(b)
        q.addLayout(r)
        v.addWidget(self.leak_box)
        self.link = QCheckBox("넣은 음절을 비어 있는 음표에 이어 보기")
        self.link.setChecked(True)
        self.link.setToolTip("이미 다른 음절이 가진 음표와 확정한 연결은 건드리지 않습니다")
        v.addWidget(self.link)
        self.counts = QLabel("")
        self.counts.setFont(theme.mono_font())
        self.counts.setWordWrap(True)
        v.addWidget(self.counts)
        r = QHBoxLayout()
        self.keep = button(LP.KEEP_DRAFT, "작업본을 바꾸지 않고 이 초안을 닫습니다. 초안은 목록에 남습니다", primary=True)
        self.apply = button("고른 줄을 작업본에 넣기", "실행 취소 한 번으로 되돌릴 수 있습니다")
        r.addWidget(self.keep)
        r.addWidget(self.apply)
        v.addLayout(r)
        lay.addWidget(box)
        lay.addStretch(1)
        for c in (self.job, self.source, self.span, self.target, self.language):
            c.currentIndexChanged.connect(lambda _i: self.choiceChanged.emit())
        self.voices.itemSelectionChanged.connect(self.choiceChanged.emit)
        self.voices.itemChanged.connect(lambda _i: self.choiceChanged.emit())
        self.plan.itemChanged.connect(lambda _i: self.planChanged.emit())

    def show_plan(self, rows, on: set[str]) -> None:
        cells = [(f"{LP.MARKS[r.kind]} {LP.LABELS[r.kind]}", r.text, r.before or (fmt_time(r.old[0]) if r.old is not None else "—"), fmt_time(r.start)) for r in rows]
        fill_checks(self.plan, cells, [r.key for r in rows], [r.key in on if r.selectable else None for r in rows])
        for i, r in enumerate(rows):
            self.plan.item(i, 0).setToolTip("\n".join((LP.LABELS[r.kind], *r.why)))

    def show_spots(self, rows: list[tuple[float, float, str]]) -> None:
        t = self.spots
        fill(t, [(f"{fmt_time(a)}~{fmt_time(b)}", why.split("\n")[0]) for a, b, why in rows], [(a, b) for a, b, _w in rows])
        for i, (_a, _b, why) in enumerate(rows):
            t.item(i, 1).setToolTip(why)
        for w in (t, self.spots_label):
            w.setVisible(bool(rows))
        t.setFixedHeight(t.horizontalHeader().sizeHint().height() + sum(t.rowHeight(i) for i in range(min(6, len(rows)))) + 6)

    def show_leaks(self, rows: list, names: dict[str, str]) -> None:
        """rows: lyric_leak.Verdict들. 누설 의심과 판단 보류가 먼저 나온다."""
        t = self.leaks
        fill(t, [(v.label, v.text, names.get(v.other, "—") if v.other else "—", fmt_time(v.start)) for v in rows], [v.line for v in rows])
        for i, v in enumerate(rows):
            t.item(i, 0).setToolTip(v.why)
        for w in (t, self.leak_why, self.leak_mine, self.leak_other, self.leak_pick, self.leak_give):
            w.setVisible(bool(rows))
        t.setFixedHeight(t.horizontalHeader().sizeHint().height() + sum(t.rowHeight(i) for i in range(min(6, len(rows)))) + 6)

    def show_voices(self, rows: list[tuple], ids: list[str], on: list[bool]) -> None:
        t = self.voices
        fill_checks(t, rows, ids, on)
        t.setFixedHeight(t.horizontalHeader().sizeHint().height() + sum(t.rowHeight(i) for i in range(min(5, len(rows)))) + 6)


def score_text(r: LP.Row, asr: bool) -> str:
    """점수는 모델이 낸 값 그대로다. 없으면 없다고 적는다."""
    num = lambda x: "정보 없음" if x is None else f"{x:.2f}"  # noqa: E731
    return (f"인식 점수 {num(r.heard)} · " if asr else "") + f"정렬 점수 {num(r.fit)} (모델이 낸 값이며 정확도가 아닙니다)"
