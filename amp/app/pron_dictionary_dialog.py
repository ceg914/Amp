"""사용자 발음 사전 창 (v0.7.0 Feature H, v0.7.6에서 공통 사전과 미리보기를 더함).

이 창은 항목 목록을 고칠 뿐 저장하지 않는다. '적용'을 누르면 바뀐 항목 목록을 돌려주고, 호출한 쪽이 실행 취소 가능한
가사 편집으로 문서에 넣는다(→ 프로젝트 lyrics.json). 공통 사전은 앱 설정 폴더의 파일 하나에 저장하며 실행 취소가 되지 않는다.
파일 가져오기·내보내기는 다른 프로젝트와 사전을 나눌 때 쓴다.
"""

from __future__ import annotations

import os
from dataclasses import replace

from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from amp.lyrics.model import PronDictEntry
from amp.lyrics.pronunciation import dictionary as D

COLUMNS = ("원문", "범위", "발음", "IPA", "언어", "이전 발음", "출처")
PROJECT, COMMON = "project", "common"
BOOKS = {PROJECT: "이 프로젝트의 사전", COMMON: "내 공통 사전 (모든 프로젝트)"}
BY_HAND = "직접 입력"
LANGS = (("", "자동"), ("ko", "한국어"), ("ja", "일본어"), ("en", "영어"))
HINT = ("음절에서 직접 정한 발음 → 프로젝트 사전 → 공통 사전 → 기본 규칙 순서로 씁니다. 직접 정한 발음은 사전이 바꾸지 않습니다. "
        "공통 사전은 '적용'을 누르면 이 컴퓨터에 바로 저장되며 실행 취소되지 않습니다. "
        "단어 항목은 발음 음절 수가 가사 음절 수와 같을 때만 적용됩니다 (음절을 '.'으로 나눠 적을 수 있음). "
        "사전 값도 가사 글자에서 정한 발음이며 실제 부른 발음을 들은 것이 아닙니다.")


class PronDictionaryDialog(QDialog):
    def __init__(self, entries, parent=None, start_dir: str = "", common=None, preview=None, problem: str = "") -> None:
        """common: 공통 사전 항목 (None이면 프로젝트 사전만). preview: (프로젝트 항목, 공통 항목) → 바뀔 발음을 적은 글. problem: 공통 사전을 읽지 못한 까닭."""
        super().__init__(parent)
        self.setWindowTitle("발음 사전")
        self.setMinimumSize(760, 480)
        self.start_dir = start_dir
        self._books = {PROJECT: D.PronDictionary.of(entries), COMMON: D.PronDictionary.of(common)}
        self._which, self._preview = PROJECT, preview
        lay = QVBoxLayout(self)
        hint = QLabel(HINT)
        hint.setWordWrap(True)
        hint.setObjectName("secondary")
        lay.addWidget(hint)
        self.book = QComboBox()
        for k, label in BOOKS.items():
            self.book.addItem(label, k)
        self.book.setVisible(common is not None)
        lay.addWidget(self.book)
        if problem:
            bad = QLabel(problem + ". 여기서 공통 사전을 고쳐 적용하면 읽지 못한 파일은 이름을 바꿔 남깁니다.")
            bad.setWordWrap(True)
            bad.setProperty("role", "warning")
            lay.addWidget(bad)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumHeight(180)
        self.table.verticalHeader().setVisible(False)
        lay.addWidget(self.table)

        add = QHBoxLayout()
        self.key_edit = QLineEdit()
        self.key_edit.setPlaceholderText("원문 (예: 마음, love)")
        self.scope_combo = QComboBox()
        for k in D.SCOPES:
            self.scope_combo.addItem(D.SCOPE_LABELS[k], k)
        self.text_edit = QLineEdit()
        self.text_edit.setPlaceholderText("발음 (예: 마흠, 러.브)")
        self.ipa_edit = QLineEdit()
        self.ipa_edit.setPlaceholderText("IPA (선택)")
        self.lang_combo = QComboBox()
        for k, label in LANGS:
            self.lang_combo.addItem(label, k)
        self.btn_add = QPushButton("추가·바꾸기")
        for w_ in (self.key_edit, self.scope_combo, self.text_edit, self.ipa_edit, self.lang_combo, self.btn_add):
            add.addWidget(w_)
        lay.addLayout(add)

        row = QHBoxLayout()
        self.btn_remove = QPushButton("고른 항목 빼기")
        self.btn_import = QPushButton("파일에서 가져오기…")
        self.btn_export = QPushButton("파일로 내보내기…")
        self.btn_back = QPushButton("이전 발음으로")
        self.btn_back.setToolTip("고른 항목을 바꾸기 전의 발음으로 되돌립니다")
        self.btn_copy = QPushButton()
        self.btn_copy.setVisible(common is not None)
        for b in (self.btn_remove, self.btn_back, self.btn_copy, self.btn_import, self.btn_export):
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.effect = QLabel("")
        self.effect.setWordWrap(True)
        self.effect.setVisible(preview is not None)
        lay.addWidget(self.effect)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("적용")
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("취소")
        lay.addWidget(self.buttons)

        self.btn_add.clicked.connect(self._add)
        self.btn_remove.clicked.connect(self._remove)
        self.btn_back.clicked.connect(lambda: self.restore_rows(i.row() for i in self.table.selectedItems()))
        self.btn_copy.clicked.connect(lambda: self.copy_rows(i.row() for i in self.table.selectedItems()))
        self.book.currentIndexChanged.connect(lambda _i: self.show_book(self.book.currentData()))
        self.btn_import.clicked.connect(self._import)
        self.btn_export.clicked.connect(self._export)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.table.itemSelectionChanged.connect(self._load_selected)
        self._fill()

    @property
    def _d(self) -> D.PronDictionary:
        return self._books[self._which]

    @_d.setter
    def _d(self, value: D.PronDictionary) -> None:
        self._books[self._which] = value

    def entries(self) -> tuple[PronDictEntry, ...]:
        """프로젝트 사전의 항목."""
        return self._books[PROJECT].as_tuple()

    def common_entries(self) -> tuple[PronDictEntry, ...]:
        return self._books[COMMON].as_tuple()

    def show_book(self, which: str) -> None:
        self._which = which
        self.book.setCurrentIndex(self.book.findData(which))
        self._fill()

    def _fill(self) -> None:
        self.table.setRowCount(0)
        self.btn_copy.setText("공통 사전에도 넣기" if self._which == PROJECT else "프로젝트 사전에도 넣기")
        if self._preview is not None:
            self.effect.setText("적용하면 — " + self._preview(self.entries(), self.common_entries()))
        for e in self._d.entries.values():
            r = self.table.rowCount()
            self.table.insertRow(r)
            for c, v in enumerate((e.key, D.SCOPE_LABELS.get(e.scope, e.scope), e.text, e.ipa, dict(LANGS).get(e.language, e.language), e.before, e.source)):
                it = QTableWidgetItem(v)
                it.setData(256, (e.scope, e.key))
                self.table.setItem(r, c, it)
        self.btn_remove.setEnabled(bool(self._d))
        self.btn_export.setEnabled(bool(self._d))
        self.btn_back.setEnabled(any(e.before for e in self._d.entries.values()))
        self.btn_copy.setEnabled(bool(self._d))

    def _load_selected(self) -> None:
        rows = {i.row() for i in self.table.selectedItems()}
        if len(rows) != 1:
            return
        scope, key = self.table.item(rows.pop(), 0).data(256)
        e = self._d.entries.get((scope, key))
        if e is None:
            return
        self.key_edit.setText(e.key)
        self.scope_combo.setCurrentIndex(max(0, self.scope_combo.findData(e.scope)))
        self.text_edit.setText(e.text)
        self.ipa_edit.setText(e.ipa)
        self.lang_combo.setCurrentIndex(max(0, self.lang_combo.findData(e.language)))

    def add_entry(self, key: str, text: str, scope: str = "word", ipa: str = "", language: str = "") -> bool:
        key, text = key.strip(), text.strip()
        if not key or not text or scope not in D.SCOPES:
            return False
        self._d = self._d.add(PronDictEntry(key, text, ipa.strip(), language, scope, source=BY_HAND))
        self._fill()
        return True

    def _add(self) -> None:
        if not self.add_entry(self.key_edit.text(), self.text_edit.text(), self.scope_combo.currentData(),
                              self.ipa_edit.text(), self.lang_combo.currentData() or ""):
            QMessageBox.information(self, "발음 사전", "원문과 발음을 모두 적어 주세요.")

    def remove_rows(self, rows) -> int:
        keys = [self.table.item(r, 0).data(256) for r in sorted(set(rows)) if self.table.item(r, 0) is not None]
        for scope, key in keys:
            self._d = self._d.remove(scope, key)
        self._fill()
        return len(keys)

    def _picked(self, rows) -> list[PronDictEntry]:
        return [self._d.entries[self.table.item(r, 0).data(256)] for r in sorted(set(rows)) if self.table.item(r, 0) is not None]

    def restore_rows(self, rows) -> int:
        """고른 항목을 바꾸기 전 발음으로. IPA는 지금 발음의 것이라 비운다(적용할 때 다시 만든다)."""
        es = [e for e in self._picked(rows) if e.before]
        for e in es:
            self._d = self._d.add(replace(e, text=e.before, ipa="", before=e.text))
        self._fill()
        return len(es)

    def copy_rows(self, rows) -> int:
        """고른 항목을 다른 쪽 사전에도 넣는다."""
        es, other = self._picked(rows), COMMON if self._which == PROJECT else PROJECT
        for e in es:
            self._books[other] = self._books[other].add(replace(e, before=""))
        self._fill()
        return len(es)

    def _remove(self) -> None:
        self.remove_rows(i.row() for i in self.table.selectedItems())

    def import_file(self, path: str) -> int:
        """사전 파일 항목을 더한다(같은 키는 파일 값으로). 더한 수. 형식이 다르면 0."""
        name = os.path.basename(path)
        other = D.PronDictionary.of(replace(e, source=e.source or f"파일 {name}") for e in D.load(path).as_tuple())
        self._d = self._d.merged(other)
        self._fill()
        return len(other)

    def _import(self) -> None:
        path, _f = QFileDialog.getOpenFileName(self, "발음 사전 가져오기", self.start_dir,
                                               f"SONATLAS 발음 사전 (*{D.FILE_SUFFIX} *.json)")
        if not path:
            return
        n = self.import_file(path)
        if not n:
            QMessageBox.warning(self, "발음 사전", "읽을 수 있는 사전 항목이 없습니다 (SONATLAS 발음 사전 파일이 아니거나 비어 있음).")

    def _export(self) -> None:
        path, _f = QFileDialog.getSaveFileName(self, "발음 사전 내보내기",
                                               os.path.join(self.start_dir, "pronunciation" + D.FILE_SUFFIX),
                                               f"SONATLAS 발음 사전 (*{D.FILE_SUFFIX})")
        if not path:
            return
        try:
            D.save(path, self._d)
        except OSError as e:
            QMessageBox.warning(self, "발음 사전", f"저장하지 못했습니다: {e}")
