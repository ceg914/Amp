"""파일 스키마 이름·버전과 마이그레이션.

각 JSON 파일은 ``schema`` (종류)와 ``schema_version`` 을 가진다.
구조를 바꿀 때는 버전을 올리고 ``MIGRATIONS[종류][이전버전]`` 에 변환 함수를 등록한다.
불러올 때 ``migrate`` 가 버전을 한 단계씩 올린다. 더 새로운 버전 파일은 열지 않는다.
"""

from __future__ import annotations

from typing import Callable

from amp.core.errors import ProjectFormatError

PROJECT = "sonatlas.project"
PITCH = "sonatlas.pitch"
NOTES = "sonatlas.notes"
TEMPO = "sonatlas.tempo"
LYRICS = "sonatlas.lyrics"
ALIGNMENT = "sonatlas.alignment"
REVIEW = "sonatlas.review"  # STEP 5: 분석 오류 검토 상태
REFERENCE = "sonatlas.reference_score"  # STEP 5: 가져온 참조 악보와 정렬
HYBRID = "sonatlas.hybrid"  # v0.6: Hybrid 보컬 구간 계획
SUGGESTIONS = "sonatlas.suggestions"  # v0.6: 교정 제안
BASS = "sonatlas.bass"  # v0.6.3: 베이스 TAB (옵션·자동 분석·작업본)
PROTECT = "sonatlas.protect"  # v0.7.4.2: 메인 보컬의 보호 구간
EXPORT_SETTINGS = "sonatlas.export_settings"  # v0.7.4.2: 프로젝트별 내보내기 설정
EXPORT_PRESET = "sonatlas.export_preset"  # v0.7.4.2: 사용자 내보내기 프리셋
HARMONY = "sonatlas.harmony"  # v0.7.4: 화음 구간 목록
HARMONY_REGION = "sonatlas.harmony_region"  # v0.7.4: 구간 하나의 작업본 (성부·음표·가사·검토 표시)
HARMONY_RESULT = "sonatlas.harmony_result"  # v0.7.4: 구간 자동 분석 결과 하나 (바꾸지 않음)
HARMONY_PROTECT = "sonatlas.harmony_protect_recovery"  # v0.7.4.3: 화음 보호 구간의 복구 자료
HARMONY_VOICE_RESULTS = "sonatlas.harmony_voice_results"  # v0.7.5.1: 성부 하나에 반영한 재채보 결과의 색인
HARMONY_VOICE_LYRICS = "sonatlas.harmony_voice_lyrics"  # v0.7.6: 성부 가사의 원문·잠금·지운 가사 사본
HARMONY_LYRIC_DRAFT = "sonatlas.harmony_lyric_draft"  # v0.7.6: 성부 가사 초안 하나 (바꾸지 않음)
HARMONY_VOICE_PHONES = "sonatlas.harmony_voice_phones"  # v0.8.0: 성부 가사의 음소 시각 사본
HARMONY_LYRIC_LEAKS = "sonatlas.harmony_lyric_leaks"  # v0.8.0: 성부 사이 누설을 견준 근거. 없으면 다시 잰다

CURRENT = {PROJECT: 1, PITCH: 1, NOTES: 2, TEMPO: 1, LYRICS: 2, ALIGNMENT: 3, REVIEW: 1, REFERENCE: 1, HYBRID: 1,
           SUGGESTIONS: 1, BASS: 1, PROTECT: 1, EXPORT_SETTINGS: 1,
           EXPORT_PRESET: 1, HARMONY: 1, HARMONY_REGION: 1, HARMONY_RESULT: 1, HARMONY_PROTECT: 1,
           HARMONY_VOICE_RESULTS: 1, HARMONY_VOICE_LYRICS: 1, HARMONY_LYRIC_DRAFT: 1, HARMONY_LYRIC_LEAKS: 1, HARMONY_VOICE_PHONES: 1}

LABELS = {PROJECT: "프로젝트 파일", PITCH: "피치 분석 파일", NOTES: "음표 파일", TEMPO: "템포 파일",
          LYRICS: "가사 파일", ALIGNMENT: "가사 정렬 파일", REVIEW: "검토 상태 파일", REFERENCE: "참조 악보 파일",
          HYBRID: "Hybrid 구간 파일", SUGGESTIONS: "교정 제안 파일", BASS: "베이스 TAB 파일",
          PROTECT: "보호 구간 파일", EXPORT_SETTINGS: "내보내기 설정 파일", EXPORT_PRESET: "내보내기 프리셋 파일",
          HARMONY: "화음 구간 목록 파일", HARMONY_REGION: "화음 구간 파일", HARMONY_RESULT: "화음 분석 결과 파일",
          HARMONY_PROTECT: "화음 보호 구간 복구 자료", HARMONY_VOICE_RESULTS: "재채보 결과 색인",
          HARMONY_VOICE_LYRICS: "성부 가사 기록 사본", HARMONY_LYRIC_DRAFT: "성부 가사 초안", HARMONY_LYRIC_LEAKS: "성부 사이 누설 근거",
          HARMONY_VOICE_PHONES: "성부 음소 시각 사본"}


def _notes_v1_to_v2(d: dict) -> dict:
    """STEP 3: 가사를 notes.json 밖(lyrics.json·alignment.json)으로 옮긴다.

    v1의 edits.lyrics와 음표 syllable_id는 ``legacy_lyrics`` 로 모아 두고, 불러오는 쪽이 새 형식으로 바꾼다.
    """
    edits = dict(d.get("edits") or {})
    legacy: dict = {}
    lyr = edits.pop("lyrics", None)
    if isinstance(lyr, dict) and lyr.get("syllables"):
        legacy["lyrics"] = lyr
    links = {}
    notes = []
    for n in edits.get("notes") or ():
        n = dict(n)
        sid = n.pop("syllable_id", None)
        if sid:
            links[str(n.get("id"))] = str(sid)
        notes.append(n)
    edits["notes"] = notes
    if links:
        legacy["note_links"] = links
    d["edits"] = edits
    an = d.get("analysis")
    if isinstance(an, dict):
        an = dict(an)
        an.pop("lyrics", None)
        an["notes"] = [{k: v for k, v in n.items() if k != "syllable_id"} for n in an.get("notes") or ()]
        d["analysis"] = an
    if legacy:
        d["legacy_lyrics"] = legacy
    return d


def _alignment_v1_to_v2(d: dict) -> dict:
    """STEP 3.5: 연결에 역할(role: 접근음)이 생겼다. v1 연결은 모두 보통 연결이라 값은 바꾸지 않는다."""
    return d


def _lyrics_v1_to_v2(d: dict) -> dict:
    """STEP 4: 음절별 발음(pronunciation)이 생겼다. v1에는 발음이 없으므로 그대로 두고, 여는 쪽이 자동 발음을 만든다."""
    return d


def _alignment_v2_to_v3(d: dict) -> dict:
    """STEP 4: 음절마다 사용자가 정한 멜리스마 판정(melisma)이 생겼다. v2에는 없으므로 값은 바꾸지 않는다."""
    return d


# 종류 → {이전 버전: (dict → dict)}
MIGRATIONS: dict[str, dict[int, Callable[[dict], dict]]] = {k: {} for k in CURRENT}
MIGRATIONS[NOTES][1] = _notes_v1_to_v2
MIGRATIONS[ALIGNMENT][1] = _alignment_v1_to_v2
MIGRATIONS[LYRICS][1] = _lyrics_v1_to_v2
MIGRATIONS[ALIGNMENT][2] = _alignment_v2_to_v3


def stamp(kind: str, body: dict) -> dict:
    return {"schema": kind, "schema_version": CURRENT[kind], **body}


def migrate(kind: str, data: object) -> tuple[dict, bool]:
    """(최신 버전 dict, 마이그레이션 여부)."""
    label = LABELS.get(kind, kind)
    if not isinstance(data, dict) or data.get("schema") != kind:
        raise ProjectFormatError(f"{label} 형식이 올바르지 않습니다.")
    try:
        version = int(data.get("schema_version", 0))
    except (TypeError, ValueError):
        raise ProjectFormatError(f"{label}의 버전 정보가 올바르지 않습니다.") from None
    current = CURRENT[kind]
    if version > current:
        raise ProjectFormatError(f"{label}이(가) 더 새로운 버전(v{version})에서 저장되었습니다. 프로그램을 업데이트해 주세요.")
    migrated = False
    while version < current:
        step = MIGRATIONS[kind].get(version)
        if step is None:
            raise ProjectFormatError(f"{label} v{version}을(를) 변환할 방법이 없습니다.")
        data = step(dict(data))
        version += 1
        data["schema_version"] = version
        migrated = True
    return data, migrated
