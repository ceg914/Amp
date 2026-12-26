"""실제 보컬로 화음 분석 방식을 견주는 도구 (v0.7.4.5, 명세 3장). 자료는 사용자 컴퓨터에만 둔다. 내려받지도 보내지도 않는다.

    python -m amp.devtools.harmony_real_eval init 폴더                 빈 등록 파일(songs.json)과 CSV 예시를 만든다
    python -m amp.devtools.harmony_real_eval check 폴더/songs.json     경로·샘플레이트·길이·시간 정렬·분할을 검사한다
    python -m amp.devtools.harmony_real_eval run 폴더/songs.json --split dev      A(v2)·B(v3) 평가. 성부 수 자동
    python -m amp.devtools.harmony_real_eval run 폴더/songs.json --split final --known-count --out 결과.json
    python -m amp.devtools.harmony_real_eval run 폴더/songs.json --split dev --separation     v0.7.5: 성부 음원 분리의 음질과 다시 채보까지 (voice_sep_eval의 A~E)
    python -m amp.devtools.harmony_real_eval run 폴더/songs.json --split dev --separation --joins     v0.7.5.1: 30초 경계의 이음 방식 S0~S3과 D의 새 후보까지 (voice_join_eval)
    python -m amp.devtools.harmony_real_eval run 폴더/songs.json --split dev --separation --fix     v0.7.5.2: S0와 30초 경계 보정본, 보정본을 다시 채보한 열까지 (voice_patch_eval)

등록 형식 (songs.json)
    {"version": 1, "songs": [{
        "song": "곡01",                 결과에 적힐 이름표. 노래 제목이 아니어도 된다
        "split": "dev",                 dev(조정에 써도 됨) 또는 final(한 번만 채점). 곡 단위로 나눈다
        "original": "녹음01",            원본 녹음의 이름표. 같은 녹음에서 나온 분리본·변형본·다른 구간은 같은 이름이어야 한다
        "permission": "직접 녹음, 부른 사람 모두 동의",   쓸 권한의 근거. 비어 있으면 실행하지 않는다
        "in_training": "unknown",       모델 훈련에 쓰였는가: no | yes | unknown
        "excerpts": [{
            "id": "1절", "mix": "곡01/합창.wav", "start": 0.0, "end": 42.0,
            "voices": [{"name": "소프라노", "stem": "곡01/소프라노.wav", "offset": 0.0,
                        "f0": "곡01/소프라노_f0.csv", "f0_source": "manual", "notes": "곡01/소프라노_음표.csv", "notes_source": "manual"}]}]}]}
- 경로는 등록 파일이 있는 폴더를 기준으로 적는다. offset(초)은 stem·f0·notes의 0초가 mix의 몇 초인가
- f0 CSV: 시간(초),Hz (0 또는 빈칸 = 무성). notes CSV: 시작(초),끝(초),MIDI 음높이. 첫 줄이 제목이어도 된다
- f0_source·notes_source: manual(사람이 단 주석) 또는 derived(독립 성부에서 얻은 근사). f0가 없고 stem만 있으면 stem을 pYIN으로 분석해 근사 참조로 쓴다
- 성부별 f0도 stem도 없으면 채점하지 않는다 (청취·편집 검토만). 음표 주석이 없는 자료에서는 음표 시작·끝 정확도를 내지 않는다

채점
- 피치·음표·성부 배정은 harmony_track_eval, 성부 쌍 뒤바뀜은 harmony_link_eval과 같은 함수. 구간 전체에서 정답 성부와 추정 성부를 한 번만 짝지으므로 중간에 뒤바뀌면 뒷부분이 모두 감점된다
- 곡 하나가 표본 하나다. 곡 안의 구간은 개수를 더한 뒤, 곡을 다시 뽑아(2,000회) 차이의 95% 구간을 낸다. 같은 곡의 프레임을 독립 표본으로 세지 않는다
- 합성 자료의 점수와 한 표에 섞지 않는다. 기본 방식을 바꿀지는 이 도구가 정하지 않는다
- 분리 음질(--separation)은 모든 성부에 stem이 있는 구간에서만 낸다. SI-SDR은 몇 샘플만 어긋나도 크게 떨어지므로 check가 샘플 단위로 견준다. 방법은 voice_sep_score, 규칙은 docs/eval_v075/rules.md
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

VERSION = 1
FR = 100
SPLITS = ("dev", "final")
SOURCES = ("manual", "derived")
MIN_SONGS = 5  # 이보다 적으면 구간 대신 곡별 결과로 읽으라고 적는다
LAG_MAX_S, LAG_WARN_S, LAG_BAD_S = 0.5, 0.02, 0.05
COLUMNS = ("harmonic_v2", "harmonic_v3")
JOINED = "vespa_revoice_joined"  # D의 새 후보: 겹쳐 이은 분리(S3)를 다시 채보한다. 30초 이하에서는 vespa_revoice와 같다
FIXED = "vespa_revoice_fixed"  # D의 v0.7.5.2 후보: 30초 경계의 클릭을 고친 분리를 다시 채보한다. 고친 자리가 없으면 vespa_revoice와 같다
EMPTY = {"version": VERSION, "songs": []}
EXAMPLE = {"song": "곡01", "split": "dev", "original": "녹음01", "permission": "", "in_training": "unknown",
           "excerpts": [{"id": "1절", "mix": "곡01/합창.wav", "start": 0.0, "end": 30.0,
                         "voices": [{"name": n, "stem": f"곡01/{n}.wav", "offset": 0.0, "f0": "", "f0_source": "derived", "notes": "", "notes_source": "manual"}
                                    for n in ("소프라노", "알토")]}]}


def init(folder: str | Path) -> Path:
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    p = d / "songs.json"
    if p.exists():
        raise FileExistsError("이미 songs.json이 있습니다. 덮어쓰지 않았습니다.")
    p.write_text(json.dumps(EMPTY, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (d / "songs_예시.json").write_text(json.dumps({"version": VERSION, "songs": [EXAMPLE]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (d / "f0_예시.csv").write_text("시간,Hz\n0.00,0\n0.01,440.0\n0.02,440.5\n", encoding="utf-8-sig")
    (d / "음표_예시.csv").write_text("시작,끝,음높이\n0.010,0.500,69\n", encoding="utf-8-sig")
    (d / ".gitignore").write_text("*\n", encoding="utf-8")  # 저장소 안에 만들어도 음원과 등록 정보가 올라가지 않게
    return p


def load(path: str | Path) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(d, dict) or d.get("version") != VERSION or not isinstance(d.get("songs"), list):
        raise ValueError(f"등록 파일 형식이 아닙니다 (version {VERSION}과 songs 목록이 있어야 합니다).")
    return d


# --- 읽기 --------------------------------------------------------------------------------------

def _rows(path: Path, n: int) -> np.ndarray:
    out = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.reader(f)):
            if not row or not "".join(row).strip():
                continue
            try:
                out.append([float(x) if x.strip() else 0.0 for x in (row + [""] * n)[:n]])
            except ValueError:
                if i:
                    raise ValueError(f"{i + 1}번째 줄을 숫자로 읽지 못했습니다.") from None
    return np.array(out, dtype=np.float64).reshape(-1, n)


def read_f0(path: Path, offset: float, start: float, end: float) -> np.ndarray:
    """CSV → 구간의 100fps f0 (NaN = 무성). 가장 가까운 표본을 쓰고, 표본에서 20ms 넘게 떨어진 곳은 무성으로 둔다."""
    a = _rows(path, 2)
    if len(a) < 2 or not (np.diff(a[:, 0]) > 0).all():
        raise ValueError("시간이 오름차순이 아니거나 표본이 2개보다 적습니다.")
    if (a[:, 1] < 0).any() or not np.isfinite(a).all():
        raise ValueError("음수나 숫자가 아닌 값이 있습니다.")
    t = start + np.arange(int(round((end - start) * FR)) + 1) / FR
    x = a[:, 0] + offset
    i = np.clip(np.searchsorted(x, t), 1, len(x) - 1)
    i = np.where(t - x[i - 1] <= x[i] - t, i - 1, i)
    return np.where((np.abs(x[i] - t) <= 0.02) & (a[i, 1] > 0), a[i, 1], np.nan)


def read_notes(path: Path, offset: float, start: float, end: float) -> list[tuple[float, float, int]]:
    a = _rows(path, 3)
    if len(a) and ((a[:, 1] <= a[:, 0]).any() or (a[:, 2] < 0).any() or (a[:, 2] > 127).any()):
        raise ValueError("끝이 시작보다 빠르거나 음높이가 0~127 밖인 줄이 있습니다.")
    return [(max(s + offset, start) - start, min(e + offset, end) - start, int(round(p))) for s, e, p in a if e + offset > start and s + offset < end]


def _mono(path: Path) -> tuple[np.ndarray, int]:
    from amp.audio.decoder import load_audio

    a = load_audio(str(path))
    return a.mono(), a.sample_rate


def _energy(y: np.ndarray, sr: int, offset: float, dur: float) -> np.ndarray:
    """100fps 소리 크기 (dB). offset만큼 밀어 mix의 시간에 맞춘다."""
    hop, n = sr / FR, int(dur * FR)
    edge = (np.arange(n + 1) * hop - offset * sr).astype(int)
    c = np.concatenate([[0.0], np.cumsum(np.asarray(y, dtype=np.float64) ** 2)])
    e = np.diff(c[np.clip(edge, 0, len(y))])
    return 10 * np.log10(e / hop + 1e-9)


def lag(mix: np.ndarray, other: np.ndarray) -> tuple[float, float]:
    """other가 mix보다 늦은 정도(초)와 그때의 상관. 크기의 변화(미분)를 견준다."""
    a, b = (np.maximum(np.diff(x), 0) for x in (mix, other))
    n, k = min(len(a), len(b)), int(LAG_MAX_S * FR)
    a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    if n < 4 * k or not a.any() or not b.any():
        return 0.0, 0.0
    norm = float(np.sqrt((a**2).sum() * (b**2).sum()))
    r = [float((a[max(0, -s):n - max(0, s)] * b[max(0, s):n - max(0, -s)]).sum()) / norm for s in range(-k, k + 1)]
    i = int(np.argmax(r))
    return (i - k) / FR, r[i]


# --- 검사 --------------------------------------------------------------------------------------

def fine_lag(mix: np.ndarray, stem: np.ndarray, sr: int, reach: float = 0.02) -> tuple[int, float]:
    """(stem이 mix보다 늦은 샘플 수, 그만큼 옮겼을 때 상관이 커지는 배율). 앞뒤 20ms 안에서 파형을 그대로 견준다."""
    n, k = min(len(mix), len(stem)), int(reach * sr)
    a, b = np.asarray(mix[:n], np.float64), np.asarray(stem[:n], np.float64)
    size = 1 << int(np.ceil(np.log2(2 * n + 1)))
    c = np.fft.irfft(np.conj(np.fft.rfft(a, size)) * np.fft.rfft(b, size), size)
    c = np.abs(np.concatenate([c[-k:], c[:k + 1]]))
    i = int(c.argmax())
    return i - k, float(c[i] / (c[k] + 1e-12))


def aligned(v: dict, root: Path, sr: int, start: float, end: float) -> np.ndarray:
    """stem을 mix의 [start, end)초에 맞춰 잘라 온다 (모노, mix의 샘플레이트)."""
    from math import gcd

    y, r = _mono(root / v["stem"])
    if r != sr:
        from scipy.signal import resample_poly

        y = resample_poly(y, sr // gcd(sr, r), r // gcd(sr, r))
    a, b = int(round(start * sr)), int(round(end * sr))
    at = a - int(round(float(v.get("offset") or 0.0) * sr))
    out = np.zeros(b - a, np.float32)
    lo, hi = max(0, -at), min(b - a, len(y) - at)
    if hi > lo:
        out[lo:hi] = y[at + lo:at + hi]
    return out


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check(reg: dict, root: Path) -> list[dict]:
    """[{level: error|warn, where, text}]. 오류가 하나라도 있으면 run이 실행하지 않는다."""
    import soundfile as sf

    out: list[dict] = []
    say = lambda level, where, text: out.append({"level": level, "where": where, "text": text})  # noqa: E731
    split_of: dict[str, set] = {}
    hashes: dict[str, set] = {}
    labels = [s.get("song") for s in reg["songs"]]
    for name in {x for x in labels if labels.count(x) > 1}:
        say("error", str(name), "같은 이름표의 곡이 둘 이상입니다.")
    for s in reg["songs"]:
        w = str(s.get("song") or "(이름 없음)")
        if not s.get("song"):
            say("error", w, "song(이름표)이 비어 있습니다.")
        if s.get("split") not in SPLITS:
            say("error", w, "split은 dev나 final이어야 합니다.")
        if not str(s.get("permission") or "").strip():
            say("error", w, "permission(쓸 권한의 근거)이 비어 있습니다. 권한을 확인한 자료만 등록하세요.")
        if s.get("in_training", "unknown") not in ("no", "yes", "unknown"):
            say("error", w, "in_training은 no·yes·unknown 가운데 하나여야 합니다.")
        elif s.get("in_training", "unknown") != "no":
            say("warn", w, "모델 훈련에 쓰인 녹음" + ("입니다" if s.get("in_training") == "yes" else "인지 알 수 없습니다") + ". 결과에 함께 적습니다.")
        if not s.get("original"):
            say("error", w, "original(원본 녹음의 이름표)이 비어 있습니다.")
        else:
            split_of.setdefault(str(s["original"]), set()).add(s.get("split"))
        if not s.get("excerpts"):
            say("error", w, "excerpts가 비어 있습니다.")
        for x in s.get("excerpts") or []:
            _check_excerpt(x, root, f"{w} · {x.get('id') or '(id 없음)'}", say, sf, lambda p, sp=s.get("split"): hashes.setdefault(_sha(p), set()).add(sp))
    for name, sp in split_of.items():
        if len(sp) > 1:
            say("error", name, "같은 원본 녹음이 dev와 final에 모두 있습니다. 한쪽으로 모으세요.")
    if any(len(sp) > 1 for sp in hashes.values()):
        say("error", "파일", "내용이 같은 소리 파일이 dev와 final에 모두 있습니다.")
    return out


def _check_excerpt(x: dict, root: Path, w: str, say, sf, seen) -> None:
    def audio(rel: str, what: str):
        p = root / str(rel or "")
        if not rel or not p.is_file():
            say("error", w, f"{what} 파일이 없습니다.")
            return None
        try:
            i = sf.info(str(p))
        except Exception:  # noqa: BLE001
            say("error", w, f"{what} 파일을 소리로 읽지 못했습니다.")
            return None
        if i.samplerate < 16000:
            say("error", w, f"{what}의 샘플레이트가 {i.samplerate}Hz입니다. 16kHz 이상이어야 합니다.")
        elif i.samplerate not in (44100, 48000):
            say("warn", w, f"{what}의 샘플레이트가 {i.samplerate}Hz입니다. 앱에서 확인한 것은 44.1kHz와 48kHz입니다.")
        seen(p)
        return p, i

    mix = audio(x.get("mix"), "mix")
    if mix is None:
        return
    a, b, dur = float(x.get("start") or 0.0), float(x.get("end") or mix[1].duration), mix[1].duration
    if not 0 <= a < b <= dur + 0.01:
        say("error", w, f"구간({a:g}~{b:g}초)이 mix의 길이({dur:.2f}초)를 벗어납니다.")
        return
    voices = x.get("voices") or []
    if len(voices) < 2:
        say("error", w, "성부가 둘 이상 있어야 합니다.")
    m = None
    for i, v in enumerate(voices):
        vw = f"{v.get('name') or i + 1}번 성부" if not v.get("name") else str(v["name"])
        off = float(v.get("offset") or 0.0)
        for k in ("f0", "notes"):
            if v.get(k) and v.get(k + "_source") not in SOURCES:
                say("error", w, f"{vw}: {k}_source는 manual이나 derived여야 합니다.")
        if not v.get("f0") and not v.get("stem"):
            say("error", w, f"{vw}: f0도 stem도 없어 채점할 수 없습니다.")
            continue
        stem = audio(v["stem"], f"{vw} stem") if v.get("stem") else None
        if stem is not None:
            if stem[1].samplerate != mix[1].samplerate:
                say("warn", w, f"{vw}: 샘플레이트가 mix와 다릅니다 ({stem[1].samplerate} / {mix[1].samplerate}Hz).")
            if off > a + 0.05 or stem[1].duration + off < b - 0.05:
                say("error", w, f"{vw}: stem이 구간 {a:g}~{b:g}초를 다 덮지 못합니다 ({off:.2f}~{stem[1].duration + off:.2f}초).")
            m = _energy(*_mono(mix[0]), 0.0, dur) if m is None else m
            by, r = lag(m, _energy(*_mono(stem[0]), off, dur))
            if r < 0.2:
                say("warn", w, f"{vw}: mix와 시간이 맞는지 소리 크기로는 알 수 없습니다 (상관 {r:.2f}). 들어서 확인하세요.")
            elif abs(by) > LAG_WARN_S:
                say("error" if abs(by) > LAG_BAD_S else "warn", w, f"{vw}: mix보다 {abs(by) * 1000:.0f}ms {'늦습니다' if by > 0 else '빠릅니다'} (상관 {r:.2f}). offset을 고치세요.")
            else:
                mm = _mono(mix[0])[0][int(round(a * mix[1].samplerate)):int(round(b * mix[1].samplerate))]
                n, r2 = fine_lag(mm, aligned(v, root, mix[1].samplerate, a, b), mix[1].samplerate)
                if n and r2 > 1.05:
                    say("warn", w, f"{vw}: 파형이 mix보다 {abs(n)}샘플 {'늦어' if n > 0 else '빨라'} 보입니다. 분리 음질(SI-SDR)은 몇 샘플만 어긋나도 낮게 나옵니다. offset을 확인하세요.")
        for k, read in (("f0", read_f0), ("notes", read_notes)):
            if not v.get(k):
                continue
            p = root / str(v[k])
            if not p.is_file():
                say("error", w, f"{vw}: {k} 파일이 없습니다.")
                continue
            try:
                got = read(p, off, a, b)
            except (ValueError, UnicodeDecodeError) as e:
                say("error", w, f"{vw}: {k} 파일을 읽지 못했습니다. {e}")
                continue
            if (k == "f0" and not np.isfinite(got).any()) or (k == "notes" and not got):
                say("error", w, f"{vw}: 구간 안에 {k} 값이 없습니다. offset과 시간 단위(초)를 확인하세요.")


# --- 평가 --------------------------------------------------------------------------------------

def _derived_f0(y: np.ndarray, sr: int, offset: float, start: float, end: float) -> np.ndarray:
    """독립 성부를 pYIN으로 분석한 근사 참조. 채점하는 방식들(HCQT·M0TET)과 다른 계산이다."""
    from amp.engine.dsp.pitch import track_pitch

    c = track_pitch(np.asarray(y, dtype=np.float32), sr)
    t = start + np.arange(int(round((end - start) * FR)) + 1) / FR
    i = np.round((t - offset - c.start_time) * c.frame_rate).astype(int)
    ok = (i >= 0) & (i < len(c.f0_hz))
    f = np.full(len(t), np.nan)
    f[ok] = c.f0_hz[i[ok]]
    return np.where(f > 0, f, np.nan)


def case_of(song: dict, x: dict, root: Path):
    """등록한 구간 하나 → 합성 평가와 같은 Case. info에 정답의 출처를 적는다."""
    from amp.devtools import harmony_track_eval as TE

    y, sr = _mono(root / x["mix"])
    a, b = float(x.get("start") or 0.0), float(x.get("end") or len(y) / sr)
    y = y[int(round(a * sr)):int(round(b * sr))]
    refs, notes, how = [], [], []
    for v in x["voices"]:
        off = float(v.get("offset") or 0.0)
        if v.get("f0"):
            refs.append(read_f0(root / v["f0"], off, a, b))
            how.append(v["f0_source"])
        else:
            refs.append(_derived_f0(*_mono(root / v["stem"]), off, a, b))
            how.append("derived")
        notes.append(read_notes(root / v["notes"], off, a, b) if v.get("notes") else None)
    full = all(n is not None for n in notes)
    c = TE.Case(f"{song['song']} · {x.get('id') or 1}", song["split"], y, refs, [n if full else [] for n in notes], meets=TE.meetings(refs))
    stems = [aligned(v, root, sr, a, b)[:len(y)] for v in x["voices"]] if all(v.get("stem") for v in x["voices"]) else None
    c.info = {"stems": stems, "sr": sr, "f0": sorted(set(how)), "notes": sorted({v.get("notes_source") for v in x["voices"]}) if full else []}
    return c


def score_case(column: str, song: dict, c, known: bool) -> dict:
    from amp.devtools import harmony_combine as X
    from amp.devtools import harmony_link_eval as LE
    from amp.devtools import harmony_track_eval as TE
    from amp.devtools import voice_sep_eval as SE
    from amp.engine.harmony import links as LK

    if column == JOINED:
        w = joined(c)
        on = [x["slot"] for x in w.slots if x["sounding"]]
        found = r = SE.revoice(w.waves[on], c.info["sr"], [f"slot{i + 1}" for i in on], len(c.y) / c.info["sr"])
    elif column == FIXED:
        b, est, _ps, _log = fixed(c)
        on = [x["slot"] for x in b.s.slots if x["sounding"]]
        found = r = SE.revoice(est[on], c.info["sr"], [f"slot{i + 1}" for i in on], len(c.y) / c.info["sr"])
    elif column in SE.NEW:  # 성부 수를 알려 줄 수 없는 경로다
        r = SE.analyze(column, c.y, c.info["sr"], c.info["stems"])
        found = r
    else:
        r = X.analyze(column, c.y, c.info["sr"], max(5, len(c.refs)), len(c.refs) if known else None)
        found = LK.attach(r, LK.find_items(r, c.y, c.info["sr"]))
    s = TE.score(TE.as_out(r), c)
    ev = LE.score(c.refs, [v.f0_hz for v in r.voices], LE.warnings_of(found), max(len(x) for x in c.refs))
    keep = ("tp", "fp", "fn", "acc_n", "acc_d", "switches", "voices_ref", "voices_est", "oct_fp", "oct_est", "oct_miss", "oct_ref", "dur")
    s["dur"] = round(len(c.y) / c.info["sr"], 3)
    out = {k: s[k] for k in keep} | {"win_n": s["win"]["cross"][0], "win_d": s["win"]["cross"][1]}
    out |= {"truth": ev["truth"], "moves": ev["moves"], "warn_tp": ev["tp"], "warn_fp": ev["fp"], "warn_fn": ev["fn"]}
    if c.info["notes"]:
        out |= {k: s[k] for k in ("n_ref", "n_est", "on_tp", "off_tp")}
    return {"song": song["song"], "case": c.name, "column": column, "in_training": song.get("in_training", "unknown"), "f0_source": c.info["f0"], "notes_source": c.info["notes"],
            "sample_rate": c.info["sr"], **out}


def _r(a, b):
    return a / b if b else float("nan")


METRICS = (
    ("교차 구간 배정", lambda s: _r(s["win_n"], s["win_d"]), 3),
    ("성부 쌍 뒤바뀜", lambda s: s["truth"], 0),
    ("피치 F1", lambda s: _r(2 * s["tp"], 2 * s["tp"] + s["fp"] + s["fn"]), 3),
    ("음표 시작·끝 F1", lambda s: _r(2 * s.get("off_tp", 0), s.get("n_est", 0) + s.get("n_ref", 0)), 3),
    ("성부 배정", lambda s: _r(s["acc_n"], s["acc_d"]), 3),
)
KEEP_WITHIN = 0.005  # F1이 이만큼 안에서 떨어지면 유지로 본다


def by_song(rows: list[dict]) -> dict[str, dict]:
    """곡마다 구간들의 개수를 더한다."""
    out: dict[str, dict] = {}
    for r in rows:
        s = out.setdefault(r["song"], {})
        for k, v in r.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "sample_rate":
                s[k] = s.get(k, 0) + v
    return out


def paired(a: list[dict], b: list[dict], rounds: int = 2000) -> dict:
    """곡을 표본으로 한 B−A. {지표: {a, b, diff, low, high, up, same, down}}. 정답이 없어 낼 수 없는 지표는 None."""
    A, B = by_song(a), by_song(b)
    names = sorted(set(A) & set(B))
    add = lambda X, idx: {k: sum(X[names[i]].get(k, 0) for i in idx) for k in {k for n in names for k in X[n]}}  # noqa: E731
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(names), len(names)) for _ in range(rounds)] if names else []
    out: dict = {}
    for name, f, _d in METRICS:
        whole = range(len(names))
        va, vb = f(add(A, whole)) if names else np.nan, f(add(B, whole)) if names else np.nan
        if va != va or vb != vb:
            out[name] = None
            continue
        each = [f(B[n]) - f(A[n]) for n in names]
        boot = np.array([f(add(B, i)) - f(add(A, i)) for i in draws])
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        out[name] = {"a": va, "b": vb, "diff": vb - va, "low": float(lo), "high": float(hi), "up": sum(x > 1e-9 for x in each), "same": sum(abs(x) <= 1e-9 for x in each),
                     "down": sum(x < -1e-9 for x in each)}
    return out


def judge(p: dict, songs: int) -> list[tuple[str, str]]:
    """B에 대한 네 가지 판정을 따로 낸다. 기본값을 바꾸라는 뜻이 아니다."""
    few = f" (곡 {songs}개로 적음. 곡별 결과를 보세요)" if songs < MIN_SONGS else ""

    def gain(k: str, sign: int) -> str:
        x = p.get(k)
        if x is None:
            return "판정 불가 (정답 없음)"
        lo, hi = sorted((sign * x["low"], sign * x["high"]))
        return ("확인" if lo > 0 else "반대" if hi < 0 else "차이를 확인하지 못함") + few

    def kept(k: str) -> str:
        x = p.get(k)
        if x is None:
            return "판정 불가 (정답 주석 없음)"
        return ("유지" if x["low"] >= -KEEP_WITHIN else "떨어짐" if x["high"] < -KEEP_WITHIN else "유지한다고 말할 수 없음") + few
    return [("교차 구간 배정 상승", gain("교차 구간 배정", 1)), ("성부 쌍 뒤바뀜 감소", gain("성부 쌍 뒤바뀜", -1)), ("전체 피치 F1 유지", kept("피치 F1")), ("음표 시작·끝 F1 유지", kept("음표 시작·끝 F1"))]


def report(rows: list[dict], columns: list[str], known: bool, split: str) -> str:
    show = lambda v, d: "-" if v != v else f"{v:.{d}f}"  # noqa: E731
    songs = sorted({r["song"] for r in rows})
    f0, notes = ({x for r in rows for x in r[k]} for k in ("f0_source", "notes_source"))
    word = {"manual": "수동 주석", "derived": "독립 성부에서 얻은 근사"}
    lines = [f"### 실제 보컬 · {split} · 곡 {len(songs)}개 · 구간 {len({r['case'] for r in rows})}개 · 성부 수 {'알려 줌' if known else '자동'}", "",
             f"피치 정답: {', '.join(word[x] for x in sorted(f0))}. 음표 정답: {', '.join(word[x] for x in sorted(notes)) or '없음 (음표 정확도를 내지 않음)'}. "
             f"훈련에 쓰였는지: " + ", ".join(f"{s} {next(r['in_training'] for r in rows if r['song'] == s)}" for s in songs), "",
             "| 곡 | 방식 | " + " | ".join(m[0] for m in METRICS) + " |", "|" + "---|" * (len(METRICS) + 2)]
    for s in [*songs, None]:
        for c in columns:
            t = by_song([{**r, "song": "x"} for r in rows if r["column"] == c and (s is None or r["song"] == s)])["x"]
            lines.append(f"| {s or '**모두**'} | {c} | " + " | ".join(show(f(t), d) for _n, f, d in METRICS) + " |")
    for b in columns[1:]:
        p = paired([r for r in rows if r["column"] == columns[0]], [r for r in rows if r["column"] == b])
        lines += ["", f"| {b} − {columns[0]} | 차이 | 95% 구간 (곡을 다시 뽑음) | 오름/같음/내림 |", "|---|---|---|---|"]
        for name, _f, d in METRICS:
            x = p[name]
            lines.append(f"| {name} | 산출 불가 | | |" if x is None else f"| {name} | {x['diff']:+.{d}f} | {x['low']:+.{d}f} ~ {x['high']:+.{d}f} | {x['up']}/{x['same']}/{x['down']} |")
        lines += ["", *(f"- {k}: {v}" for k, v in judge(p, len(songs))), "- 기본 방식 변경: 이 결과와 별도로 정한다"]
    return "\n".join(lines)


def joined(c):
    """겹쳐 이은 분리 결과 (voice_sep_eval.Separated). 30초 이하면 공식 방식과 같은 값이 나온다."""
    from amp.devtools import voice_join_eval as JE
    from amp.devtools import voice_sep_eval as SE

    return JE.separate(SE.network(), c.y, c.info["sr"], JE.METHODS["S3"])[0]


def join_case(song: dict, c) -> dict | None:
    """30초가 넘고 모든 성부에 stem이 있는 구간을 네 방식으로 잇고 잰다. 아니면 None."""
    from amp.devtools import voice_join_eval as JE

    y = np.asarray(c.y, np.float32)
    if c.info["stems"] is None or len(y) / c.info["sr"] <= JE.J.SPAN / JE.J.V.RATE:
        return None
    return {"song": song["song"], **JE.methods_of(c.name, [np.pad(x, (0, len(y) - len(x))) for x in c.info["stems"]], y, [], c.info["sr"])[0]}


def join_report(rows: list[dict]) -> str:
    from amp.devtools import voice_join_eval as JE

    if not rows:
        return "### 30초 경계의 이음 방식 (실제 보컬)\n\n미실행: 30초가 넘고 모든 성부에 stem이 있는 구간이 없습니다."
    return "\n".join([f"### 30초 경계의 이음 방식 (실제 보컬)\n\n30초를 넘는 구간 {len(rows)}개, 경계 {JE.summary(rows, 'S3')['bounds']}곳. 채택 기준의 경계 수 40곳에 모자라면 잠정 결과로 읽으세요.", "",
                      JE.method_table(rows), "", JE.song_table(rows), "", "| 기준 | 값 | |", "|---|---|---|", *(f"| {n} | {v} | {'넘음' if ok else '미달'} |" for n, v, ok in JE.judge(rows)), "", JE.bound_table(rows)])


def fixed(c):
    """(공식 분리, 경계 클릭을 고친 파형, 고친 조각, 처리 기록). 앱과 같은 설정이다. 구간마다 한 번만 분리한다."""
    from amp.devtools import voice_patch_eval as PE
    from amp.devtools import voice_sep_eval as SE

    if "fixed" not in c.info:
        y = np.asarray(c.y, np.float32)
        b = PE.base_of(SE.network(), y, c.info["sr"], ())
        est, ps, log, _took = PE.patched(b, y, next(iter(PE.CANDIDATES.values())), c.info["sr"])
        c.info["fixed"] = (b, est, ps, log)
    return c.info["fixed"]


def fix_case(song: dict, c) -> dict | None:
    """30초가 넘고 모든 성부에 stem이 있는 구간의 S0와 보정본을 같은 자로 잰다. 아니면 None."""
    from amp.devtools import voice_patch_eval as PE

    y, sr = np.asarray(c.y, np.float32), c.info["sr"]
    if c.info["stems"] is None:
        return None
    b, est, ps, log = fixed(c)
    if not b.s.joints:
        return None
    stems, name = [np.pad(x, (0, len(y) - len(x))) for x in c.info["stems"]], next(iter(PE.CANDIDATES))
    again = PE.patched(b, y, PE.CANDIDATES[name], sr)[0]
    return {"song": song["song"], "name": c.name, "voices": len(stems), "events": [], "dur": len(y) / sr, "notes": {},
            "methods": {"S0": PE.measure(b, b.s.waves, stems, y, [], sr), name: {**PE.measure(b, est, stems, y, [], sr), **PE.inspect(b, est, ps, log, stems, y, sr), "again": bool(np.array_equal(est, again))}}}


def fix_report(rows: list[dict]) -> str:
    from amp.devtools import voice_patch_eval as PE

    if not rows:
        return "### 30초 경계 보정본 (실제 보컬)\n\n미실행: 30초가 넘고 모든 성부에 stem이 있는 구간이 없습니다."
    m = next(iter(PE.CANDIDATES))
    n = PE.summary(rows, "S0")["bounds"]
    got = [x for x in PE.judge(rows, m) if "이어지는 경계" not in x[0]]  # 상황을 적어 둔 합성 자료에만 있는 기준이다
    return "\n".join([f"### 30초 경계 보정본 (실제 보컬)\n\n구간 {len(rows)}개, 경계 {n}곳. 채택 기준의 경계 수 40곳에 모자라면 잠정 결과로 읽으세요.", "", PE.method_table(rows), "", PE.song_table(rows, m), "",
                      "| 기준 | 값 | |", "|---|---|---|", *(f"| {k} | {v} | {'넘음' if ok else '미달'} |" for k, v, ok in got), "", PE.log_table(rows, m)])


def sound_case(song: dict, c) -> dict | None:
    """분리한 파형을 구간의 정답 파형과 견준다. stem이 하나라도 없으면 None (채점하지 않는다)."""
    from amp.devtools import voice_sep_eval as SE

    if c.info["stems"] is None:
        return None
    y = np.asarray(c.y, np.float32)
    s = SE.separate(y, c.info["sr"])
    return {"song": song["song"], "case": c.name, "in_training": song.get("in_training", "unknown"), "slots_with_sound": sum(x["sounding"] for x in s.slots),
            **SE.SC.score(s.waves, [np.pad(x, (0, len(y) - len(x))) for x in c.info["stems"]], y, c.info["sr"], s.joints)}


def sound_report(rows: list[dict], left_out: int) -> str:
    from amp.devtools import voice_sep_score as SC

    songs = sorted({r["song"] for r in rows})
    groups = [[r for r in rows if r["song"] == s] for s in songs]
    lines = ["### 분리한 파형 (실제 보컬)", "", f"구간 {len(rows)}개. stem이 모자라 채점하지 않은 구간 {left_out}개. 정답은 등록한 stem이다.", ""]
    if rows:
        short, long = [r for r in rows if r["dur"] <= 30], [r for r in rows if r["dur"] > 30]
        lines += [SC.table([("**모두**", rows), ("30초 이하", short), ("30초 초과", long), *zip(songs, groups)]), ""]
        got = [(SC.aggregate(g)["si_sdr_all"], sum(r["dur"] for r in g)) for g in groups]
        lines += [f"SI-SDR(누락 포함): 곡 평균 {np.mean([v for v, _d in got]):.1f}dB, 시간 가중 평균 {sum(v * d for v, d in got) / sum(d for _v, d in got):.1f}dB", ""]
        lo, hi = SC.interval(groups)
        lines.append("개선량의 95% 구간: 곡이 하나라 내지 않음" if lo != lo else f"개선량의 95% 구간 (곡을 다시 뽑음): {lo:+.1f} ~ {hi:+.1f}dB" + (f" (곡 {len(songs)}개로 적음)" if len(songs) < MIN_SONGS else ""))
    return "\n".join(lines)


def _commit() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent, timeout=10)
        d = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, cwd=Path(__file__).parent, timeout=10)
        return (r.stdout.strip() + (" (고친 파일 있음)" if d.stdout.strip() else "")) if r.returncode == 0 else ""
    except Exception:  # noqa: BLE001
        return ""


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="실제 보컬 평가 (자료는 이 컴퓨터에만 둔다)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="빈 등록 파일과 예시").add_argument("folder")
    sub.add_parser("check", help="등록한 자료 검사").add_argument("registry")
    q = sub.add_parser("run", help="평가")
    q.add_argument("registry")
    q.add_argument("--split", choices=SPLITS, default="dev")
    q.add_argument("--column", action="append", default=[], help="harmony_combine의 열 (기본: harmonic_v2, harmonic_v3)")
    q.add_argument("--known-count", action="store_true", help="정답 성부 수를 알려 준다. 자동과 따로 실행한다")
    q.add_argument("--separation", action="store_true", help="v0.7.5: 성부 음원 분리의 음질과 다시 채보(vespa_f0, vespa_revoice, stem_revoice)를 함께 잰다. 가중치 폴더는 환경 변수로 알려 준다")
    q.add_argument("--joins", action="store_true", help="v0.7.5.1: --separation과 함께 쓴다. 30초 경계의 이음 방식 S0~S3과, 겹쳐 이은 분리를 다시 채보한 열을 더한다")
    q.add_argument("--fix", action="store_true", help="v0.7.5.2: --separation과 함께 쓴다. 30초 경계 보정본을 S0와 견주고, 보정본을 다시 채보한 열을 더한다")
    q.add_argument("--out", help="사례별 결과(JSON)")
    ns = p.parse_args(argv)
    if ns.cmd == "init":
        print(f"만들었습니다: {init(ns.folder)}")
        return 0
    path = Path(ns.registry)
    reg = load(path)
    if not reg["songs"]:
        print("등록된 자료가 없습니다. 실제 보컬 검증: 검증 불가 (자료 없음)")
        return 2
    found = check(reg, path.parent)
    for x in found:
        print(f"[{'오류' if x['level'] == 'error' else '주의'}] {x['where']}: {x['text']}")
    if any(x["level"] == "error" for x in found):
        print("오류를 고친 뒤 다시 실행하세요.")
        return 1
    print(f"검사 통과: 곡 {len(reg['songs'])}개 (dev {sum(s['split'] == 'dev' for s in reg['songs'])}, final {sum(s['split'] == 'final' for s in reg['songs'])})")
    if ns.cmd == "check":
        return 0
    from amp.devtools import harmony_combine as X

    if ns.known_count and (ns.separation or any(c in ("vespa_f0", "vespa_revoice", "stem_revoice") for c in ns.column)):
        print("성부 음원 분리는 성부 수를 받지 않습니다. --known-count 없이 실행하세요 (열마다 조건이 달라집니다).")
        return 1
    songs = [s for s in reg["songs"] if s["split"] == ns.split]
    if not songs:
        print(f"{ns.split}에 등록된 곡이 없습니다. 검증 불가")
        return 2
    from amp.devtools import voice_sep_eval as SE

    columns = [X.COLUMNS.get(c, c) for c in ns.column or (tuple(SE.COLUMNS.values()) if ns.separation else COLUMNS)]
    columns, skipped = SE.ready([c for c in columns if c not in (JOINED, FIXED)])
    if (ns.joins or JOINED in ns.column) and "vespa_revoice" in columns:
        columns.insert(columns.index("vespa_revoice") + 1, JOINED)
    if (ns.fix or FIXED in ns.column) and "vespa_revoice" in columns:
        columns.insert(columns.index("vespa_revoice") + 1, FIXED)
    for c, why in skipped.items():
        print(f"[미실행] {c}: {why}")
    if not columns:
        return 1
    rows, sound, seams, fixes, no_stem, no_e = [], [], [], [], 0, 0
    for s in songs:
        for x in s["excerpts"]:
            c = case_of(s, x, path.parent)
            if "stem_revoice" in columns and c.info["stems"] is None:
                no_e += 1  # 이 구간만 빼면 열마다 자료가 달라진다. 아래에서 열을 통째로 뺀다
            rows += [score_case(col, s, c, ns.known_count) for col in columns if col != "stem_revoice" or c.info["stems"] is not None]
            if ns.separation and "vespa_f0" in columns:
                got = sound_case(s, c)
                sound += [got] if got else []
                no_stem += got is None
                if ns.joins:
                    seams += [x for x in [join_case(s, c)] if x]
                if ns.fix:
                    fixes += [x for x in [fix_case(s, c)] if x]
    if no_e:
        print(f"[미실행] stem_revoice: stem이 없는 구간이 {no_e}개 있어 이 열은 내지 않습니다.")
        columns = [c for c in columns if c != "stem_revoice"]
        rows = [r for r in rows if r["column"] != "stem_revoice"]
    print("\n" + report(rows, columns, ns.known_count, ns.split))
    if ns.separation:
        print("\n" + (sound_report(sound, no_stem) if "vespa_f0" in columns else "분리 음질: 미실행 (모델 미연결)"))
        if ns.joins:
            print("\n" + (join_report(seams) if "vespa_f0" in columns else "이음 방식: 미실행 (모델 미연결)"))
        if ns.fix:
            print("\n" + (fix_report(fixes) if "vespa_f0" in columns else "경계 보정본: 미실행 (모델 미연결)"))
    if ns.out:
        from amp.engine.harmony.run import versions

        meta = {"registry_sha256": _sha(path), "commit": _commit(), "split": ns.split, "known_count": ns.known_count, "columns": [{"source": c} if c in (*SE.NEW, JOINED, FIXED) else X.origin(c) for c in columns], "skipped": skipped,
                "versions": {c: SE.version_of("vespa_revoice" if c in (JOINED, FIXED) else c) if c in (*SE.NEW, JOINED, FIXED) else versions(X.origin(c)["source"]) for c in columns}, "scorers": ["harmony_track_eval.score", "harmony_link_eval.score", "voice_sep_score.score"],
                "separation": sound, "separation_without_stems": no_stem, **({"joins": seams} if ns.joins else {}), **({"fixes": fixes} if ns.fix else {})}
        Path(ns.out).write_text(json.dumps({**meta, "cases": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
