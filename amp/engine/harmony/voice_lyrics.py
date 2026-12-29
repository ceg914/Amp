"""성부 하나의 가사 작업 (v0.7.6). Qt 비의존. 결과는 모두 초안이고 작업본은 바꾸지 않는다.

- 가사 인식(``recognize``): Whisper로 단어와 단어 시각을 얻는다. 단어 안의 음절 시각은 만들지 않는다 (글자 수로 나눈 값은 실제 시각이 아니다)
- 시간 맞추기(``align``): 있는 글자를 그대로 두고 MMS_FA로 음절 시각을 찾는다. Whisper를 부르지 않는다. 사용자가 정한 시각은 고정점으로만 쓴다
- 경계 검토(``check_bounds``): 모델 없이 파형에서 시작·끝을 잰다

모델이 없으면 받지 않고 멈춘다. 받는 일은 화면에서 물어보고 ``allow_download`` 를 켰을 때만 한다.
"""

from __future__ import annotations

import logging
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from amp.core.errors import EditError
from amp.engine.context import CancelToken
from amp.engine.harmony import align_risk as AR
from amp.engine.harmony import line_check as LC
from amp.engine.harmony.line_check import FIT_MIN, WORD_MIN  # noqa: F401 - v0.7.6에서는 여기에 있었다
from amp.engine.harmony import state as ST
from amp.engine.harmony import voice_evidence as VE
from amp.engine.harmony.voice_input import VoiceInput
from amp.lyrics import draft as DR
from amp.lyrics import engine as LE
from amp.lyrics import guard as GD
from amp.lyrics import budget as BG
from amp.lyrics import ops
from amp.lyrics import recognizers as RC
from amp.lyrics.model import Alignment, LyricsState, LyricsText, SyllableTiming

log = logging.getLogger(__name__)
ProgressFn = Callable[[float, str], None]
VERSION = 1
CONTEXT_S = 0.5  # 구간 안의 일부만 고르면 앞뒤로 이만큼 더 들려준다. 그 자리에서 나온 말은 버린다
SAME_WORD = 0.5  # 같은 글자의 두 단어가 이만큼 겹치면 창 경계에서 두 번 나온 것으로 본다
FAR_S = 0.6  # 인식한 단어 시각과 정렬한 음절 시각이 이보다 멀면 알린다
LEAD_S = 0.025  # 정렬 모델의 시작·끝은 노래 주석보다 28~50ms 늦게 치우쳐 있다. 개발 자료 셋에서 고른 값이다 (docs/eval_v085/alignment.md)
LANGUAGES = ("ko", "ja", "en")


@dataclass(frozen=True)
class Options:
    whisper_root: str
    mms_root: str
    cache_root: str | None = None
    language: str = "auto"
    model: str = "auto"
    device: str = "auto"
    allow_download: bool = False
    use_cache: bool = True
    numba_cache_dir: str | None = None
    then_align: bool = True  # 인식한 뒤 음절 시각까지 찾는다
    budget: BG.Budget = BG.DEFAULT  # 인식의 시간과 되풀이 한도 (v0.7.6.1)
    recognizer: RC.Choice | None = None  # 기본 Whisper가 아닌 인식 모델 (v0.8.0)
    asr_options: dict | None = None  # 인식 조건 (v0.7.7)
    alike: bool = False  # 실험(v0.8.8): 정렬할 때 닮은 자음을 같은 소리로 본다


def _request(inp: VoiceInput, path: Path, opt: Options) -> LE.LyricsRequest:
    return LE.LyricsRequest(str(path), inp.identity, opt.cache_root, opt.whisper_root, opt.mms_root, opt.device, opt.model, opt.language, (), opt.use_cache, opt.numba_cache_dir, opt.allow_download, opt.budget, opt.recognizer, opt.asr_options, opt.alike)


def _model_name(rec) -> str:
    return rec.model if rec.model in RC.SPECS else f"whisper-{rec.model}"


def _ready(inp: VoiceInput) -> None:
    if inp.problem:
        raise EditError(inp.problem)
    if inp.hold:
        raise EditError("이 소리가 고른 성부의 것인지 먼저 듣고 확인하세요: " + ". ".join(inp.doubts) + ".")


def _wide(inp: VoiceInput) -> VoiceInput:
    """앞뒤 여유를 붙인 입력. 소리가 있는 데까지만."""
    ax, pad = inp.axis, round(CONTEXT_S * inp.axis.sample_rate)
    frames = inp.separation.frames
    return replace(inp, axis=replace(ax, first=max(0, ax.first - pad), last=min(frames, ax.last + pad)))


def fingerprint(voice: ST.Voice, region: ST.HarmonyRegion | None = None) -> str:
    """작업본의 지문: 가사·연결·발음·사용자 기록·음표·보호 구간. 하나라도 바뀌면 달라진다."""
    import hashlib
    import json

    from amp.lyrics import io as LIO

    spans = [[s.span_id, s.start, s.end, s.kind, s.status, list(s.voice_ids)] for s in region.protect.spans] if region is not None else []
    body = [LIO.lyrics_to_dict(replace(voice.lyrics, history=(), recognition=None)), LIO.alignment_to_dict(voice.lyrics),
            [[n.id, n.start, n.end, n.pitch] for n in voice.notes], voice.locked, spans]
    return hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:32]


# --- 인식 ------------------------------------------------------------------------------------


def clean_words(segments: list[dict]) -> tuple[list[dict], list[str]]:
    """30초 창이 겹친 자리에서 두 번 나온 단어를 하나만 남긴다. 시각이 겹칠 때만 뺀다: 같은 글자라도 시각이 다르면 되풀이한 가사다."""
    out, dropped = [], []
    for seg in segments:
        words = []
        for w in seg["words"]:
            prev = words[-1] if words else next((s["words"][-1] for s in reversed(out) if s["words"]), None)
            if prev is not None and GD.letters(prev["text"]) and GD.letters(prev["text"]) == GD.letters(w["text"]) and GD.shared(prev["start"], prev["end"], w["start"], w["end"]) >= SAME_WORD:
                dropped.append(w["text"].strip())
                prev["end"] = max(prev["end"], w["end"])
                continue
            words.append(dict(w))
        if len(words) != len(seg["words"]):
            seg = {**seg, "text": "".join(w["text"] for w in words).strip()}
        if words or not seg["words"]:
            out.append({**seg, "words": words})
    return [s for s in out if s["text"]], dropped


def unfinished(rec, to_song, a: float, b: float) -> list[tuple[float, float]]:
    """시간 한도에 걸려 듣지 못한 구간 (원곡 시각). 가사가 없다는 뜻이 아니다."""
    rows = (((rec.settings or {}).get("stats") or {}).get("budget") or {}).get("unfinished") or ()
    return _spans_in(rows, to_song, a, b)


def sparse(rec, to_song, a: float, b: float) -> list[tuple[float, float]]:
    """소리는 이어지는데 적힌 글자가 너무 적은 구간 (원곡 시각). 되풀이를 한 번만 적은 자리가 많다 (v0.8.1)."""
    return _spans_in(((rec.settings or {}).get("stats") or {}).get("sparse") or (), to_song, a, b)


def _spans_in(rows, to_song, a: float, b: float) -> list[tuple[float, float]]:
    spans = sorted((max(a, to_song(x)), min(b, to_song(y))) for x, y, *_ in rows)
    out: list[tuple[float, float]] = []
    for x, y in spans:
        if y - x <= 0.05:
            continue
        if out and x <= out[-1][1] + 0.05:
            out[-1] = (out[-1][0], max(out[-1][1], y))
        else:
            out.append((x, y))
    return out


def _segments(rec, to_song, a: float, b: float) -> list[dict]:
    """인식 결과를 원곡 시각으로 한 번 바꾼다. 가운데가 [a, b) 밖인 단어(앞뒤 여유에서 나온 말)는 뺀다."""
    out = []
    for seg in rec.segments:
        words = [{"text": w.text, "start": to_song(w.start), "end": to_song(w.end), "probability": w.probability} for w in seg.words]
        inside = [w for w in words if a <= (w["start"] + w["end"]) / 2 < b]
        s, e = to_song(seg.start), to_song(seg.end)
        if words and not inside or not words and not a <= (s + e) / 2 < b:
            continue
        cut = len(inside) != len(words)
        out.append({"id": seg.id, "text": "".join(w["text"] for w in inside).strip() if cut else seg.text, "start": inside[0]["start"] if cut else s, "end": inside[-1]["end"] if cut else e,
                    "words": inside, "avg_logprob": seg.avg_logprob, "no_speech_prob": seg.no_speech_prob, "review": list(seg.review)})
    return out


def _lines(segments: list[dict]) -> tuple[list, list[dict]]:
    """줄과, 단어마다의 시각 기록. 한 음절 단어만 음절 시각을 갖는다."""
    lines, items = [], []
    for seg in segments:
        line = ops.make_line(seg["text"], "asr", "; ".join(seg["review"]), seg["id"])
        lines.append(line)
        items += match_words(line, seg["words"])
    return lines, items


def match_words(line, words: list[dict]) -> list[dict]:
    """줄의 단어(어절)마다 인식한 시각. 글자가 이어지는 순서로 맞춘다. 맞지 않으면 시각이 없다."""
    pool, k, out = [(c, j) for j, w in enumerate(words) for c in GD.letters(w["text"])], 0, []
    for w in line.words:
        want, got = GD.letters(w.text), []
        for c in want:
            if k < len(pool) and pool[k][0] == c:
                got.append(pool[k][1])
                k += 1
            else:
                got = []
                break
        ok = bool(got) and len(got) == len(want)
        a, b = (words[got[0]]["start"], words[got[-1]]["end"]) if ok else (None, None)
        p = [words[j]["probability"] for j in sorted(set(got)) if words[j]["probability"] is not None] if ok else []
        out.append({"word_id": w.id, "text": w.text, "ids": [s.id for s in w.syllables], "start": a, "end": b, "probability": min(p) if p else None})
    return out


def recognize(inp: VoiceInput, base: ST.Voice, region: ST.HarmonyRegion, opt: Options, progress: ProgressFn | None = None, token: CancelToken | None = None, engine: LE.LyricsEngine | None = None) -> DR.Draft:
    """새 인식 초안. base는 지문을 적을 때만 쓴다: 있는 가사를 읽지도 바꾸지도 않는다."""
    _ready(inp)
    progress, token, eng, t0 = progress or (lambda f, m: None), token or CancelToken(), engine or LE.LyricsEngine(), time.monotonic()
    wide = _wide(inp)
    ax = wide.axis
    with tempfile.TemporaryDirectory(prefix="sonatlas-voice-") as tmp:
        path = wide.write(Path(tmp))
        rec, reused = eng.recognize(_request(wide, path, opt), lambda f, m: progress((0.6 if opt.then_align else 0.9) * f, m), token)
        token.raise_if_cancelled()
        segs, twice = clean_words(_segments(rec, ax.song, inp.start, inp.end))
        warnings = list(rec.warnings) + list(inp.notes)
        if twice:
            warnings.append(f"인식 창의 경계에서 같은 시각에 두 번 나온 단어 {len(twice)}개를 하나로 줄였습니다.")
        if rec.language and rec.language not in LANGUAGES:
            warnings.append(f"감지한 언어({rec.language})는 음절 시각과 발음을 지원하지 않습니다. 언어를 직접 고르거나 가사를 입력하세요.")
        ev = evidence(inp)
        reasons, keep = [], []
        for s in segs:
            got = VE.judge(ev, s["start"], s["end"], s["text"]) if ev is not None else []
            got += LC.from_model(s["start"], s["end"], s["text"], s["review"])
            s["review"] = [r["why"] for r in got]
            reasons += got
            keep.append(s)
        cut = unfinished(rec, ax.song, inp.start, inp.end)
        if ev is not None:
            reasons += VE.unsung(ev, [(s["start"], s["end"]) for s in keep] + cut, inp.start, inp.end)
        if cut:
            reasons += [{"kind": "timeout", "level": VE.CHECK, "start": round(x, 3), "end": round(y, 3), "text": "", "why": "시간 한도에 걸려 듣지 못한 구간입니다"} for x, y in cut]
            warnings.append(f"시간 한도에 걸려 {sum(y - x for x, y in cut):.1f}초를 듣지 못했습니다. 그 구간은 가사가 없는 것이 아니라 확인하지 않은 것입니다. 한도를 늘리거나 그 구간만 다시 인식하세요.")
        lines, items = _lines(keep)
        for it in items:
            it |= {"line_start": next(s["start"] for s, ln in zip(keep, lines) if any(w.id == it["word_id"] for w in ln.words)),
                   "line_end": next(s["end"] for s, ln in zip(keep, lines) if any(w.id == it["word_id"] for w in ln.words))}
        timings = {it["ids"][0]: SyllableTiming(it["start"], it["end"], it["probability"], "asr_word", "asr_word") for it in items if it["start"] is not None and len(it["ids"]) == 1 and it["end"] > it["start"]}
        lang = rec.language if opt.language == "auto" else opt.language
        state = LyricsState(LyricsText(lang or "", tuple(lines)), Alignment(timings, {}, {"name": _model_name(rec), "device": rec.device, "created": rec.created}, {"source": "asr_words"}), rec)
        info = {"recognizer": _model_name(rec), "recognizer_version": rec.model_version, "language": rec.language, "language_probability": rec.language_probability,
                "device": rec.device, "cached": reused, "stats": (rec.settings or {}).get("stats") or {}}
        if cut:
            info["unfinished"] = [[round(x, 3), round(y, 3)] for x, y in cut]
        failed: tuple[str, ...] = tuple(s.id for s in state.text.syllables if s.id not in timings)
        from amp.lyrics import pronunciation

        state = pronunciation.sync(state)  # 한자를 읽으려면 발음이 먼저 있어야 한다
        if opt.then_align and lines and (lang in LANGUAGES):
            try:
                state, failed, more, note = _align_draft(state, items, inp, opt, eng, lambda f, m: progress(0.6 + 0.35 * f, m), token, ev, base.notes if base is not None else ())
                reasons, info = reasons + more, info | {"aligner": state.alignment.model.get("name", ""), "aligner_info": dict(state.alignment.model or {})}
                warnings += note
            except Exception as e:  # noqa: BLE001 - 인식은 됐다. 음절 시각만 없는 초안으로 둔다
                from amp.engine.context import AnalysisCancelled

                if isinstance(e, AnalysisCancelled):
                    raise
                log.warning("인식 초안의 음절 시각을 찾지 못함: %s", e)
                warnings.append(f"음절 시각은 찾지 못했습니다. 단어 시각만 있습니다. ({e})")
        reasons = LC.settle(reasons + _doubtful(state, items), _facts(state, items))
        thin = opt.budget is not None and opt.budget.thin
        for x, y in sparse(rec, ax.song, inp.start, inp.end):  # 줄마다의 처음 선택에는 쓰지 않는다. 들어 볼 자리로만 적는다
            reasons.append({"kind": "sparse", "level": VE.CHECK, "start": round(x, 3), "end": round(y, 3), "text": "", "why":
                            f"소리가 {y - x:.0f}초 이어지는데 적힌 글자가 너무 적습니다. 되풀이를 한 번만 적었거나 말을 빠뜨렸을 수 있습니다. 허밍일 수도 있습니다" + ("" if thin else ". '빠진 데 다시 듣기'를 '되풀이해 부른 자리와 짧은 줄까지'로 바꾸면 이런 자리를 소절마다 다시 듣습니다")})
    progress(1.0, "가사 초안을 만들었습니다")
    info["elapsed_s"] = round(time.monotonic() - t0, 2)
    return DR.new(DR.ASR, region_id=inp.region_id, voice_id=inp.voice_id, voice_name=inp.voice_name, start=inp.start, end=inp.end, input=inp.record(), axis=ax.to_dict(),
                  base=fingerprint(base, region) if base is not None else "", lyrics=state, items=tuple(items), failed=tuple(failed), reasons=tuple(reasons),
                  raw={"segments": [{"start": s.start, "end": s.end, "text": s.text, "words": [[w.text, w.start, w.end, w.probability] for w in s.words]} for s in rec.segments], "unit": "s", "zero": "입력 파형의 첫 샘플"},
                  info=info, warnings=tuple(warnings))


def _doubtful(state: LyricsState, items: list[dict]) -> list[dict]:
    """글자가 틀렸을 것 같은 줄. 버리지 않고 처음에 고르지만 않는다.

    분리한 성부에서는 인식 모델이 없는 말을 그럴듯하게 지어낸다. 인식 모델 자신의 단어 확률과, 인식 모델과 상관없는
    정렬 모델의 점수를 따로 본다. 정답일 확률이 아니다."""
    return [r for x in _facts(state, items) for r in LC.scores(x.start, x.end, x.text, x.word, x.fit, x.hand)]


def _facts(state: LyricsState, items: list[dict]) -> list[LC.Line]:
    out = []
    raw = {s.id: s for s in state.recognition.segments} if state.recognition is not None else {}
    for ln in state.text.lines:
        its = [it for it in items if any(it["word_id"] == w.id for w in ln.words)]
        if not its:
            continue
        # 일본어는 띄어쓰기가 없어 items에는 한 줄이 한 덩어리다. 인식 모델이 낸 조각의 확률을 쓴다
        said = [w.probability for w in (raw[ln.asr_segment].words if ln.asr_segment in raw else ()) if w.probability is not None]
        fits = [t.confidence for s in ln.syllables if (t := state.alignment.timing(s.id)).aligned and t.start_source == "model" and t.confidence is not None]
        hand = bool(ln.syllables) and all((t := state.alignment.timing(s.id)).aligned and t.start_source == "user" for s in ln.syllables)
        out.append(LC.Line(its[0]["line_start"], its[0]["line_end"], ln.text, sum(said) / len(said) if said else None, sum(fits) / len(fits) if fits else None, len(ln.syllables), hand))
    return out


def evidence(inp: VoiceInput) -> VE.Evidence | None:
    """파형 근거. 공통 초안(나누지 않은 보컬)이면 견줄 성부가 없어 None."""
    if inp.source != DR.SLOT:
        return None
    from amp.core.errors import AmpError

    s = inp.separation
    try:
        result = s.result()
    except (OSError, ValueError, KeyError, AmpError):
        result = None
    return VE.measure(s, inp.slot, result)


def _align_draft(state: LyricsState, items: list[dict], inp: VoiceInput, opt: Options, eng: LE.LyricsEngine, progress, token, ev=None, notes=()):
    """인식한 줄의 음절 시각. 줄마다 인식한 때 안에서만 찾는다: 되풀이한 가사가 다른 절로 옮겨 가지 않게."""
    out = _align(state, inp, opt, eng, "all", None, progress, token, windows=line_windows(state, items))
    done, failed, warnings, model, settings, more = out["times"], out["failed"], out["warnings"], out["model"], out["settings"], []
    word_of = {i: it for it in items for i in it["ids"]}
    for it in items:
        ts = [done[i] for i in it["ids"] if i in done]
        if it["start"] is not None and ts and abs(ts[0].start - it["start"]) > FAR_S:
            more.append({"kind": "disagree", "level": VE.CHECK, "start": min(ts[0].start, it["start"]), "end": max(ts[-1].end, it["end"]), "text": it["text"],
                         "why": f"인식한 시각({it['start']:.2f}초)과 정렬한 시각({ts[0].start:.2f}초)이 다릅니다"})
    more += risky(state, out, inp, ev, notes)
    keep = {k: v for k, v in state.alignment.timings.items() if k not in done and k in word_of}
    return replace(state, alignment=Alignment({**keep, **done}, {}, model, settings)), [i for i in failed if i not in keep], more, warnings


def line_windows(state: LyricsState, items: list[dict], pad: float = 0.35) -> list[tuple[list[str], float, float]]:
    """줄마다 (음절 id, 찾을 범위). 이웃 줄의 때로 넘어가지 않는다."""
    rows = []
    for ln in state.text.lines:
        its = [it for it in items if any(it["word_id"] == w.id for w in ln.words)]
        if its and ln.syllables:
            rows.append(([s.id for s in ln.syllables], its[0]["line_start"], its[0]["line_end"]))
    out = []
    for k, (ids, a, b) in enumerate(rows):
        lo = max(a - pad, (rows[k - 1][2] + a) / 2 if k and rows[k - 1][2] <= a else a - pad if not k else a)
        hi = min(b + pad, (b + rows[k + 1][1]) / 2 if k + 1 < len(rows) and rows[k + 1][1] >= b else b + pad if k + 1 == len(rows) else b)
        out.append((ids, lo, hi))
    return out


# --- 정렬 ------------------------------------------------------------------------------------


def readable(state: LyricsState) -> LyricsState:
    """정렬에 넘길 상태. 읽는 법을 모르는 음절(한자·숫자)은 적어 둔 발음의 소리로 읽는다. 저장하는 가사는 바꾸지 않는다.

    낱말 읽기를 첫 한자에 모두 적어 둔 경우(今日 → 今:キョウ) 나머지 글자는 읽을 소리가 없어 시각을 찾지 않는다."""
    from amp.lyrics import text as tx

    need = {s.id for s in state.text.syllables if not s.reading and (p := state.pronunciation.get(s.id)) is not None and p.text}
    if not need:
        return state
    sound = lambda t: "".join(x.reading for x in tx.tokenize_word(t).syllables)  # noqa: E731
    lines = tuple(replace(ln, words=tuple(replace(w, syllables=tuple(replace(s, reading=sound(state.pronunciation[s.id].text)) if s.id in need else s for s in w.syllables)) for w in ln.words))
                  for ln in state.text.lines)
    return replace(state, text=replace(state.text, lines=lines))


def _shift(state: LyricsState, to_wav, duration: float) -> LyricsState:
    """음절 시각을 잘라 낸 소리의 시각으로 바꾼 상태. 범위 밖은 미정렬로 본다 (고정점으로 쓰지 않는다)."""
    out = {}
    for sid, t in state.alignment.timings.items():
        if t.aligned:
            a, b = to_wav(t.start), to_wav(t.end)
            if b > 0 and a < duration:
                out[sid] = replace(t, start=max(0.0, a), end=min(duration, b))
    return replace(state, alignment=replace(state.alignment, timings=out))


def _align(state: LyricsState, inp: VoiceInput, opt: Options, eng: LE.LyricsEngine, mode: str, ids, progress, token, windows=None, clips=None) -> dict:
    """원곡 시각의 새 음절 시각. 고정점(사용자가 정한 시각)은 결과에 넣지 않는다. clips: 짧게 잘라 다시 들을 구간 (원곡 시각).

    windows: [(음절 id, 시작, 끝)] (원곡 시각) 주면 그 묶음마다 그 범위에서만 찾는다."""
    ax = inp.axis
    with tempfile.TemporaryDirectory(prefix="sonatlas-voice-") as tmp:
        req = _request(inp, inp.write(Path(tmp)), opt)
        moved = _shift(readable(state), ax.wav, ax.duration)
        short = {"clips": [(max(0.0, ax.wav(a)), min(ax.duration, ax.wav(b))) for a, b in clips]} if clips else {}
        if windows is None:
            res = eng.align(req, moved, mode=mode, ids=ids, duration=ax.duration, progress=progress, token=token, check=True, **short)
        else:
            res = eng.align_windows(req, moved, [(i, max(0.0, ax.wav(a)), min(ax.duration, ax.wav(b))) for i, a, b in windows], progress, token, check=True, **short)
    ok, times, raw = set(res.aligned), {}, {}
    for x in res.results:
        if x["id"] in ok:
            raw[x["id"]] = [x["start"], x["end"], x.get("detected_end")]
            times[x["id"]] = SyllableTiming(ax.song(x["start"]), ax.song(x["end"]), x.get("confidence"), str(x.get("start_source", "model")), str(x.get("end_source", "inferred")))
    failed = set(res.targets) - ok
    floor = {i: w[1] for w in windows or () for i in w[0]}
    times = _lead(state, times, floor, ax.zero, windows is not None)
    return {"times": times, "raw": raw, "failed": [s.id for s in state.text.syllables if s.id in failed], "warnings": list(res.warnings), "model": res.info, "settings": {**res.settings, "zero_s": ax.zero, "lead_s": LEAD_S}, "check": res.check}


def _lead(state: LyricsState, times: dict, floor: dict, zero: float, windowed: bool) -> dict:
    """정렬 모델은 글자가 시작한 조금 뒤에 그 글자를 낸다. 모두 같은 만큼 앞당긴다 (v0.8.3). 순서는 그대로고, 고정한 음절과 찾는 범위의 시작은 넘지 않는다."""
    out, wall = {}, zero
    for s in state.text.syllables:
        t = times.get(s.id)
        if t is None:
            o = state.alignment.timing(s.id)
            if o.aligned and (not windowed or o.user_edited or s.id in state.guard.locks):  # 범위를 정해 맞출 때 자동으로 놓인 앞 음절의 끝은 뒤에서 맞춘다 (range_align)
                wall = max(wall, o.end)
            continue
        a = min(t.start, max(wall, floor.get(s.id, zero), t.start - LEAD_S))
        out[s.id] = replace(t, start=a, end=max(a + 0.01, t.end - LEAD_S))
    return out


def _rows(state: LyricsState, times: dict) -> list[AR.Syl]:
    return [AR.Syl(s.id, s.text, k, t.start, t.end, t.start_source) for k, ln in enumerate(state.text.lines) for s in ln.syllables if (t := times.get(s.id)) is not None]


def _relisten(state: LyricsState, inp: VoiceInput, opt: Options, eng: LE.LyricsEngine, ev, notes, progress, token) -> dict:
    """크게 어긋났을 구간만 짧게 잘라 다시 정렬한다 (v0.7.7). 확실한 음절과 사용자가 정한 음절은 고정점이고 움직이지 않는다.

    다시 들은 쪽이 더 확실한 묶음만 낸다. 나머지 음절은 결과에 없다 (그대로 둔다)."""
    got = _align(state, inp, opt, eng, "all", None, lambda f, m: progress(0.4 * f, m), token)
    fixed = {k: t for k, t in state.alignment.timings.items() if t.aligned and t.user_edited and not t.stale and k not in got["times"]}
    rows = sorted(_rows(state, {**fixed, **got["times"]}), key=lambda s: s.start)
    groups = AR.suspects(rows, AR.judge(rows, got["check"], lambda t: inp.axis.song(t) - LEAD_S, ev, [(n.start, n.end) for n in notes]), got["check"], frozenset(fixed))
    none = {**got, "times": {}, "raw": {}, "failed": [], "check": {}, "settings": {**got["settings"], "mode": "risk"}}
    if not groups:
        return {**none, "warnings": [*got["warnings"], "크게 어긋났다고 볼 만한 구간이 없습니다. 어긋난 곳이 없다는 뜻은 아닙니다."]}
    base, clips, ids = {**fixed, **got["times"]}, [], []
    for a, b in groups:
        lo, hi = inp.axis.zero, inp.axis.end
        if a:  # 앞의 고정점이 자동 결과면 그 끝은 옛 자리에서 정한 값이다. 시작만 지킨다
            t = base[rows[a - 1].id]
            lo = t.end if rows[a - 1].id in fixed else t.start + LEAD_S  # 모델이 그 음절을 들은 자리
            if rows[a - 1].id not in fixed:
                base[rows[a - 1].id] = replace(t, end=min(t.end, t.start + 0.04))
        if b < len(rows):
            hi = rows[b].start
        clips.append((lo, hi))
        ids += [s.id for s in rows[a:b]]
    new = _align(replace(state, alignment=replace(state.alignment, timings={**state.alignment.timings, **base})), inp, opt, eng, "selected", ids, lambda f, m: progress(0.4 + 0.6 * f, m), token, clips=clips)
    times, done = {}, 0
    now = lambda j: t if (t := state.alignment.timing(rows[j].id)).aligned and not t.stale else got["times"].get(rows[j].id, t)  # noqa: E731 - 지금 화면에 있는 이웃의 시각
    for a, b in groups:
        ks = [s.id for s in rows[a:b]]
        if not AR.improved(ks, got["check"], new["check"], new["times"]):
            continue
        first, last = new["times"][ks[0]], new["times"][ks[-1]]
        if a and now(a - 1).start >= first.start or b < len(rows) and now(b).start < last.end - 1e-6:
            continue  # 지금 놓인 이웃과 겹치면 내지 않는다
        if a and now(a - 1).end > first.start + 1e-6:  # 늘어져 있던 앞 음절의 끝만 당긴다. 사용자가 정한 음절이면 묶음을 내지 않는다
            if rows[a - 1].id in fixed:
                continue
            times.setdefault(rows[a - 1].id, replace(now(a - 1), end=first.start))
        done += 1
        times |= {k: new["times"][k] for k in ks}
    raw = {k: new["raw"].get(k) or got["raw"][k] for k in times}
    said = f"의심 구간 {len(groups)}곳을 다시 들어 {done}곳의 시각을 새로 냈습니다." + (f" {len(groups) - done}곳은 다시 들어도 더 확실해지지 않거나 이웃 음절과 겹쳐 그대로 두었습니다." if done < len(groups) else "")
    return {**none, "times": times, "raw": raw, "check": {k: new["check"].get(k) or got["check"].get(k) or {} for k in times}, "model": new["model"], "warnings": [*got["warnings"], said]}


def risky(state: LyricsState, got: dict, inp: VoiceInput, ev, notes=()) -> list[dict]:
    """새로 맞춘 음절 가운데 크게 어긋났을 구간 (까닭 목록의 꼴)."""
    rows = _rows(state, got["times"])
    return AR.ranges(rows, AR.judge(rows, got["check"], lambda t: inp.axis.song(t) - LEAD_S, ev, [(n.start, n.end) for n in notes]))


def align(inp: VoiceInput, base: ST.Voice, region: ST.HarmonyRegion, opt: Options, mode: str = "all", ids=None, progress: ProgressFn | None = None, token: CancelToken | None = None,
          engine: LE.LyricsEngine | None = None) -> DR.Draft:
    """있는 가사의 시각 후보. 글자·연결·발음은 그대로다. 사용자가 정한 시각은 고정점이다."""
    _ready(inp)
    st = base.lyrics
    if st.text.is_empty:
        raise EditError("이 성부에 가사가 없습니다. 먼저 가사를 입력하거나 '가사 인식'으로 초안을 만드세요.")
    progress, token, eng, t0 = progress or (lambda f, m: None), token or CancelToken(), engine or LE.LyricsEngine(), time.monotonic()
    unread = [s.id for s in readable(st).text.syllables if not s.reading]
    locked = st.guard.locks
    held = replace(st, alignment=replace(st.alignment, timings={k: replace(t, user_edited=True, stale=False) if k in locked and t.aligned else t for k, t in st.alignment.timings.items()}))
    ev = evidence(inp)
    got = _relisten(held, inp, opt, eng, ev, base.notes, lambda f, m: progress(0.95 * f, m), token) if mode == "risk" else _align(held, inp, opt, eng, mode, ids, lambda f, m: progress(0.95 * f, m), token)
    times = {k: v for k, v in got["times"].items() if k not in unread}
    failed = [i for i in dict.fromkeys([*got["failed"], *(i for i in unread if mode != "risk" and (ids is None or i in set(ids)))])]
    items = []
    for s in st.text.syllables:
        if s.id in times:
            o, n = st.alignment.timing(s.id), times[s.id]
            items.append({"id": s.id, "text": s.text, "old": [o.start, o.end], "new": [n.start, n.end], "raw": got["raw"][s.id], "score": n.confidence, "start_source": n.start_source, "end_source": n.end_source})
    warnings = list(got["warnings"]) + list(inp.notes)
    if unread and mode != "risk":
        warnings.append(f"읽는 법을 모르는 음절 {len(unread)}개는 시각을 찾지 않았습니다 (지원하지 않는 글자).")
    if failed:
        warnings.append(f"시각을 찾지 못한 음절 {len(failed)}개는 비워 두었습니다. 남은 자리에 고르게 나누지 않습니다.")
    reasons = []
    if ev is not None:
        for it in items:
            reasons += [{**r, "id": it["id"]} for r in VE.judge(ev, *it["new"], "") if r["kind"] in (VE.SILENCE, VE.LEAK, VE.BREATH)]
    reasons += risky(st, {**got, "times": times}, inp, ev, base.notes)
    state = replace(st, alignment=replace(st.alignment.with_timings(times), model=got["model"], settings=got["settings"]))
    progress(1.0, "시간 후보를 만들었습니다")
    return DR.new(DR.ALIGN, region_id=inp.region_id, voice_id=inp.voice_id, voice_name=inp.voice_name, start=inp.start, end=inp.end, input=inp.record(), axis=inp.axis.to_dict(), base=fingerprint(base, region),
                  lyrics=state, items=tuple(items), failed=tuple(failed), reasons=tuple(reasons), raw={"times": got["raw"], "check": got["check"], "unit": "s", "zero": "입력 파형의 첫 샘플"},
                  info={"aligner": got["model"].get("name", ""), "aligner_info": got["model"], "mode": mode, "elapsed_s": round(time.monotonic() - t0, 2)}, warnings=tuple(warnings))


# --- 경계 검토 ----------------------------------------------------------------------------------


def check_bounds(inp: VoiceInput, base: ST.Voice, region: ST.HarmonyRegion, ids=None, progress: ProgressFn | None = None, token: CancelToken | None = None) -> DR.Draft:
    """음절마다 시작·끝 제안과 재발음 후보. 모델을 쓰지 않는다. 시각과 음표 나누기는 따로 고른다."""
    _ready(inp)
    from amp.core import protect as PT

    st, t0 = base.lyrics, time.monotonic()
    progress, token = progress or (lambda f, m: None), token or CancelToken()
    order = sorted((s for s in st.text.syllables if st.alignment.timing(s.id).aligned), key=lambda s: st.alignment.timing(s.id).start)
    rows = [(s.id, st.alignment.timing(s.id).start, st.alignment.timing(s.id).end) for s in order]
    if not rows:
        raise EditError("시각이 있는 음절이 없습니다. '기존 가사 시간 맞추기'를 먼저 하거나 음표에 이어 주세요.")
    progress(0.1, "소리를 재는 중")
    ev = evidence(inp)
    if ev is None:
        raise EditError("경계 검토는 성부별 분리 파형에서만 할 수 있습니다.")
    token.raise_if_cancelled()
    spans = [s for s in region.protect.spans if s.status == PT.CONFIRMED and (not s.voice_ids or base.voice_id in s.voice_ids)]
    want = set(ids) if ids is not None else None
    notes = {n.id: n for n in base.notes}
    items = []
    for b in VE.bounds(ev, rows, [(s.start, s.end) for s in spans if s.kind == PT.BREATH]):
        t = st.alignment.timing(b.syllable_id)
        if want is not None and b.syllable_id not in want or not inp.start - 1e-6 <= t.start < inp.end:
            continue
        links = [notes[k.note_id] for k in st.alignment.links.get(b.syllable_id, ()) if k.note_id in notes]
        splits = [{"note_id": n.id, "time": round(x, 3), "why": why} for n in links for x, why in VE.restarts(ev, n.start, n.end)]
        same = abs(b.start - t.start) <= VE.NEAR_S and abs(b.end - t.end) <= VE.NEAR_S
        if same and not splits and not b.conflict:
            continue
        items.append({"id": b.syllable_id, "text": st.text.syllable(b.syllable_id).text, "old": [t.start, t.end], "new": [round(b.start, 3), round(b.end, 3)] if not same else [t.start, t.end],
                      "voiced": [b.voiced_start, b.voiced_end], "why": list(b.why), "conflict": list(b.conflict), "splits": splits,
                      "notes": [min(n.start for n in links), max(n.end for n in links)] if links else None})
    progress(1.0, "경계 후보를 만들었습니다")
    return DR.new(DR.BOUNDS, region_id=inp.region_id, voice_id=inp.voice_id, voice_name=inp.voice_name, start=inp.start, end=inp.end, input=inp.record(), axis=inp.axis.to_dict(), base=fingerprint(base, region),
                  lyrics=st, items=tuple(items), raw={"frame_s": 1 / VE.FR}, info={"method": "wave", "version": VE.VERSION, "elapsed_s": round(time.monotonic() - t0, 2)}, warnings=inp.notes)
