"""한 번 다시 그리는 동안 같은 파일을 되풀이해 읽지 않는다 (amp/core/reading.py)와 분리 결과 목록."""

from __future__ import annotations

import json
import threading

import numpy as np
import pytest
import soundfile as sf

from amp.core import reading
from amp.engine.model_store import ModelStore

SHA = "s" * 64


def test_remembers_only_inside_the_block():
    seen = []
    read = lambda: seen.append(1) or len(seen)  # noqa: E731
    assert (reading.remember("k", read), reading.remember("k", read)) == (1, 2)  # 밖에서는 늘 읽는다
    with reading.once():
        assert (reading.remember("k", read), reading.remember("k", read)) == (3, 3)
        with reading.once():  # 안쪽 블록이 끝나도 바깥은 이어진다
            assert reading.remember("k", read) == 3
        assert reading.remember("k", read) == 3
        assert reading.remember("other", read) == 4
    assert reading.remember("k", read) == 5


def test_a_change_from_any_thread_makes_it_read_again():
    n = [0]

    def read():
        n[0] += 1
        return n[0]

    with reading.once():
        assert reading.remember("k", read) == 1
        t = threading.Thread(target=reading.changed)
        t.start()
        t.join()
        assert reading.remember("k", read) == 2

        def slow():
            reading.changed()  # 읽는 사이에 파일이 바뀌었다
            return read()

        assert reading.remember("x", slow) == 3
        assert reading.remember("x", read) == 4  # 반쯤 옛것일 수 있는 값을 다시 쓰지 않는다


def test_errors_and_other_threads_are_not_remembered():
    with pytest.raises(OSError):
        with reading.once():
            reading.remember("k", lambda: (_ for _ in ()).throw(OSError("x")))
    got = []
    with reading.once():
        reading.remember("k", lambda: "여기")
        t = threading.Thread(target=lambda: got.append(reading.remember("k", lambda: "저기")))
        t.start()
        t.join()
    assert got == ["저기"]
    assert reading.remember("k", lambda: "끝난 뒤") == "끝난 뒤"  # 오류가 나도 블록은 닫힌다


def _tmp(store: ModelStore, level: float):
    d = store.new_tmp()
    for name in ("vocals", "instrumental"):
        sf.write(str(d / f"{name}.wav"), np.full((800, 2), level, np.float32), 8000, subtype="FLOAT")
    (d / "info.json").write_text(json.dumps({"model": "_t", "sample_rate": 8000, "frames": 800, "channels": 2}), encoding="utf-8")
    return d


def _keys(store: ModelStore) -> set[str]:
    return {e.key for e in store.entries()}


def test_the_list_of_separations_never_goes_stale_inside_a_block(tmp_path):
    """블록 안에서 넣고, 고르고, 더하고, 지운 것이 바로 보인다."""
    store = ModelStore(tmp_path / "stems", SHA)
    with reading.once():
        assert _keys(store) == set()
        a = store.commit(_tmp(store, 0.1), {"model": "_t", "n": 1}, {})
        b = store.commit(_tmp(store, 0.2), {"model": "_t", "n": 2}, {})
        assert _keys(store) == {a.key, b.key}
        store.activate(a.key)
        assert [e.key for e in store.entries() if e.active] == [a.key]
        src = tmp_path / "bass.wav"
        sf.write(str(src), np.zeros((800, 2), np.float32), 8000, subtype="FLOAT")
        assert "bass" in store.add_stem(b.key, "bass", src).manifest.files
        store.delete(b.key)
        assert _keys(store) == {a.key}
        ModelStore(tmp_path / "stems", SHA).entries().clear()  # 받은 목록을 고쳐도 다른 쪽은 그대로
        assert _keys(store) == {a.key}


def test_the_folder_is_read_once_in_a_block(tmp_path, monkeypatch):
    store = ModelStore(tmp_path / "stems", SHA)
    e = store.commit(_tmp(store, 0.1), {"model": "_t"}, {})
    reads = []
    real = ModelStore._read_entries
    monkeypatch.setattr(ModelStore, "_read_entries", lambda self: reads.append(1) or real(self))
    with reading.once():
        for _ in range(5):
            assert store.entry(e.key).key == e.key and store.find({"model": "_t"}).key == e.key
    assert len(reads) == 1
    store.entries()
    assert len(reads) == 2
