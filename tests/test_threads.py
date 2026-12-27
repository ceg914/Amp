"""v0.7.6.1 함께 도는 작업 프로세스끼리 CPU 스레드를 나누는 규칙."""

import os
import time

import pytest

from amp.engine import threads as TH


def test_alone_keeps_every_thread_and_leaves_no_file(tmp_path):
    torch = pytest.importorskip("torch")
    full = torch.get_num_threads()
    with TH.Share(tmp_path, beat=0.05) as s:
        layer = torch.nn.Linear(2, 2)
        TH.attach(layer)
        layer(torch.zeros(1, 2))
        assert s.n == 1 and torch.get_num_threads() == full
        assert TH.record() == {"workers_seen": 1, "threads": full}
    assert not list(tmp_path.iterdir()) and TH.CURRENT is None and TH.record() == {}


def test_two_workers_split_and_the_rest_takes_it_back(tmp_path):
    torch = pytest.importorskip("torch")
    old = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        with TH.Share(tmp_path, beat=0.02) as s:
            layer = torch.nn.Linear(2, 2)
            TH.attach(layer)
            other = tmp_path / "999999-1.run"
            other.write_bytes(b"")
            s.count()
            layer(torch.zeros(1, 2))
            assert torch.get_num_threads() == 2
            os.utime(other, (time.time() - TH.DEAD_S - 1,) * 2)  # 갑자기 꺼진 프로세스: 시각이 멈춘다
            s.count()
            layer(torch.zeros(1, 2))
            assert torch.get_num_threads() == 4 and s.seen == 2 and other.exists()
    finally:
        torch.set_num_threads(old)


def test_no_folder_means_no_sharing(tmp_path):
    f = tmp_path / "파일"
    f.write_bytes(b"")
    with TH.Share(f, beat=0.02) as s:  # 폴더 자리에 파일이 있어 만들지 못한다
        assert s.n == 1 and s._thread is None
