"""T132: PyTorch, Whisper, Demucs, 제한 있는 가중치가 하나도 없어도 열기부터 내보내기까지 된다."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_whole_way_without_models(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "docs/eval_v100/no_models.py"), str(tmp_path / "빈 폴더")], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       timeout=280, env=os.environ | {"PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8", "QT_QPA_PLATFORM": "offscreen"}, check=False)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["ok"] and got["network_attempts"] == 0 and got["error_boxes"] == [] and set(got["steps"]["내보내기(바이트)"]) == {"ustx", "ufdata", "midi", "musicxml", "json", "csv", "lrc"}
