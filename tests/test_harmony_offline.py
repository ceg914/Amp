"""T01: 네트워크가 막히고 PyTorch와 M0TET이 없는 환경에서 화음 구간 분석과 모델 상태 화면이 동작하고, 내려받기를 시도하지 않는다 (v0.7.4.3).

워커 프로세스에도 같은 제한이 걸리도록 sitecustomize로 막는다."""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BLOCK = '''
import os, sys, socket
LOG = os.environ["SONATLAS_TEST_LOG"]
def note(kind, what):
    with open(LOG, "a", encoding="utf-8") as f: f.write(f"{kind} {what}\\n")
class NoModule:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "torchaudio", "m0tet", "huggingface_hub", "demucs", "transformers"):
            note("import", name)
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
sys.meta_path.insert(0, NoModule())
_connect, _info = socket.socket.connect, socket.getaddrinfo
def connect(self, addr):
    if self.family != getattr(socket, "AF_UNIX", -1):
        note("net", addr); raise OSError("network blocked")
    return _connect(self, addr)
def getaddrinfo(host, *a, **k):
    note("net", host); raise OSError("network blocked")
socket.socket.connect = connect; socket.getaddrinfo = getaddrinfo
note("start", os.getpid())
'''

CODE = '''
import json, sys
import numpy as np, soundfile as sf
from amp.devtools.synth import sung
from amp.engine import model_registry as R
from amp.engine.harmony import run as HR
from amp.engine.harmony.analysis import HarmonySettings
from amp.engine.pitch_runs import PitchInput
from amp.engine.worker_client import run_worker
from amp.project import harmony_io

tmp, sr = sys.argv[1], 48000
a, b = sung([(1.0, 2.0, 72), (2.1, 3.2, 74)], 5.0, sr=sr), sung([(1.0, 2.0, 64), (2.1, 3.2, 67)], 5.0, sr=sr)
y = 0.5 * (a + b) / np.abs(a + b).max()
sf.write(tmp + "/in.wav", np.stack([y, y], 1), sr)
inp = PitchInput(kind="original", input_id="", input_hash="0" * 64, label="원본", path=tmp + "/in.wav", duration=5.0, source_sha256="0" * 64)
out = {}
for backend in ("harmonic_v1", "harmonic_v2", "harmonic_v3"):
    r = HR.run_region(inp, 0.8, 3.4, HarmonySettings(backend=backend), run_worker, tmp + "/cache", numba_cache_dir=tmp + "/numba")
    out[backend] = {"voices": len(r.voices), "window": r.meta["window"], "precision": r.meta["precision"], "text": harmony_io.result_to_bytes(r)[1].decode()}
st = R.scan(R.RegistryContext(), ids=("m0tet",))[0]
out["m0tet"] = [st.state, st.reason]
print("RESULT" + json.dumps(out, ensure_ascii=False))
'''


def test_analysis_without_torch_and_network(tmp_path):
    site, log = tmp_path / "site", tmp_path / "log.txt"
    site.mkdir()
    (site / "sitecustomize.py").write_text(BLOCK, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(site), str(ROOT)]), "SONATLAS_TEST_LOG": str(log), "PYTHONUTF8": "1"}
    p = subprocess.run([sys.executable, "-c", CODE, str(tmp_path)], env=env, capture_output=True, text=True, encoding="utf-8", timeout=240)
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(p.stdout.split("RESULT", 1)[1])
    lines = log.read_text(encoding="utf-8").splitlines()
    assert sum(x.startswith("start") for x in lines) >= 4  # 워커 셋에도 제한이 걸렸다
    assert [x for x in lines if x.startswith("net")] == []  # 내려받기 시도 0회
    assert [x for x in lines if x.split()[-1].split(".")[0] in ("m0tet", "huggingface_hub")] == []
    for k in ("harmonic_v1", "harmonic_v2", "harmonic_v3"):
        assert out[k]["voices"] == 2, k
        w = out[k]["window"]
        assert w["sample_rate"] == 48000 and w["selection"] == [38400, 163200] and w["channels"] == 2 and w["analysis_rate"] == 16000
        assert w["read"][0] <= 38400 and w["read"][1] >= 163200 and out[k]["precision"] == "float32"
        assert str(tmp_path) not in out[k]["text"] and "/home/" not in out[k]["text"]  # 개인 경로를 남기지 않는다
    assert out["m0tet"][0] == "not_connected" and "torch" in out["m0tet"][1]
