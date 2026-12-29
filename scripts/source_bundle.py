"""깨끗한 소스 묶음을 만들고, 풀어서 다시 검사한다 (v0.8.6, T131).

    python scripts/source_bundle.py make --out dist [--rev HEAD] [--words 가사목록.txt]
    python scripts/source_bundle.py check dist/SONATLAS-<판>-windows.zip [--words 가사목록.txt]

- **허용 목록에 있는 것만** 넣는다. 커밋된 파일이라도 목록에 없으면 빼고, 뺀 경로를 알린다. 새 종류의 파일을 넣으려면 ALLOW를 고쳐야 한다
- 저장소의 이력(.git)은 넣지 않는다. 커밋하지 않은 파일도 들어가지 않는다
- 파일마다 음원·모델·압축·사전의 내용, 개인 폴더 경로, 열쇠 모양의 글, (--words를 주면) 가사 조각을 찾는다. 하나라도 있으면 묶음을 만들지 않는다
- 다 만든 뒤 압축을 풀어 같은 검사를 다시 하고, 파일 하나하나가 커밋의 내용과 같은지 본다
- 걸린 글은 보이지 않는다. 경로와 까닭, 개수만 적는다"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
TEXT = {".py", ".md", ".txt", ".json", ".toml", ".bat", ".sh", ".svg", ".tsv", ".csv"}
ALLOW = {  # 맨 위 폴더 → 넣어도 되는 확장자
    "": {".md", ".json", ".toml", ".bat", ".sh", ".txt"},
    "amp": {".py", ".txt", ".svg", ".ico", ".otf", ".ttf"},
    "docs": {".py", ".md", ".txt", ".json", ".tsv", ".csv", ".csproj", ".cs"},
    "installer": {".py", ".c", ".manifest", ".in", ".nsi", ".txt", ".bmp"},
    "scripts": {".py", ".txt"},
    "tests": {".py", ".txt", ".json", ".csv"},
}
ALLOW_NAMES = {".gitignore", ".gitattributes"}
BINARY_OK = {".ico", ".otf", ".ttf", ".bmp"}
MAX_BYTES = 4_000_000
MAGIC = ((b"RIFF", "음원"), (b"fLaC", "음원"), (b"OggS", "음원"), (b"ID3", "음원"), (b"PK\x03\x04", "압축"), (b"\x1f\x8b", "압축"), (b"7z\xbc\xaf", "압축"),
         (b"MZ", "실행 파일"), (b"\x80\x02", "모델"), (b"\x93NUMPY", "배열"), (b"SQLite format 3", "데이터베이스"), (b"\x89HDF", "모델"))
NAME = r"(?!user\b|root\b|runner\b|you\b|me\b|name\b|username\b|amp\b|test\b|tester\b|someone\b|public\b|default\b|사용자|홍길동|시험|이름|<|\{|%|\$|\.\.\.|…)"
SECRET = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{32,}|AKIA[0-9A-Z]{16}|xox[abpr]-[A-Za-z0-9-]{20,})\b|-----BEGIN [A-Z ]*PRIVATE KEY-----\s+[A-Za-z0-9+/]")
HOME = re.compile(r"(?:[A-Za-z]:\\{1,2}Users\\{1,2}|/home/|/Users/)" + NAME + r"([^\s\\/\"'`<>|)]{2,})", re.I)
TEST_NAMES = {"kim", "김가수"}  # 시험이 지어낸 이름 (tests/ 안에서만)
DATA_NAMES = re.compile(r"(?:^|/)(?:cmudict[^/]*\.dict|unidic[^/]*|sys\.dic|matrix\.bin)$", re.I)
CJK, EN = re.compile("[぀-ヿ一-鿿가-힣]+"), re.compile(r"[a-z']+")


def allowed(path: str) -> bool:
    p = PurePosixPath(path)
    if any(x in (".git", "__pycache__", ".pytest_cache", "node_modules") for x in p.parts) or path.startswith("/") or ".." in p.parts:
        return False
    if len(p.parts) == 1 and p.name in ALLOW_NAMES:
        return True
    return p.suffix.lower() in ALLOW.get(p.parts[0] if len(p.parts) > 1 else "", ())


def word_pieces(text: str) -> tuple[set, set]:
    """가사 목록에서 찾을 조각. 우연히 겹치는 짧은 말을 피하려고 여덟 글자, 영어 여섯 낱말을 쓴다."""
    cj, en = set(), set()
    for line in text.splitlines():
        s, a = "".join(CJK.findall(line)), EN.findall(line.lower())
        cj |= {s[i:i + 8] for i in range(len(s) - 7)}
        en |= {" ".join(a[i:i + 6]) for i in range(len(a) - 5)}
    return cj, en


def problems(path: str, data: bytes, words: tuple[set, set] = (set(), set())) -> list[str]:
    """이 파일을 넣으면 안 되는 까닭. 걸린 내용은 적지 않는다."""
    out = []
    suffix = PurePosixPath(path).suffix.lower()
    if not allowed(path):
        out.append("허용 목록에 없음")
    if DATA_NAMES.search(path):
        out.append("발음 사전")
    if len(data) > MAX_BYTES:
        out.append(f"너무 큼 ({len(data)}바이트)")
    if suffix in BINARY_OK:
        return out
    out += [f"{what} 내용" for sig, what in MAGIC if data.startswith(sig)]
    if len(data) > 10 and data[8:9] == b"{" and int.from_bytes(data[:8], "little") < 100_000_000:
        out.append("모델 내용")  # safetensors
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = data.decode("cp949")  # 한글 Windows의 .bat
        except UnicodeDecodeError:
            return [*out, "글이 아님"]
    if "\0" in text:
        out.append("글이 아님")
    n = len(SECRET.findall(text))
    if n:
        out.append(f"열쇠 모양의 글 {n}곳")
    n = sum(not (path.startswith("tests/") and m.group(1).lower() in TEST_NAMES) for m in HOME.finditer(text))
    if n:
        out.append(f"개인 폴더 경로 {n}곳")
    if words[0] or words[1]:
        n = 0
        for line in text.split("\n"):
            s, a = "".join(CJK.findall(line)), EN.findall(line.lower())
            n += len({s[i:i + 8] for i in range(len(s) - 7)} & words[0]) + len({" ".join(a[i:i + 6]) for i in range(len(a) - 5)} & words[1])
        if n:
            out.append(f"가사 조각 {n}개")
    return out


def committed(rev: str, root: Path = ROOT) -> dict[str, tuple[bytes, bool, int]]:
    """경로 → (내용, 실행 권한, 시각)"""
    raw = subprocess.run(["git", "archive", "--format=tar", rev], cwd=root, check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        return {m.name: (t.extractfile(m).read(), bool(m.mode & 0o100), m.mtime) for m in t.getmembers() if m.isfile()}


def as_shipped(path: str, data: bytes) -> bytes:
    """.bat은 CRLF, .sh는 LF. 나머지는 커밋 그대로."""
    lf = data.replace(b"\r\n", b"\n")
    return lf.replace(b"\n", b"\r\n") if path.endswith(".bat") else lf if path.endswith(".sh") else data


def version_of(files: dict) -> str:
    s = files["amp/__init__.py"][0].decode("utf-8")
    stage = re.search(r'^__stage__ = "([^"]+)"', s, re.MULTILINE)  # 정식판이 아니면 이름에 붙인다 (v0.9.9)
    return re.search(r'^__version__ = "([^"]+)"', s, re.MULTILINE).group(1) + (f"-{stage.group(1)}" if stage else "")


def scan(files: dict[str, bytes], words=(set(), set())) -> dict[str, list[str]]:
    return {p: why for p, d in sorted(files.items()) for why in (problems(p, d, words),) if why}


def make(out: Path, rev: str = "HEAD", words=(set(), set()), root: Path = ROOT) -> dict:
    src = committed(rev, root)
    left = sorted(p for p in src if not allowed(p))
    ship = {p: (as_shipped(p, d), x, t) for p, (d, x, t) in src.items() if allowed(p)}
    bad = scan({p: v[0] for p, v in ship.items()}, words)
    if bad:
        return {"made": [], "left_out": left, "problems": bad}
    top = f"SONATLAS-{version_of(src)}"
    out.mkdir(parents=True, exist_ok=True)
    zp, tp = out / f"{top}-windows.zip", out / f"{top}-chromebook-linux.tar.gz"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z, tarfile.open(tp, "w:gz") as t:
        for p, (d, x, mt) in ship.items():
            zi = zipfile.ZipInfo(f"{top}/{p}", time.gmtime(mt)[:6])
            zi.compress_type, zi.external_attr = zipfile.ZIP_DEFLATED, (0o755 if x else 0o644) << 16
            z.writestr(zi, d)
            ti = tarfile.TarInfo(f"{top}/{p}")
            ti.size, ti.mtime, ti.mode = len(d), mt, 0o755 if x else 0o644
            t.addfile(ti, io.BytesIO(d))
    want = {p: v[0] for p, v in ship.items()}
    rows = [check(f, words, want) for f in (zp, tp)]
    return {"made": rows, "left_out": left, "problems": {f"{r['name']}: {k}": v for r in rows for k, v in r["problems"].items()}}


def check(archive: Path, words=(set(), set()), want: dict[str, bytes] | None = None) -> dict:
    """묶음을 새 폴더에 풀어 다시 검사한다. want를 주면 내용이 커밋과 같은지도 본다."""
    with tempfile.TemporaryDirectory(prefix="sonatlas_bundle_") as d:
        dst = Path(d)
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as z:
                names = z.namelist()
                z.extractall(dst)
        else:
            with tarfile.open(archive) as t:
                names = t.getnames()
                t.extractall(dst, filter="data")
        tops = {n.split("/")[0] for n in names}
        bad: dict[str, list[str]] = {}
        if len(tops) != 1:
            bad["(묶음)"] = ["맨 위 폴더가 하나가 아님"]
        got = {}
        for f in dst.rglob("*"):
            rel = f.relative_to(dst).as_posix().partition("/")[2]
            if f.is_symlink():
                bad[rel] = ["링크"]
            elif f.is_file():
                got[rel] = f.read_bytes()
        bad |= scan(got, words)
        if want is not None:
            bad |= {p: ["빠짐"] for p in want.keys() - got.keys()} | {p: ["더 있음"] for p in got.keys() - want.keys()}
            bad |= {p: ["내용이 커밋과 다름"] for p in want.keys() & got.keys() if want[p] != got[p]}
    return {"name": archive.name, "files": len(got), "bytes": archive.stat().st_size, "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "problems": bad}


def main() -> int:
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="cmd", required=True)
    m, c = sub.add_parser("make"), sub.add_parser("check")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--rev", default="HEAD")
    c.add_argument("archive", type=Path, nargs="+")
    for s in (m, c):
        s.add_argument("--words", type=Path, help="가사가 한 줄에 하나씩 든 파일. 저장소 밖에 둔다")
    x = a.parse_args()
    words = word_pieces(x.words.read_text(encoding="utf-8")) if x.words else (set(), set())
    r = make(x.out, x.rev, words) if x.cmd == "make" else {"made": (rows := [check(f, words) for f in x.archive]), "left_out": [], "problems": {f"{r['name']}: {k}": v for r in rows for k, v in r["problems"].items()}}
    for row in r["made"]:
        print(f"{row['sha256']}  {row['name']}  파일 {row['files']}개  {row['bytes']}바이트")
    for p in r["left_out"]:
        print("뺌 (허용 목록에 없음):", p)
    for p, why in r["problems"].items():
        print("문제:", p, "·", ", ".join(why))
    print("가사 조각 검사:", "함" if x.words else "하지 않음 (--words를 주지 않음)")
    return 1 if r["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
