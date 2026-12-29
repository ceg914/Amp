"""저장소의 과거 전체를 읽기만 하며 훑는다 (T129). 고치거나 지우지 않는다.

    python -I docs/eval_v100/history.py . --words <가사 조각 목록이 든 폴더 밖의 파일> --out history.json
    python -I docs/eval_v100/history.py . --commit 71b261e            한 커밋이 어디에서 닿는지만 본다

- 모든 참조(가지, 태그, 원격 추적 참조, 이 컴퓨터에만 있는 참조)에서 닿는 블롭과 커밋 글을 한 번씩 읽는다
- 걸린 글은 **보이지 않는다**. 개수, 경로, 갈래, 닿는 참조만 적는다. 결과 파일도 같다
- 이 컴퓨터에 없는 이력(원격에만 있는 가지, 다른 사람이 복제한 것)은 알 수 없다. 결과에 '미확인'으로 적는다

갈래
- lyric: 평가 노래의 가사와 다섯 글자(한글·가나·한자) 또는 영어 네 낱말이 이어서 같다. --words 를 줄 때만
- user_path: 사람 이름이 들어가는 폴더 (C:\\Users\\…, /home/…, /Users/…). 시험용 이름은 뺀다
- secret: 토큰과 열쇠의 모양
- mail: 전자우편 주소 (noreply와 example은 뺀다)
- binary: 음원·모델·압축 파일의 확장자"""

from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import sys

CJK = re.compile("[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7a3]+")
EN = re.compile(r"[a-z']+")
SAFE_NAME = r"(?!user\b|root\b|runner\b|you\b|me\b|name\b|username\b|amp\b|test\b|tester\b|someone\b|public\b|default\b|사용자|홍길동|시험|이름|<|\{|%|\$|\.\.\.|…)"
PATTERNS = {
    "user_path": re.compile(r"(?:[A-Za-z]:\\{1,2}Users\\{1,2}|/home/|/Users/)" + SAFE_NAME + r"[^\s\\/\"'`<>|)]{2,}", re.I),
    "secret": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{32,}|AKIA[0-9A-Z]{16}|xox[abpr]-[A-Za-z0-9-]{20,})\b|-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "mail": re.compile(r"\b[A-Za-z0-9._%+-]+@(?!example\.|users\.noreply|anthropic\.com|sonatlas)[A-Za-z0-9-]+\.[A-Za-z]{2,}\b"),
}
BINARY = re.compile(r"\.(?:wav|mp3|flac|ogg|m4a|aac|pt|pth|ckpt|th|safetensors|onnx|npz|npy|pkl|exe|zip|gz|7z|sf2|dict)$", re.I)


def git(root: str, *a: str, data: bytes | None = None) -> bytes:
    return subprocess.run(["git", "-C", root, "-c", "core.quotepath=off", *a], input=data, capture_output=True, check=True).stdout


def refs(root: str) -> dict[str, str]:
    out = {}
    for line in git(root, "for-each-ref", "--format=%(refname) %(objectname) %(*objectname)").decode().splitlines():
        name, obj, *peeled = line.split()
        out[name] = peeled[0] if peeled else obj
    return out


def kind_of(ref: str) -> str:
    return "원격 추적" if ref.startswith("refs/remotes/") else "태그" if ref.startswith("refs/tags/") else "로컬 가지" if ref.startswith("refs/heads/") else "이 컴퓨터에만 있는 참조"


def reach(root: str, commit: str) -> dict:
    """그 커밋에 닿는 참조. 커밋이 없으면 exists가 False."""
    if subprocess.run(["git", "-C", root, "cat-file", "-e", commit + "^{commit}"], capture_output=True, check=False).returncode:
        return {"commit": commit, "exists": False}
    hit = {n: not subprocess.run(["git", "-C", root, "merge-base", "--is-ancestor", commit, o], capture_output=True, check=False).returncode for n, o in refs(root).items()}
    head = not subprocess.run(["git", "-C", root, "merge-base", "--is-ancestor", commit, "HEAD"], capture_output=True, check=False).returncode
    return {"commit": commit, "exists": True, "from_head": head, "refs": {n: kind_of(n) for n, ok in hit.items() if ok},
            "files_changed": len(git(root, "diff-tree", "-r", "--no-commit-id", "--name-only", commit).splitlines())}


def grams(lines) -> tuple[set, set]:
    cj, en = set(), set()
    for t in lines:
        s = "".join(CJK.findall(t))
        cj |= {s[i:i + 5] for i in range(len(s) - 4)}
        a = EN.findall(t.lower())
        en |= {" ".join(a[i:i + 4]) for i in range(len(a) - 3)}
    return cj, en


def lyric_hits(text: str, cj: set, en: set) -> set:
    hit = set()
    for line in text.split("\n"):
        for part in re.findall(r"[^\"'|,`]+", line):
            s = "".join(CJK.findall(part))
            hit |= {s[i:i + 5] for i in range(len(s) - 4)} & cj
        a = EN.findall(line.lower())
        hit |= {" ".join(a[i:i + 4]) for i in range(len(a) - 3)} & en
    return hit


def blobs(root: str) -> dict[str, str]:
    """블롭 → 처음 본 경로 (모든 참조)."""
    out = {}
    for line in git(root, "rev-list", "--objects", "--all").decode("utf-8", "replace").splitlines():
        sha, _, path = line.partition(" ")
        if path:
            out.setdefault(sha, path)
    return out


def read_all(root: str, shas: list[str]):
    """블롭을 하나의 프로세스로 읽는다. (sha, 내용)"""
    p = subprocess.Popen(["git", "-C", root, "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    for sha in shas:
        p.stdin.write(sha.encode() + b"\n")
        p.stdin.flush()
        head = p.stdout.readline().split()
        if len(head) < 3:
            continue
        body = p.stdout.read(int(head[2]))
        p.stdout.read(1)
        if head[1] == b"blob":
            yield sha, body
    p.stdin.close()
    p.wait()


def where(root: str, paths: dict[str, set]) -> dict[str, dict]:
    """걸린 경로가 어느 참조의 이력에 있나. 경로 → {참조 갈래: 그 경로를 건드린 커밋 수}"""
    out = {}
    names = refs(root)
    for path in paths:
        got = {}
        for ref in names:
            n = 0
            for c in git(root, "log", "--format=%H", ref, "--", path).decode().split():
                sha = git(root, "ls-tree", c, "--", path).decode().split()
                n += len(sha) > 2 and sha[2] in paths[path]
            if n:
                got[ref] = n
        out[path] = got
    return out


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("root")
    a.add_argument("--words", help="가사가 한 줄에 하나씩 든 파일. 저장소 밖에 둔다")
    a.add_argument("--commit", action="append", default=[])
    a.add_argument("--out")
    x = a.parse_args()
    body = {"commits": [reach(x.root, c) for c in x.commit], "refs": {n: kind_of(n) for n in refs(x.root)}, "remote_only_history": "미확인 (이 컴퓨터가 받아 둔 참조만 봄)"}
    if x.words or not x.commit:
        cj, en = grams(open(x.words, encoding="utf-8")) if x.words else (set(), set())
        names = blobs(x.root)
        found: dict[str, dict[str, dict]] = collections.defaultdict(dict)
        count = 0
        for sha, raw in read_all(x.root, list(names)):
            count += 1
            path = names[sha]
            if BINARY.search(path):
                found["binary"].setdefault(path, {"blobs": set(), "places": 0})["blobs"].add(sha)
            text = raw.decode("utf-8", "replace")
            for kind, rx in PATTERNS.items():
                n = len(rx.findall(text))
                if n:
                    f = found[kind].setdefault(path, {"blobs": set(), "places": 0})
                    f["blobs"].add(sha)
                    f["places"] = max(f["places"], n)
            if cj:
                h = lyric_hits(text, cj, en)
                if h:
                    f = found["lyric"].setdefault(path, {"blobs": set(), "places": 0})
                    f["blobs"].add(sha)
                    f["places"] = max(f["places"], len(h))
        messages = 0
        for c in git(x.root, "log", "--all", "--format=%B%x00").decode("utf-8", "replace").split("\0"):
            messages += bool(any(rx.search(c) for k, rx in PATTERNS.items() if k != "mail") or (cj and lyric_hits(c, cj, en)))
        body |= {"blobs_read": count, "lyric_pieces": [len(cj), len(en)] if cj else None, "messages_with_hits": messages,
                 "found": {k: {p: {"places": f["places"], "versions": len(f["blobs"]), "refs": r} for p, r in where(x.root, {p: f["blobs"] for p, f in v.items()}).items() for f in (v[p],)} for k, v in found.items()}}
    text = json.dumps(body, ensure_ascii=False, indent=1)
    if x.out:
        open(x.out, "w", encoding="utf-8").write(text + "\n")
    for c in body["commits"]:
        print(json.dumps(c, ensure_ascii=False))
    for k, v in body.get("found", {}).items():
        print(k, "경로", len(v), "·", "공개된 참조에 있는 경로", sum(any(kind_of(r) in ("원격 추적", "태그") for r in f["refs"]) for f in v.values()))
    if "blobs_read" in body:
        print("읽은 블롭", body["blobs_read"], "· 걸린 커밋 글", body["messages_with_hits"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
