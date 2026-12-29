"""앱의 작업 프로세스와 같은 함수를 이 프로세스 안에서 부른다. 정확도를 잴 때만 쓴다 (모델을 한 번만 불러온다). 시간은 이것으로 재지 않는다.

    from quick import Runner;  LyricsEngine(Runner(threads=2))

바뀌는 것은 모델을 다시 불러오지 않는다는 것뿐이다. 난수 씨앗은 asr이 부를 때마다 다시 정한다. 시간 한도는 끈다: 함께 돌린 작업의 수에 따라 결과가 달라지지 않게."""

from __future__ import annotations

import io


class Runner:
    def __init__(self, threads: int = 2, timeless: bool = True) -> None:
        import torch

        from amp.engine import threads as TH
        from amp.engine import worker
        from amp.lyrics import asr, mms

        torch.set_num_threads(threads)
        self.worker, self.timeless, self.kept = worker, timeless, {}
        load_asr, load_mms = asr.load_model, mms.load

        def whisper_model(name, device, root, allow_download=True):
            if ("asr", name) not in self.kept:
                m = load_asr(name, device, root, allow_download)
                self.kept["asr", name] = (m, m.encoder.forward)
            m, forward = self.kept["asr", name]
            m.__dict__.pop("decode", None)  # asr이 앞에서 끼운 것을 걷어 낸다
            m.encoder.forward = forward
            return m

        def aligner(folder, device):
            if "mms" not in self.kept:
                self.kept["mms"] = load_mms(folder, device)
            return self.kept["mms"]

        asr.load_model, mms.load, TH.attach = whisper_model, aligner, lambda *_a: None
        worker._PROTO = io.StringIO()  # noqa: SLF001 - 진행 알림은 버린다

    def __call__(self, command, args, progress, token, numba_cache_dir="", **own):
        if own:
            raise RuntimeError("다른 환경의 모델은 작업 프로세스로 돌리세요")
        args = {k: v for k, v in args.items() if k != "limit_s"}
        if self.timeless and args.get("budget"):
            args["budget"] = {**args["budget"], "window_s": 1800.0, "total_s": 7200.0}
        self.worker._PROTO.seek(0)  # noqa: SLF001
        self.worker._PROTO.truncate()  # noqa: SLF001
        return dict(self.worker.COMMANDS[command](args))
