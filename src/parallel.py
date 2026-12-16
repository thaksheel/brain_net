import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from tqdm import tqdm


class Progress:
    """Progress of one worker, kept in <logdir>/<name>.json for the monitor.

    Units are trainings (one per search combination and seed, one per evaluation seed)
    and baseline runs; `track` and `wrap` count them without changing the library code.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.done, self.total = 0, 0
        self.stage, self.state, self.error = "starting", "running", None
        self.started = time.time()
        self.write()

    def write(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.__dict__, default=str))
        os.replace(tmp, self.path)

    def add(self, n: int):
        self.total += n
        self.write()

    def set(self, stage: str):
        self.stage = stage
        self.write()

    def tick(self, n: int = 1):
        self.done += n
        self.write()

    def finish(self, state: str = "done", error: Optional[str] = None):
        self.state, self.error = state, error
        self.stage = state
        self.write()

    def wrap(self, obj, attr: str):
        """Count one unit each time obj.<attr>() returns."""
        fn = getattr(obj, attr)

        def counted(*args, **kwargs):
            out = fn(*args, **kwargs)
            self.tick()
            return out

        setattr(obj, attr, counted)
        return obj

    def track(self, evaluation):
        """Count every trainer.train() call made by an Evaluation (searches and seeds)."""
        make = evaluation.trainer

        def trainer(*args, **kwargs):
            return self.wrap(make(*args, **kwargs), "train")

        evaluation.trainer = trainer
        return evaluation


def read_status(path: Path) -> Optional[Dict]:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _worker(job: Callable, spec: Dict, device: str, logdir: str, threads: int):
    name = spec["name"]
    log = open(Path(logdir) / f"{name}.log", "a", buffering=1)
    sys.stdout = sys.stderr = log
    progress = Progress(Path(logdir) / f"{name}.json")
    try:
        import torch

        torch.set_num_threads(threads)
        if device.startswith("cuda"):
            torch.cuda.set_device(device)
        print(f"===== {name} on {device} | {time.ctime()}")
        job(spec, device, progress)
        progress.finish("done")
        print(f"===== {name} done | {time.ctime()}")
    except BaseException as e:
        traceback.print_exc()
        progress.finish("failed", f"{type(e).__name__}: {e}")
        raise SystemExit(1)
    finally:
        log.flush()


def run_parallel(
    job: Callable,
    specs: Sequence[Dict],
    logdir: str,
    devices: Optional[List[str]] = None,
    max_workers: Optional[int] = None,
    poll: float = 2.0,
) -> Dict[str, str]:
    """Run job(spec, device, progress) for every spec in its own process.

    One process per spec (at most `max_workers` at a time), assigned round-robin to
    `devices` (all visible GPUs by default). Each worker writes its output to
    <logdir>/<name>.log; this process shows one progress bar per spec until all finish.
    Returns {name: "done" | "failed"}.
    """
    import torch

    logdir = Path(logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    if devices is None:
        n = torch.cuda.device_count()
        devices = [f"cuda:{i}" for i in range(n)] or ["cpu"]
    max_workers = max_workers or len(specs)
    threads = max(1, (os.cpu_count() or 1) // min(max_workers, len(specs)))
    names = [s["name"] for s in specs]
    for name in names:
        (logdir / f"{name}.json").unlink(missing_ok=True)

    ctx = mp.get_context("spawn")
    pending = list(enumerate(specs))
    running: Dict[str, mp.Process] = {}
    states: Dict[str, str] = {}
    width = max(len(n) for n in names)
    bars = {
        name: tqdm(
            total=1,
            position=i,
            desc=name.ljust(width),
            leave=True,
            bar_format="{desc} {percentage:3.0f}%|{bar:30}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}",
        )
        for i, name in enumerate(names)
    }
    for bar in bars.values():
        bar.set_postfix_str("waiting")
    print(f"logs: {logdir}/<dataset>.log | devices: {devices}", file=sys.stderr)
    try:
        while pending or running:
            while pending and len(running) < max_workers:
                i, spec = pending.pop(0)
                device = devices[i % len(devices)]
                p = ctx.Process(
                    target=_worker,
                    args=(job, spec, device, str(logdir), threads),
                    name=spec["name"],
                )
                p.start()
                running[spec["name"]] = p
            for name, p in list(running.items()):
                status = read_status(logdir / f"{name}.json")
                bar = bars[name]
                if status:
                    bar.total = max(status["total"], 1)
                    bar.n = status["done"]
                    bar.set_postfix_str(status["stage"], refresh=False)
                    bar.refresh()
                if not p.is_alive():
                    p.join()
                    ok = p.exitcode == 0 and status and status["state"] == "done"
                    states[name] = "done" if ok else "failed"
                    bar.set_postfix_str(
                        "done" if ok else f"FAILED (see {logdir / name}.log)"
                    )
                    del running[name]
            time.sleep(poll)
    except KeyboardInterrupt:
        for p in running.values():
            p.terminate()
        raise
    finally:
        for bar in bars.values():
            bar.close()
    return states
