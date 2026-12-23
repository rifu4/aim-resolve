"""Resources of a pipeline step: wall-clock time, peak GPU memory of the process, the total use and the mean
utilisation of its GPU, peak RAM, and timestamps of events (e.g. every KL iteration of a reconstruction).

    with track(odir, it, "reconstruct") as mon:
        ...
        mon.event("kl", nit)   # in a callback

writes ``{odir}/logs/{it}_{step}.json``. The GPU is polled with ``nvidia-smi`` every ``interval`` seconds
(JAX's own memory statistics give no peak with the "platform" allocator); a shared GPU is not attributed
per process, so the total use of the GPU at the time of the peak is recorded as well.
"""

import json
import os
import resource
import subprocess
import threading
import time
from contextlib import contextmanager


def _smi(args):
    try:
        out = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=20)
        return [[x.strip() for x in line.split(",")] for line in out.stdout.strip().splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def _visible_gpus():
    """Indices and uuids of the GPUs this process may use (CUDA_VISIBLE_DEVICES, by index or uuid)."""
    gpus = _smi(["--query-gpu=index,uuid"])
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is None or vis.strip() == "":
        return [] if vis is not None else gpus
    want = [v.strip() for v in vis.split(",")]
    return [g for g in gpus if g[0] in want or g[1] in want]


class Monitor:
    """Poll the GPU memory of this process and of its GPUs; collect events."""

    def __init__(self, interval=10.0):
        self.interval = interval
        self.pid = os.getpid()
        self.gpus = _visible_gpus()
        self.peak_gpu_mb = 0
        self.peak_gpu_total_mb = 0  # total use of the GPU when this process had its peak
        self.max_gpu_total_mb = 0
        self.util = []
        self.peak_rss_mb = 0
        self.events = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _rss_mb(self):
        try:
            with open(f"/proc/{self.pid}/status") as f:
                for line in f:
                    if line.startswith("VmRSS"):
                        return int(line.split()[1]) // 1024
        except OSError:
            pass
        return 0

    def poll(self):
        self.peak_rss_mb = max(self.peak_rss_mb, self._rss_mb())
        if not self.gpus:
            return
        uuids = {g[1] for g in self.gpus}
        own = sum(int(float(r[2])) for r in _smi(["--query-compute-apps=pid,gpu_uuid,used_memory"])
                  if len(r) >= 3 and r[0] == str(self.pid) and r[1] in uuids)
        stats = [r for r in _smi(["--query-gpu=uuid,memory.used,utilization.gpu"]) if r and r[0] in uuids]
        total = sum(int(float(r[1])) for r in stats)
        if stats:
            self.util.append(sum(float(r[2]) for r in stats) / len(stats))
        self.max_gpu_total_mb = max(self.max_gpu_total_mb, total)
        if own >= self.peak_gpu_mb:
            self.peak_gpu_mb, self.peak_gpu_total_mb = own, total

    def _run(self):
        while not self._stop.wait(self.interval):
            self.poll()

    def event(self, name, value=None):
        """Timestamp of an event (e.g. the end of a KL iteration)."""
        self.events.append(dict(name=name, value=value, time=round(time.time(), 1)))

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)
        self.poll()


@contextmanager
def track(odir, it, step, interval=10.0, extra=None):
    """Track a pipeline step and write ``{odir}/logs/{it}_{step}.json`` (also if the step fails)."""
    mon = Monitor(interval)
    t0 = time.time()
    mon.start()
    status = "ok"
    try:
        yield mon
    except BaseException as err:
        status = f"failed: {type(err).__name__}: {err}"[:300]
        raise
    finally:
        mon.stop()
        t1 = time.time()
        peak_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024  # kB -> MB (Linux)
        out = dict(
            step=step, it=int(it), status=status, start=round(t0, 1), end=round(t1, 1), seconds=round(t1 - t0, 1),
            gpus=[g[0] for g in mon.gpus], peak_gpu_mb=mon.peak_gpu_mb, gpu_total_at_peak_mb=mon.peak_gpu_total_mb,
            max_gpu_total_mb=mon.max_gpu_total_mb,
            mean_gpu_util=round(sum(mon.util) / len(mon.util), 1) if mon.util else None,
            peak_rss_mb=max(mon.peak_rss_mb, peak_self), events=mon.events, **(extra or {}),
        )
        try:
            os.makedirs(f"{odir}/logs", exist_ok=True)
            with open(f"{odir}/logs/{int(it)}_{step}.json", "w") as f:
                json.dump(out, f, indent=1)
        except OSError as err:
            print(f"warning: resources of {step} not written ({err})")


_CURRENT = []


def current():
    """The monitor of the running step (None outside of ``track``), e.g. for events in callbacks."""
    return _CURRENT[-1] if _CURRENT else None


@contextmanager
def track_step(argv, step, interval=10.0):
    """``track`` for a pipeline script: the run directory from the ``base.yml`` among the arguments, the
    iteration from the last argument."""
    from .optimize.yml import yaml_load

    base = next((a for a in argv if str(a).endswith("base.yml")), None)
    try:
        odir, it = yaml_load(base)["base_opt"]["odir"], int(argv[-1])
    except Exception as err:  # never fail a step for its monitoring
        print(f"warning: no resource tracking ({type(err).__name__}: {err})")
        yield None
        return
    with track(odir, it, step, interval) as mon:
        _CURRENT.append(mon)
        try:
            yield mon
        finally:
            _CURRENT.pop()
