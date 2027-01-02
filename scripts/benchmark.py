#!/usr/bin/env python3
"""benchmark.py — T6: same benchmark for everyone.

One command that records machine, commit, model, flags and the median of N
runs, so results from two people can be compared directly (docs/ROADMAP.md T6).

What it does:
  1. Starts `bloodengine serve` on a free port with engine-default settings
     (plus `--max-context` sized to the suite, and any `--serve-args`).
  2. Waits for /health, then runs a fixed prompt suite over the
     OpenAI-compatible /v1/chat/completions SSE endpoint.
  3. Each request gets a unique `[bench ...]` nonce prefix so it cannot
     reuse the entire prompt; fixed chat-template tokens may still be cached.
  4. Reports per-test medians of client-visible TTFT, total wall time,
     end-to-end output tokens/s, and server-reported prefill/decode rates
     where available, plus a header block (machine, OS, git commit, binary,
     model, serve flags, date, reps, tier).

Usage:
  python3 scripts/benchmark.py --model /path/to/model
  python3 scripts/benchmark.py --model /path/to/model --tier full  # +29k/58k prefill
  python3 scripts/benchmark.py --model /path/to/model --reps 5 --serve-args "--spec mtp"
  python3 scripts/benchmark.py --model /path/to/model.gguf --engine ./bloodengine --json
  python3 scripts/benchmark.py --model /path/to/model --serve-args "--api-key KEY"

Requires: Python 3.9+ (stdlib only), a built `bloodengine` binary
(`blood build bloodengine.cli.main -o ./bloodengine`) and a model path.
Progress goes to stderr; the report (table or --json) goes to stdout.
Serve logs go to the system temp dir as bloodengine-bench-serve.log.

Exit codes: 0 = all tests ok, 2 = one or more tests errored.

Copyright (c) 2026 Jinho Jang (jjang-ai)
Licensed under the MIT License.
"""

import argparse
from collections import deque
import glob
import json
import math
import os
import platform
import shlex
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API_KEY = None

# Fixed prompt corpus. Identical on every machine — do not "improve" it,
# comparability depends on byte-identical prompts.
PARA = ("The quick brown fox jumps over the lazy dog. Machine learning models "
        "process tokens through transformer layers with attention mechanisms. ")

# (name, target prompt tokens, max_tokens). Prefill tiers use tiny max_tokens
# because only TTFT/prefill rate matters there.
SUITE_DEFAULT = [
    ("decode_short", 64, 256),
    ("decode_med", 2000, 256),
    ("prefill_8k", 8000, 8),
]
SUITE_FULL = SUITE_DEFAULT + [
    ("prefill_29k", 29000, 8),
    ("prefill_58k", 58000, 8),
]


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def out(msg):
    print(msg, flush=True)


def shorten(p):
    """Replace $HOME with ~ so reports don't leak the user's name."""
    return p.replace(os.path.expanduser("~"), "~")


def machine_info():
    info = {"system": platform.system(), "release": platform.release(),
            "machine": platform.machine()}
    if info["system"] == "Darwin":
        for key, name in (("hw.model", "model"), ("machdep.cpu.brand_string", "cpu"),
                          ("hw.memsize", "mem_bytes")):
            try:
                out = subprocess.run(["sysctl", "-n", key], capture_output=True,
                                     text=True, timeout=5).stdout.strip()
                if key == "hw.memsize":
                    info[name] = "%.1f GB" % (int(out) / 2**30)
                else:
                    info[name] = out
            except Exception:
                pass
    elif info["system"] == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        info["cpu"] = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass
        if shutil.which("nvidia-smi"):
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name,memory.total",
                     "--format=csv,noheader"], capture_output=True, text=True,
                    timeout=10).stdout.strip()
                if out:
                    info["gpu"] = out.replace("\n", "; ")
            except Exception:
                pass
    info["processor"] = platform.processor() or "unknown"
    return info


def git_commit():
    """HEAD of the checkout containing this script — identifies the source
    tree the benchmark ran from, not necessarily the binary's build commit.
    '+dirty' marks uncommitted changes to tracked files."""
    try:
        res = subprocess.run(["git", "-C", REPO_ROOT, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        if res.returncode == 0:
            sha = res.stdout.strip()
            st = subprocess.run(["git", "-C", REPO_ROOT, "status",
                                 "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True, timeout=10)
            if st.returncode == 0 and st.stdout.strip():
                sha += "+dirty"
            return sha
    except Exception:
        pass
    return "unknown"


def pick_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Server:
    def __init__(self, argv, log_path, health_timeout):
        self.argv = argv
        self.log_path = log_path
        self.health_timeout = health_timeout
        self.proc = None
        self.base = None

    def start(self):
        logf = open(self.log_path, "w")
        # The engine library is looked for next to the program, also in
        # native/metal/build and native/cuda/build there. A program built
        # somewhere else needs BLOODENGINE_ENGINE_LIB.
        self.proc = subprocess.Popen(self.argv, stdout=logf,
                                     stderr=subprocess.STDOUT,
                                     cwd=REPO_ROOT)
        deadline = time.perf_counter() + self.health_timeout
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    "bloodengine exited during startup (code %s); "
                    "see %s" % (self.proc.returncode, self.log_path))
            try:
                with urllib.request.urlopen(self.base + "/health",
                                            timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(2)
        else:
            raise RuntimeError("server did not become healthy within %ds; "
                               "see %s" % (self.health_timeout, self.log_path))
        # /health can report ok before the live engine attaches — probe a
        # real chat completion until it stops returning 503.
        probe = {"model": MODEL_ID,
                 "messages": [{"role": "user", "content": "hi"}],
                 "max_tokens": 1, "temperature": 0, "ignore_eos": True}
        ready_deadline = time.perf_counter() + self.health_timeout
        while time.perf_counter() < ready_deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    "bloodengine exited during startup (code %s); "
                    "see %s" % (self.proc.returncode, self.log_path))
            try:
                http_json(self.base + "/v1/chat/completions", probe,
                          timeout=60)
                return
            except urllib.error.HTTPError as e:
                if e.code == 401:
                    raise RuntimeError(
                        "serve rejected the API key (HTTP 401); pass the "
                        "server's key as --serve-args \"--api-key ...\"")
                time.sleep(2)
            except Exception:
                time.sleep(2)
        raise RuntimeError("engine did not become ready within %ds; "
                           "see %s" % (self.health_timeout, self.log_path))

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def request_headers():
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = "Bearer " + API_KEY
    return headers


def serve_api_key(serve_args):
    key = None
    for i, arg in enumerate(serve_args[:-1]):
        if arg == "--api-key":
            key = serve_args[i + 1]
    return key


def redact_api_key(argv):
    shown = list(argv)
    for i, arg in enumerate(argv):
        if arg == "--api-key" and i + 1 < len(shown):
            shown[i + 1] = "<api-key>"
        elif arg.startswith("--api-key="):
            shown[i] = "--api-key=<api-key>"
    return shown


def http_json(path, payload, timeout=60):
    req = urllib.request.Request(
        path, data=json.dumps(payload).encode(),
        headers=request_headers())
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def tokenize(base, text):
    return http_json(base + "/tokenize",
                     {"model": MODEL_ID, "prompt": text}, timeout=300)["count"]


def token_count(value):
    """Reject bools, floats and negative values in token accounting."""
    return value if type(value) is int and 0 <= value <= 0xffffffff else None


def positive_ms(value):
    if type(value) not in (int, float):
        return None
    try:
        return value if math.isfinite(value) and value > 0 else None
    except OverflowError:
        return None


def phase_rate(count, duration_ms):
    if not count or duration_ms is None:
        return None
    rate = count * 1000 / duration_ms
    return rate if math.isfinite(rate) else None


def server_rates(usage, timings, wall_s):
    """Rates from engine durations, never from the spacing of SSE frames.

    The OpenAiTimings contract is prompt_n = prompt_tokens - cache_n and
    predicted_n = completion_tokens. The server may omit timings (or emit
    zero durations for an unavailable phase), so missing values stay None.
    Reject inconsistent counts/over-wall durations rather than borrowing
    unrelated client timings. A client stopwatch can measure delivery and
    total time, not phase boundaries in a buffered response.
    """
    if timings is None:
        return None, None, None, "absent"
    if not isinstance(timings, dict):
        return None, None, None, "invalid_metadata"
    pt = token_count(usage.get("prompt_tokens"))
    ct = token_count(usage.get("completion_tokens"))
    cached = token_count(timings.get("cache_n"))
    pn = token_count(timings.get("prompt_n"))
    dn = token_count(timings.get("predicted_n"))
    pm = positive_ms(timings.get("prompt_ms"))
    dm = positive_ms(timings.get("predicted_ms"))
    details = usage.get("prompt_tokens_details")
    # Details are optional; an explicitly supplied cached_tokens must be
    # a valid count, rather than being silently treated as missing.
    has_usage_cached = isinstance(details, dict) and "cached_tokens" in details
    usage_cached = (token_count(details["cached_tokens"]) if has_usage_cached else None)
    if (None in (pt, ct, cached, pn, dn) or pn + cached != pt or dn != ct
            or (has_usage_cached and (usage_cached is None or usage_cached != cached))):
        return None, None, None, "invalid_counts"
    # Allow small stopwatch/scheduling differences, but reject phase times
    # materially larger than the whole client-observed request.
    wall_ms = wall_s * 1000
    if (pm or 0) + (dm or 0) > wall_ms + max(5.0, wall_ms * 0.05):
        return None, None, cached, "invalid_duration"
    pf = phase_rate(pn, pm)
    dec = phase_rate(dn, dm)
    status = "valid" if pf is not None and dec is not None else "partial"
    return pf, dec, cached, status


def delivery_state(ct, chunks, ttft_s, span_s, wall_s, prompt_ms=None, predicted_ms=None):
    """Describe the observed delivery, not the cause of transport batching."""
    if not chunks:
        return "no_content"
    if ct <= 1:
        return "single_token"
    if chunks == 1:
        return "single_frame"
    # Heuristic, not a hardware speed limit: nearly all elapsed time before
    # the first content and nearly all subsequent content arriving at once.
    if (ct >= 8 and wall_s > 0 and ttft_s is not None and span_s is not None
            and ttft_s >= 0.9 * wall_s and span_s <= 0.1 * wall_s):
        # Long-prompt prefill tiers (e.g. prefill_8k with max_tokens=8) legitimately
        # spend >90% of wall time in prefill and <10% streaming the remaining tokens.
        # When validated engine timings agree with both client TTFT and decode span,
        # the prefill/decode boundary is real rather than transport-buffered.
        if (prompt_ms is not None and predicted_ms is not None
                and ttft_s <= (prompt_ms / 1000.0) * 1.15 + 0.05
                and span_s >= (predicted_ms / 1000.0) * 0.5):
            return "multi_frame"
        return "buffered_looking"
    return "multi_frame"


MIN_GAUGE_SAMPLES = 3


def positive_float(value):
    if type(value) not in (int, float):
        return None
    try:
        return float(value) if math.isfinite(value) and value > 0 else None
    except OverflowError:
        return None


def _read_int_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return int(f.read().strip())


def resolve_gpu_index(explicit_index=None, env=None):
    """Select the single NVIDIA GPU index/ID when using nvidia-smi."""
    if explicit_index is not None and str(explicit_index).strip() != "":
        return str(explicit_index).strip()
    environ = os.environ if env is None else env
    cvd = environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd and cvd.lower() not in ("none", "-1"):
        first = cvd.split(",")[0].strip()
        if first:
            return first
    return "0"


def _integrate_samples(samples, win_a, win_b, min_samples=MIN_GAUGE_SAMPLES):
    """Integrate timestamped (t, watts) samples strictly within [win_a, win_b]."""
    win = sorted((t, w) for (t, w) in samples if win_a <= t <= win_b)
    count = len(win)
    span_wall = win_b - win_a
    if count < min_samples or positive_float(span_wall) is None:
        return None, None, count
    area = 0.0
    total_dt = 0.0
    for (t0, w0), (t1, w1) in zip(win, win[1:]):
        dt = t1 - t0
        if dt > 0:
            area += 0.5 * (w0 + w1) * dt
            total_dt += dt
    if total_dt > 0:
        power_w = positive_float(area / total_dt)
    else:
        power_w = positive_float(sum(w for _, w in win) / count)
    if power_w is None:
        return None, None, count
    energy_j = positive_float(power_w * span_wall)
    return power_w, energy_j, count


class EnergyCounterSensor:
    """Exact microjoule hardware counter (DRM energy1_input or Intel RAPL)."""

    def __init__(self, label, energy_path, max_range_path=None):
        self.label = label
        self.energy_path = energy_path
        self.max_range_path = max_range_path
        self._max_range_uj = None
        if max_range_path:
            try:
                val = _read_int_file(max_range_path)
                if val > 0:
                    self._max_range_uj = val
            except (OSError, ValueError):
                pass

    def _read_uj(self):
        try:
            val = _read_int_file(self.energy_path)
            return val if val >= 0 else None
        except (OSError, ValueError):
            return None

    def _delta_energy(self, u0, u1, dt_s):
        if u0 is None or u1 is None or u0 < 0 or u1 < 0 or positive_float(dt_s) is None:
            return None, None, 0
        if u1 >= u0:
            delta_uj = u1 - u0
        elif self._max_range_uj is not None and self._max_range_uj >= u0:
            delta_uj = (self._max_range_uj - u0) + u1
        else:
            return None, None, 0
        energy_j = positive_float(delta_uj / 1_000_000.0)
        if energy_j is None:
            return None, None, 2
        power_w = positive_float(energy_j / dt_s)
        return power_w, energy_j, 2

    def measure_idle(self, seconds=3.0):
        if positive_float(seconds) is None:
            return None
        t0 = time.perf_counter()
        u0 = self._read_uj()
        if u0 is None:
            return None
        time.sleep(seconds)
        u1 = self._read_uj()
        dt = time.perf_counter() - t0
        pw, _, _ = self._delta_energy(u0, u1, dt)
        return pw

    def start_window(self):
        return {
            "t_start": time.perf_counter(),
            "u_start": self._read_uj(),
            "t_first": None,
            "u_first": None,
        }

    def mark_first_token(self, token):
        if isinstance(token, dict) and token.get("t_first") is None:
            token["t_first"] = time.perf_counter()
            token["u_first"] = self._read_uj()

    def finish_window(self, token, phase):
        if not isinstance(token, dict):
            return None, None, 0
        t_end = time.perf_counter()
        u_end = self._read_uj()
        t_first = token.get("t_first")
        u_first = token.get("u_first")
        if t_first is None or u_first is None:
            return None, None, 0
        if phase == "prefill":
            return self._delta_energy(token.get("u_start"), u_first, t_first - token["t_start"])
        return self._delta_energy(u_first, u_end, t_end - t_first)

    def close(self):
        pass


class ContinuousGaugeSensor:
    """Thread-safe ring of timestamped power readings (Watts) with phase slicing."""

    def __init__(self, label, min_samples=MIN_GAUGE_SAMPLES):
        self.label = label
        self.min_samples = min_samples
        self._lock = threading.Lock()
        self._samples = deque(maxlen=36000)
        self._stop_ev = threading.Event()
        self._thread = None

    def _record(self, watts, now=None):
        val = positive_float(watts)
        if val is None:
            return
        ts = time.perf_counter() if now is None else now
        with self._lock:
            self._samples.append((ts, val))

    def measure_idle(self, seconds=3.0):
        if positive_float(seconds) is None:
            return None
        t0 = time.perf_counter()
        time.sleep(seconds)
        t1 = time.perf_counter()
        with self._lock:
            snap = list(self._samples)
        pw, _, _ = _integrate_samples(snap, t0, t1, self.min_samples)
        return pw

    def start_window(self):
        return {"t_start": time.perf_counter(), "t_first": None}

    def mark_first_token(self, token):
        if isinstance(token, dict) and token.get("t_first") is None:
            token["t_first"] = time.perf_counter()

    def finish_window(self, token, phase):
        if not isinstance(token, dict):
            return None, None, 0
        t_end = time.perf_counter()
        t_first = token.get("t_first")
        if t_first is None:
            return None, None, 0
        win_a, win_b = (token["t_start"], t_first) if phase == "prefill" else (t_first, t_end)
        with self._lock:
            snap = list(self._samples)
        return _integrate_samples(snap, win_a, win_b, self.min_samples)

    def close(self):
        self._stop_ev.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)


class NvidiaSmiStreamSensor(ContinuousGaugeSensor):
    """Single persistent `nvidia-smi -i <gpu> -lms <ms>` power reader."""

    def __init__(self, label, gpu_id, interval_ms=100, min_samples=MIN_GAUGE_SAMPLES):
        super().__init__(label, min_samples=min_samples)
        self.gpu_id = str(gpu_id)
        self.interval_ms = int(interval_ms)
        self._proc = subprocess.Popen(
            ["nvidia-smi", "-i", self.gpu_id,
             "--query-gpu=power.draw", "--format=csv,noheader,nounits",
             "-lms", str(self.interval_ms)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        stdout = self._proc.stdout
        if stdout is None:
            return
        for line in stdout:
            if self._stop_ev.is_set():
                break
            text = line.strip()
            if not text:
                continue
            try:
                val = float(text.split(",")[0].strip())
            except ValueError:
                continue
            self._record(val)

    def wait_for_sample(self, timeout_s=2.0):
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            with self._lock:
                if self._samples:
                    return True
            if self._proc.poll() is not None:
                return False
            time.sleep(0.05)
        return False

    def close(self):
        self._stop_ev.set()
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=2.0)
        super().close()
        if self._proc is not None and self._proc.stdout is not None:
            try:
                self._proc.stdout.close()
            except OSError:
                pass


class HwmonGaugeSensor(ContinuousGaugeSensor):
    """Background reader for Linux DRM hwmon microwatt power files."""

    def __init__(self, label, power_path, interval_s=0.1, min_samples=MIN_GAUGE_SAMPLES):
        super().__init__(label, min_samples=min_samples)
        self.power_path = power_path
        self.interval_s = interval_s
        self._poll_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _poll_once(self):
        try:
            self._record(_read_int_file(self.power_path) / 1_000_000.0)
        except (OSError, ValueError):
            pass

    def _loop(self):
        while not self._stop_ev.wait(self.interval_s):
            self._poll_once()


def detect_power_sensor(mode="auto", gpu_index=None, system=None,
                        rapl_root="/sys/class/powercap",
                        drm_root="/sys/class/drm", env=None):
    """Detect a non-blocking hardware power/energy sensor for the active GPU."""
    if mode == "off":
        return None, "disabled"
    sys_name = system if system is not None else platform.system()
    if sys_name != "Linux":
        return None, "unavailable"

    environ = os.environ if env is None else env
    cvd = environ.get("CUDA_VISIBLE_DEVICES", "").strip().lower()
    cuda_hidden = gpu_index is None and cvd in ("-1", "none")
    target_gpu = resolve_gpu_index(gpu_index, env=environ)

    if not cuda_hidden and shutil.which("nvidia-smi"):
        sensor = None
        try:
            label = "nvidia-smi:gpu%s" % target_gpu
            sensor = NvidiaSmiStreamSensor(label, target_gpu, interval_ms=100)
            if sensor.wait_for_sample(timeout_s=2.0):
                return sensor, label
            sensor.close()
        except Exception:
            if sensor is not None:
                try:
                    sensor.close()
                except Exception:
                    pass

    card_dirs = sorted(glob.glob(os.path.join(drm_root, "card*", "device", "hwmon", "hwmon*")))
    if card_dirs:
        unique_cards = sorted({
            os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(d))))
            for d in card_dirs
        })
        explicit_card = ("card%s" % str(gpu_index).strip()) if (gpu_index is not None and str(gpu_index).strip() != "") else None
        if explicit_card is not None:
            ordered = [d for d in card_dirs if os.sep + explicit_card + os.sep in d]
        elif len(unique_cards) == 1:
            ordered = card_dirs
        else:
            # BE_VULKAN_DEVICE indexes Vulkan physical devices, not DRM cardN numbers;
            # refuse to guess when multiple DRM cards are present.
            return None, "unavailable (multiple drm cards; pass --gpu-index)"
        for hwdir in ordered:
            card_name = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(hwdir))))
            drv = "gpu"
            name_path = os.path.join(hwdir, "name")
            try:
                with open(name_path, "r", encoding="utf-8") as nf:
                    raw_name = nf.read().strip()
                if raw_name:
                    drv = raw_name
            except OSError:
                pass
            energy_path = os.path.join(hwdir, "energy1_input")
            if os.path.isfile(energy_path):
                try:
                    if _read_int_file(energy_path) >= 0:
                        label = "drm-hwmon:%s:%s" % (card_name, drv)
                        return EnergyCounterSensor(label, energy_path), label
                except (OSError, ValueError):
                    pass
            for pfile in ("power1_average", "power1_input"):
                ppath = os.path.join(hwdir, pfile)
                if os.path.isfile(ppath):
                    try:
                        if positive_float(_read_int_file(ppath) / 1_000_000.0) is not None:
                            label = "drm-hwmon:%s:%s" % (card_name, drv)
                            return HwmonGaugeSensor(label, ppath), label
                    except (OSError, ValueError):
                        pass

    rapl_dir = os.path.join(rapl_root, "intel-rapl:0")
    rapl_energy = os.path.join(rapl_dir, "energy_uj")
    if os.path.exists(rapl_energy):
        try:
            if _read_int_file(rapl_energy) >= 0:
                domain = "package-0"
                try:
                    with open(os.path.join(rapl_dir, "name"), "r", encoding="utf-8") as df:
                        raw_domain = df.read().strip()
                    if raw_domain:
                        domain = raw_domain
                except OSError:
                    pass
                label = "intel-rapl:%s" % domain
                max_path = os.path.join(rapl_dir, "max_energy_range_uj")
                return EnergyCounterSensor(label, rapl_energy, max_path), label
        except PermissionError:
            return None, "unavailable (intel-rapl permission denied)"
        except (OSError, ValueError):
            pass

    return None, "unavailable"


def usage_cached_tokens(usage):
    """Extract validated usage.prompt_tokens_details.cached_tokens if present."""
    if not isinstance(usage, dict):
        return False, None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and "cached_tokens" in details:
        return True, token_count(details["cached_tokens"])
    return False, None


def power_metrics(phase, power_w, energy_j, sample_count, prompt_tok, cached_tok,
                  compl_tok, prefill_tps, decode_tps):
    """Derive phase-isolated J/tok and tok/s/W for prefill or decode."""
    pw = positive_float(power_w)
    ej = positive_float(energy_j)
    samples = sample_count if type(sample_count) is int and sample_count >= 0 else 0
    if phase == "prefill":
        # Require a validated cached token count so uncached prompt tokens are never overestimated.
        phase_tok = (prompt_tok - cached_tok
                     if type(cached_tok) is int and type(prompt_tok) is int and prompt_tok >= cached_tok
                     else None)
        phase_tps = prefill_tps
    else:
        phase_tok = compl_tok
        phase_tps = decode_tps
    j_per_tok = (positive_float(ej / phase_tok)
                 if ej is not None and type(phase_tok) is int and phase_tok > 0 else None)
    tok_s_per_w = (positive_float(phase_tps / pw)
                   if pw is not None and positive_float(phase_tps) is not None else None)
    return {
        "power_phase": phase,
        "power_samples": samples,
        "power_w": pw,
        "energy_j": ej,
        "j_per_tok": j_per_tok,
        "tok_s_per_w": tok_s_per_w,
    }


def chat(base, prompt, max_tokens, request_timeout, power_sensor=None, power_phase=None):
    phase = power_phase if power_phase in ("prefill", "decode") else (
        "decode" if max_tokens >= 32 else "prefill"
    )
    body = {"model": MODEL_ID,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "ignore_eos": True,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers=request_headers())
    power_token = None
    if power_sensor is not None:
        try:
            power_token = power_sensor.start_window()
        except Exception:
            power_token = None
    t0 = time.perf_counter()
    first = last = None
    content_frames = 0
    usage = timings = None
    completed = False
    power_w = energy_j = None
    power_samples = 0
    try:
        with urllib.request.urlopen(req, timeout=request_timeout) as resp:
            for line in resp:
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    completed = True
                    break
                try:
                    j = json.loads(payload)
                except ValueError:
                    continue
                if j.get("error"):
                    raise RuntimeError("stream returned an error: %s" % j["error"])
                ch = (j.get("choices") or [{}])[0]
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    now = time.perf_counter()
                    if first is None:
                        first = now
                        if power_sensor is not None and power_token is not None:
                            try:
                                power_sensor.mark_first_token(power_token)
                            except Exception:
                                pass
                    last = now
                    content_frames += 1
                if j.get("usage"):
                    usage = j["usage"]
                    # OpenAI-compatible timings belong to the same usage chunk.
                    timings = j.get("timings")
    finally:
        wall_s = time.perf_counter() - t0
        if power_sensor is not None and power_token is not None:
            try:
                power_w, energy_j, power_samples = power_sensor.finish_window(power_token, phase)
            except Exception:
                power_w = energy_j = None
                power_samples = 0
    if not completed:
        raise RuntimeError("stream ended without [DONE]")
    if not isinstance(usage, dict):
        raise RuntimeError("stream ended without usage data")
    pt = token_count(usage.get("prompt_tokens"))
    ct = token_count(usage.get("completion_tokens"))
    if pt is None or ct is None:
        raise RuntimeError("stream returned invalid usage token counts")
    ttft_s = (first - t0) if first is not None else None
    span_s = (last - first) if first is not None else None
    pf, dec, cached, timing_status = server_rates(usage, timings, wall_s)
    valid_pm = positive_ms(timings.get("prompt_ms")) if timing_status == "valid" else None
    valid_dm = positive_ms(timings.get("predicted_ms")) if timing_status == "valid" else None
    deliv = delivery_state(ct, content_frames, ttft_s, span_s, wall_s,
                           prompt_ms=valid_pm, predicted_ms=valid_dm)
    # Suppress phase-isolated power whenever delivery hides the prefill/decode boundary
    # (buffered or single-frame responses arrive after decode finishes, mixing both phases).
    if deliv in ("buffered_looking", "single_frame", "no_content") or (phase == "decode" and deliv == "single_token"):
        power_w = energy_j = None
    effective_cached = cached
    if effective_cached is None:
        has_uc, uc_val = usage_cached_tokens(usage)
        if has_uc and uc_val is not None and uc_val <= pt:
            effective_cached = uc_val
    pm = power_metrics(phase, power_w, energy_j, power_samples, pt, effective_cached, ct, pf, dec)
    return {"prompt_tok": pt, "compl_tok": ct, "ttft_s": ttft_s,
            "wall_s": wall_s,
            "completion_e2e_tps": ct / wall_s if wall_s > 0 else None,
            "stream_span_s": span_s, "content_frames": content_frames,
            "delivery": deliv,
            "server_timing_status": timing_status, "cached_tok": cached,
            "prefill_tps": pf, "decode_tps": dec, **pm}


def make_prompt(base, target):
    """Size a PARA*n prompt to ~target tokens via /tokenize (one adjust pass)."""
    sample = PARA * 20
    per = tokenize(base, sample) / 20.0
    n = max(1, int(target / per))
    text = PARA * n
    c = tokenize(base, text)
    if abs(c - target) > target * 0.05:
        n = max(1, int(n * target / c))
        text = PARA * n
    return text


def bench_prefix(run_nonce, test, rep):
    """Opening text of one request. The test name is in it because every base
    is the same paragraph repeated: without it a longer test starts with the
    whole text of a shorter one, and the prefix cache can skip that part."""
    return "[bench %s %s %s] " % (run_nonce, test, rep)


def median_or_none(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def fmt(v, nd=1):
    return ("%.*f" % (nd, v)) if v is not None else "-"


def split_serve_args(text):
    """Split --serve-args, keeping backslashes in Windows paths."""
    if os.name != "nt":
        return shlex.split(text)
    args = shlex.split(text, posix=False)
    for i, arg in enumerate(args):
        if len(arg) >= 2 and arg[0] == arg[-1] and arg[0] in ("'", '"'):
            args[i] = arg[1:-1]
    return args


def main():
    ap = argparse.ArgumentParser(
        description="T6 benchmark: machine + commit + model + flags + median "
                    "of N runs, one command for everyone.")
    ap.add_argument("--model", required=True,
                    help="model directory or .gguf file")
    ap.add_argument("--engine", default=None,
                    help="bloodengine binary (default: ./bloodengine, then PATH)")
    ap.add_argument("--port", type=int, default=0, help="serve port (0=auto)")
    ap.add_argument("--reps", type=int, default=3, help="runs per test")
    ap.add_argument("--tier", choices=["default", "full"], default="default",
                    help="default: <=8k prompts; full: adds 29k/58k prefill")
    ap.add_argument("--serve-args", default="",
                    help="extra args appended to `bloodengine serve` "
                         "(e.g. '--spec mtp --kv-cache tq4')")
    ap.add_argument("--load-timeout", type=int, default=900,
                    help="seconds to wait for /health (default 900)")
    ap.add_argument("--request-timeout", type=int, default=1800,
                    help="seconds per request (default 1800)")
    ap.add_argument("--power", choices=["auto", "off"], default="auto",
                    help="power/energy telemetry: auto (default) or off")
    ap.add_argument("--gpu-index", default=None,
                    help="GPU index/ID to sample power from (nvidia-smi -i ID, or DRM cardN; default: CUDA_VISIBLE_DEVICES / 0 for NVIDIA, single-card only for DRM)")
    ap.add_argument("--idle-power-s", type=float, default=3.0,
                    help="seconds to measure baseline idle_w before suite (default 3.0, 0 to skip)")
    ap.add_argument("--json", action="store_true",
                    help="print machine-readable JSON instead of a table")
    args = ap.parse_args()

    global MODEL_ID, API_KEY
    MODEL_ID = args.model

    # --- resolve engine binary ---
    engine = args.engine
    if engine is None:
        for cand in (os.path.join(REPO_ROOT, "bloodengine"),
                     shutil.which("bloodengine") or ""):
            if cand and os.path.exists(cand) and os.access(cand, os.X_OK):
                engine = cand
                break
    if not engine:
        log("error: no bloodengine binary found; build with "
            "`blood build bloodengine.cli.main -o ./bloodengine` "
            "or pass --engine")
        return 2

    suite = SUITE_FULL if args.tier == "full" else SUITE_DEFAULT
    max_ctx = "131072" if args.tier == "full" else "32768"
    port = args.port or pick_port()
    # --max-batch 1: the serve default of 16 slots can exhaust memory on
    # small machines; benchmarking is a B=1 workload anyway.
    serve_tail = ["serve", "--model", args.model, "--port", str(port),
                  "--max-context", max_ctx, "--max-batch", "1"]
    if args.serve_args:
        serve_tail += split_serve_args(args.serve_args)
    serve_argv = [engine] + serve_tail

    log_path = os.path.join(tempfile.gettempdir(),
                            "bloodengine-bench-serve.log")
    srv = Server(serve_argv, log_path, args.load_timeout)
    srv.base = "http://127.0.0.1:%d" % port
    API_KEY = serve_api_key(serve_tail)
    shown_tail = redact_api_key(serve_tail)

    mi = machine_info()
    header = {
        "tool": "bloodengine benchmark (T6)",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "machine": mi,
        "repo_commit": git_commit(),
        "binary": shorten(engine),
        "model": shorten(args.model),
        "serve_args": shorten(" ".join(shown_tail[1:])),
        "tier": args.tier,
        "reps": args.reps,
        "timing_basis": "client TTFT/wall; server prefill/decode (null if unavailable)",
        "power_sensor": "disabled" if args.power == "off" else "unavailable",
        "idle_w": None,
    }

    results = []
    errors = 0
    run_nonce = uuid.uuid4().hex[:8]
    power_sensor = None
    try:
        power_sensor, power_sensor_label = detect_power_sensor(args.power, gpu_index=args.gpu_index)
        header["power_sensor"] = power_sensor_label
        log("starting server: %s %s" % (engine, " ".join(shown_tail)))
        srv.start()
        log("server healthy on %s (log: %s)" % (srv.base, log_path))

        if power_sensor is not None and positive_float(args.idle_power_s) is not None:
            log("measuring idle power for %.1fs (%s)..." % (args.idle_power_s, power_sensor_label))
            try:
                header["idle_w"] = power_sensor.measure_idle(args.idle_power_s)
            except Exception:
                header["idle_w"] = None
            log("idle_w: %s W" % fmt(header["idle_w"]))

        # Pre-build base prompts once per test (nonce is added per rep).
        bases = {}
        for name, target, _mt in suite:
            bases[name] = make_prompt(srv.base, target)
            log("prompt %-12s ~%d tokens" % (name, tokenize(srv.base, bases[name])))

        for name, _target, max_tokens in suite:
            phase = "decode" if max_tokens >= 32 else "prefill"
            # One warmup request per test, discarded (AGENTS.md: warmup
            # discarded, >=3 probes, median reported).
            try:
                chat(srv.base,
                     bench_prefix(run_nonce, name, "warm") + bases[name],
                     max_tokens, args.request_timeout)
                log("  %-12s warmup done" % name)
            except Exception as e:
                errors += 1
                log("  %-12s warmup ERROR: %s" % (name, e))
            reps = []
            for rep in range(args.reps):
                prompt = bench_prefix(run_nonce, name, "r%d" % rep) + bases[name]
                try:
                    r = chat(srv.base, prompt, max_tokens,
                             args.request_timeout, power_sensor=power_sensor,
                             power_phase=phase)
                    reps.append(r)
                    log("  %-12s rep%d  pt=%-6d ct=%-4d ttft=%ss wall=%ss "
                        "e2e=%s t/s prefill=%s t/s decode=%s t/s "
                        "pwr(%s)=%sW j/tok=%s t/s/W=%s n=%d [%s; %s]"
                        % (name, rep, r["prompt_tok"], r["compl_tok"],
                           fmt(r["ttft_s"], 3), fmt(r["wall_s"], 3),
                           fmt(r["completion_e2e_tps"]), fmt(r["prefill_tps"]),
                           fmt(r["decode_tps"]), phase, fmt(r["power_w"]),
                           fmt(r["j_per_tok"], 3), fmt(r["tok_s_per_w"], 2),
                           r["power_samples"], r["delivery"],
                           r["server_timing_status"]))
                except Exception as e:
                    errors += 1
                    log("  %-12s rep%d  ERROR: %s" % (name, rep, e))
            show_decode = max_tokens >= 32
            results.append({
                "test": name,
                "reps": len(reps),
                "prompt_tok": median_or_none([r["prompt_tok"] for r in reps]),
                "compl_tok": median_or_none([r["compl_tok"] for r in reps]),
                "ttft_s": median_or_none([r["ttft_s"] for r in reps]),
                "wall_s": median_or_none([r["wall_s"] for r in reps]),
                "completion_e2e_tps": median_or_none([r["completion_e2e_tps"] for r in reps]),
                "stream_span_s": median_or_none([r["stream_span_s"] for r in reps]),
                "content_frames": median_or_none([r["content_frames"] for r in reps]),
                "server_timing_status_counts": {
                    status: sum(r["server_timing_status"] == status for r in reps)
                    for status in sorted({r["server_timing_status"] for r in reps})
                },
                "cached_tok": median_or_none([r["cached_tok"] for r in reps]),
                "buffered_reps": sum(r["delivery"] in ("buffered_looking", "single_frame")
                                     for r in reps),
                "prefill_timing_reps": sum(r["prefill_tps"] is not None for r in reps),
                "decode_timing_reps": sum(r["decode_tps"] is not None for r in reps)
                                      if show_decode else 0,
                "prefill_tps": median_or_none([r["prefill_tps"] for r in reps]),
                "decode_tps": (median_or_none([r["decode_tps"] for r in reps])
                               if show_decode else None),
                "power_phase": phase,
                "power_samples": median_or_none(
                    [r["power_samples"] for r in reps if r["power_w"] is not None]
                    or [r["power_samples"] for r in reps]
                ),
                "power_w": median_or_none([r["power_w"] for r in reps]),
                "energy_j": median_or_none([r["energy_j"] for r in reps]),
                "j_per_tok": median_or_none([r["j_per_tok"] for r in reps]),
                "tok_s_per_w": median_or_none([r["tok_s_per_w"] for r in reps]),
            })
    finally:
        if power_sensor is not None:
            try:
                power_sensor.close()
            except Exception:
                pass
        srv.stop()

    if args.json:
        out(json.dumps({"header": header, "results": results}, indent=2))
    else:
        out("\n" + "=" * 72)
        out("BloodEngine benchmark — T6")
        out("=" * 100)
        for k in ("machine", "repo_commit", "binary", "model",
                  "serve_args", "date_utc", "tier", "reps", "timing_basis",
                  "power_sensor", "idle_w"):
            v = header[k]
            if k == "machine":
                v = ", ".join("%s=%s" % (kk, vv) for kk, vv in sorted(v.items()))
            elif k == "idle_w":
                v = ("%s W" % fmt(v)) if v is not None else "-"
            out("%-14s %s" % (k + ":", v))
        out("-" * 130)
        out("%-13s %4s %7s %8s %8s %9s %10s %10s %7s %7s %7s %5s %5s %5s" %
            ("test", "reps", "prompt", "ttft_s", "wall_s", "e2e_t/s",
             "prefill_t/s", "decode_t/s", "power_w", "J/tok", "t/s/W", "pwr_n", "p/d", "burst"))
        for r in results:
            out("%-13s %4d %7s %8s %8s %9s %10s %10s %7s %7s %7s %5s %5s %5d" %
                (r["test"], r["reps"], fmt(r["prompt_tok"], 0),
                 fmt(r["ttft_s"], 3), fmt(r["wall_s"], 3),
                 fmt(r["completion_e2e_tps"]), fmt(r["prefill_tps"]),
                 fmt(r["decode_tps"]), fmt(r["power_w"]),
                 fmt(r["j_per_tok"], 3), fmt(r["tok_s_per_w"], 2),
                 fmt(r["power_samples"], 0),
                 "%d/%d" % (r["prefill_timing_reps"], r["decode_timing_reps"]),
                 r["buffered_reps"]))
        idle_str = ("%s W" % fmt(header["idle_w"])) if header["idle_w"] is not None else "-"
        out("power_sensor: %s (idle_w=%s); decode_* power/J/tok/t/s/W is post-TTFT, prefill_* is pre-TTFT; pwr_n: power samples."
            % (header["power_sensor"], idle_str))
        out("p/d: reps with server phase timings; burst: single-frame or buffered-looking reps.")
        out("=" * 130)
        if errors:
            log("%d rep(s) errored — see %s" % (errors, log_path))
    return 2 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
