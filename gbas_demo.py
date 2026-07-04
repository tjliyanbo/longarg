from __future__ import annotations

import json
import math
import os
import random
import threading
import time
from array import array
from collections import deque
import argparse
from ctypes import CDLL, POINTER, c_double, c_float, c_int, c_uint32
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import Queue, Empty
from typing import Any, Deque, Dict, List, Optional, Tuple


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _try_set_affinity(core_index: Optional[int]) -> None:
    if core_index is None:
        return
    try:
        if hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, {int(core_index)})
    except Exception:
        return


def _detect_loongarch_simd_flags() -> Dict[str, bool]:
    cpuinfo = "/proc/cpuinfo"
    if not os.path.exists(cpuinfo):
        return {"lsx": False, "lasx": False}
    try:
        data = ""
        with open(cpuinfo, "r", encoding="utf-8", errors="ignore") as f:
            data = f.read().lower()
        return {"lsx": ("lsx" in data), "lasx": ("lasx" in data)}
    except Exception:
        return {"lsx": False, "lasx": False}


class NativeAE:
    def __init__(self, lib: Any, caps: int, path: str) -> None:
        self._lib = lib
        self._caps = caps
        self._path = path
        self._has_feature_api = False
        self._has_if_api = False
        self._has_mode_api = False
        self._has_bench_api = False

        self._lib.gbas_accel_caps.restype = c_int
        self._lib.gbas_ae_reset.argtypes = [c_uint32]
        self._lib.gbas_ae_reset.restype = None
        self._lib.gbas_ae_train_step.argtypes = [POINTER(c_float), c_float]
        self._lib.gbas_ae_train_step.restype = c_float
        self._lib.gbas_ae_score.argtypes = [POINTER(c_float)]
        self._lib.gbas_ae_score.restype = c_float
        try:
            self._lib.gbas_feat_reset.argtypes = [c_int]
            self._lib.gbas_feat_reset.restype = c_int
            self._lib.gbas_feat_push_compute.argtypes = [POINTER(c_float), POINTER(c_float), POINTER(c_float)]
            self._lib.gbas_feat_push_compute.restype = c_int
            self._has_feature_api = True
        except Exception:
            self._has_feature_api = False
        try:
            self._lib.gbas_if_reset.argtypes = []
            self._lib.gbas_if_reset.restype = None
            self._lib.gbas_if_load_forest.argtypes = [
                c_int,
                c_int,
                c_int,
                c_float,
                POINTER(c_int),
                POINTER(c_int),
                POINTER(c_float),
                POINTER(c_int),
                POINTER(c_int),
                POINTER(c_int),
            ]
            self._lib.gbas_if_load_forest.restype = c_int
            self._lib.gbas_if_score_batch.argtypes = [POINTER(c_float), c_int, c_int, POINTER(c_float)]
            self._lib.gbas_if_score_batch.restype = c_int
            self._has_if_api = True
        except Exception:
            self._has_if_api = False
        try:
            self._lib.gbas_set_mode.argtypes = [c_int]
            self._lib.gbas_set_mode.restype = None
            self._lib.gbas_get_mode.argtypes = []
            self._lib.gbas_get_mode.restype = c_int
            self._has_mode_api = True
        except Exception:
            self._has_mode_api = False
        try:
            self._lib.gbas_bench.argtypes = [c_int, c_int, c_int, c_int, POINTER(c_double)]
            self._lib.gbas_bench.restype = c_int
            self._has_bench_api = True
        except Exception:
            self._has_bench_api = False

    @property
    def backend_name(self) -> str:
        return "native_lsx" if (self._caps & 1) else "native"

    @property
    def caps(self) -> int:
        return self._caps

    @property
    def path(self) -> str:
        return self._path

    @property
    def has_feature_api(self) -> bool:
        return self._has_feature_api

    @property
    def has_if_api(self) -> bool:
        return self._has_if_api

    @property
    def has_mode_api(self) -> bool:
        return self._has_mode_api

    @property
    def has_bench_api(self) -> bool:
        return self._has_bench_api

    def reset(self, seed: int = 20260629) -> None:
        self._lib.gbas_ae_reset(c_uint32(seed))
        if self._has_if_api:
            self._lib.gbas_if_reset()

    def set_mode(self, mode: int) -> None:
        if self._has_mode_api:
            self._lib.gbas_set_mode(int(mode))

    def get_mode(self) -> Optional[int]:
        if not self._has_mode_api:
            return None
        return int(self._lib.gbas_get_mode())

    def reset_features(self, window_size: int) -> bool:
        if not self._has_feature_api:
            return False
        return bool(self._lib.gbas_feat_reset(int(window_size)))

    def train_step(self, feats: List[float], lr: float) -> float:
        buf = array("f", feats)
        ptr = (c_float * len(buf)).from_buffer(buf)
        return float(self._lib.gbas_ae_train_step(ptr, c_float(lr)))

    def score(self, feats: List[float]) -> float:
        buf = array("f", feats)
        ptr = (c_float * len(buf)).from_buffer(buf)
        return float(self._lib.gbas_ae_score(ptr))

    def push_compute_features(self, p: "TelemetryPoint") -> Optional[Tuple[List[float], Dict[str, float]]]:
        if not self._has_feature_api:
            return None
        raw = array(
            "f",
            [
                float(p.cn0_dbhz),
                float(p.vswr),
                float(p.tx_power_w),
                float(p.cabinet_temp_c),
                float(p.rx_temp_c),
                float(p.supply_v),
                float(p.timeslot_ok),
                float(p.channel_ok),
            ],
        )
        feats = array("f", [0.0] * 13)
        devi = array("f", [0.0] * 6)
        raw_ptr = (c_float * len(raw)).from_buffer(raw)
        feat_ptr = (c_float * len(feats)).from_buffer(feats)
        devi_ptr = (c_float * len(devi)).from_buffer(devi)
        ready = int(self._lib.gbas_feat_push_compute(raw_ptr, feat_ptr, devi_ptr))
        if ready == 0:
            return None
        devi_map = {
            "C/N0": float(devi[0]),
            "VSWR": float(devi[1]),
            "TX_PWR": float(devi[2]),
            "CAB_TEMP": float(devi[3]),
            "RX_TEMP": float(devi[4]),
            "SUPPLY_V": float(devi[5]),
        }
        return list(feats), devi_map

    def load_iforest(self, export: Dict[str, Any]) -> bool:
        if not self._has_if_api:
            return False
        roots = array("i", export["roots"])
        feature = array("i", export["feature"])
        split = array("f", export["split"])
        left = array("i", export["left"])
        right = array("i", export["right"])
        size = array("i", export["size"])
        roots_ptr = (c_int * len(roots)).from_buffer(roots)
        feature_ptr = (c_int * len(feature)).from_buffer(feature)
        split_ptr = (c_float * len(split)).from_buffer(split)
        left_ptr = (c_int * len(left)).from_buffer(left)
        right_ptr = (c_int * len(right)).from_buffer(right)
        size_ptr = (c_int * len(size)).from_buffer(size)
        ok = int(
            self._lib.gbas_if_load_forest(
                int(export["tree_count"]),
                int(export["node_count"]),
                int(export["feature_dim"]),
                c_float(float(export["c_norm"])),
                roots_ptr,
                feature_ptr,
                split_ptr,
                left_ptr,
                right_ptr,
                size_ptr,
            )
        )
        return bool(ok)

    def score_if_batch(self, batch_feats: List[List[float]]) -> Optional[List[float]]:
        if not self._has_if_api or not batch_feats:
            return None
        feat_dim = len(batch_feats[0])
        flat = array("f", [v for row in batch_feats for v in row])
        out = array("f", [0.0] * len(batch_feats))
        flat_ptr = (c_float * len(flat)).from_buffer(flat)
        out_ptr = (c_float * len(out)).from_buffer(out)
        ok = int(self._lib.gbas_if_score_batch(flat_ptr, len(batch_feats), feat_dim, out_ptr))
        if ok == 0:
            return None
        return [float(v) for v in out]

    def bench(self, loops: int, window_size: int, if_batch: int, mode: int) -> Optional[Dict[str, float]]:
        if not self._has_bench_api:
            return None
        out = (c_double * 5)()
        ok = int(self._lib.gbas_bench(int(loops), int(mode), int(window_size), int(if_batch), out))
        if ok == 0:
            return None
        return {
            "feature_us/sample": float(out[0]),
            "ae_score_us/sample": float(out[1]),
            "ae_train_us/sample": float(out[2]),
            "if_us/sample": float(out[3]),
            "total_us/sample": float(out[4]),
        }

    @staticmethod
    def try_load() -> Optional["NativeAE"]:
        if os.environ.get("GBAS_DISABLE_NATIVE", "").strip() == "1":
            return None
        base = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            os.path.join(base, "libgbas_accel.so"),
            os.path.join(base, "libgbas_accel.dylib"),
            os.path.join(base, "libgbas_accel.dll"),
            os.path.join(base, "gbas_accel.dll"),
        ]
        for p in candidates:
            try:
                if not os.path.exists(p):
                    continue
                lib = CDLL(p)
                lib.gbas_accel_caps.restype = c_int
                caps = int(lib.gbas_accel_caps())
                inst = NativeAE(lib, caps=caps, path=p)
                inst.reset()
                if os.environ.get("GBAS_FORCE_SCALAR", "").strip() == "1":
                    inst.set_mode(1)
                return inst
            except Exception:
                continue
        return None


def _bench(name: str, fn: Any, loops: int) -> Tuple[str, float]:
    t0 = time.perf_counter_ns()
    fn()
    t1 = time.perf_counter_ns()
    dt_ns = t1 - t0
    return name, (dt_ns / max(1, loops)) / 1000.0


def run_benchmark(loops: int, window_size: int) -> None:
    rng = random.Random(123)
    sample_tp = TelemetryPoint(
        ts_ms=0,
        cn0_dbhz=46.0,
        multipath_m=0.2,
        phase_noise=0.02,
        vswr=1.2,
        rx_temp_c=44.0,
        tx_freq_ppm=0.0,
        tx_power_w=18.0,
        timeslot_ok=1.0,
        channel_ok=1.0,
        cabinet_temp_c=32.0,
        humidity_rh=45.0,
        supply_v=24.0,
    )

    native = NativeAE.try_load()

    def gen_tp() -> TelemetryPoint:
        return TelemetryPoint(
            ts_ms=0,
            cn0_dbhz=46.0 + rng.gauss(0, 0.6),
            multipath_m=0.2 + abs(rng.gauss(0, 0.06)),
            phase_noise=0.02 + abs(rng.gauss(0, 0.006)),
            vswr=1.2 + abs(rng.gauss(0, 0.05)),
            rx_temp_c=44.0 + rng.gauss(0, 0.8),
            tx_freq_ppm=rng.gauss(0.0, 0.15),
            tx_power_w=18.0 + rng.gauss(0, 0.3),
            timeslot_ok=1.0,
            channel_ok=1.0,
            cabinet_temp_c=32.0 + rng.gauss(0, 0.7),
            humidity_rh=45.0 + rng.gauss(0, 2.0),
            supply_v=24.0 + rng.gauss(0, 0.08),
        )

    print("=== GBAS Benchmark ===")
    if native is None:
        print("native: unavailable (set GBAS_DISABLE_NATIVE=0 and place libgbas_accel.so next to gbas_demo.py)")
    else:
        print(f"native: {native.backend_name} caps={native.caps} mode={native.get_mode()} path={native.path}")

    fe_py = FeatureEngineer(window_size=window_size)
    for _ in range(window_size + 1):
        fe_py.push(sample_tp)
    feats0, _ = fe_py.compute_features(sample_tp)

    def bench_python_pipeline() -> None:
        fe = FeatureEngineer(window_size=window_size)
        for _ in range(window_size + 1):
            fe.push(sample_tp)
        ae = AutoEncoder(random.Random(20260629), input_dim=13, hidden1=128, hidden2=64, bottleneck=32)
        X: List[List[float]] = []
        ifm = IsolationForest(random.Random(20260629), n_trees=100, sample_size=64)
        for _ in range(200):
            tp = gen_tp()
            fe.push(tp)
            if fe.ready():
                feats, _ = fe.compute_features(tp)
                ae.train_step(feats, lr=0.010)
                X.append(feats)
        ifm.fit(X)
        for _ in range(loops):
            tp = gen_tp()
            fe.push(tp)
            feats, _ = fe.compute_features(tp)
            _ = ifm.score(feats)
            _ = ae.score(feats)

    print("")
    n1, us1 = _bench("python_only_us/sample", bench_python_pipeline, loops)
    print(f"{n1}: {us1:.2f}")

    if native is None:
        return

    if native.has_bench_api:
        print("")
        r_auto = native.bench(loops=loops, window_size=window_size, if_batch=16, mode=0)
        r_scalar = native.bench(loops=loops, window_size=window_size, if_batch=16, mode=1)
        if r_auto is not None:
            print("native_core_auto:")
            print(f"  feature_us/sample: {r_auto['feature_us/sample']:.2f}")
            print(f"  ae_score_us/sample: {r_auto['ae_score_us/sample']:.2f}")
            print(f"  ae_train_us/sample: {r_auto['ae_train_us/sample']:.2f}")
            print(f"  if_us/sample: {r_auto['if_us/sample']:.2f}")
            print(f"  total_us/sample: {r_auto['total_us/sample']:.2f}")
        if r_scalar is not None:
            print("native_core_force_scalar:")
            print(f"  feature_us/sample: {r_scalar['feature_us/sample']:.2f}")
            print(f"  ae_score_us/sample: {r_scalar['ae_score_us/sample']:.2f}")
            print(f"  ae_train_us/sample: {r_scalar['ae_train_us/sample']:.2f}")
            print(f"  if_us/sample: {r_scalar['if_us/sample']:.2f}")
            print(f"  total_us/sample: {r_scalar['total_us/sample']:.2f}")
        if r_auto is not None and r_scalar is not None and r_auto["total_us/sample"] > 0:
            print(f"speedup(native_core_auto vs core_scalar): {r_scalar['total_us/sample']/r_auto['total_us/sample']:.2f}x")

    def bench_native_pipeline(mode: int) -> None:
        native.set_mode(mode)
        if native.has_feature_api:
            native.reset_features(window_size)
            for _ in range(window_size + 1):
                native.push_compute_features(sample_tp)
        for _ in range(200):
            tp = gen_tp()
            fv = native.push_compute_features(tp)
            if fv is not None:
                feats, _ = fv
                native.train_step(feats, lr=0.010)

        ifm = IsolationForest(random.Random(20260629), n_trees=100, sample_size=64)
        X: List[List[float]] = []
        for _ in range(200):
            tp = gen_tp()
            fv = native.push_compute_features(tp) if native.has_feature_api else None
            if fv is None:
                fe_py.push(tp)
                feats, _ = fe_py.compute_features(tp)
            else:
                feats, _ = fv
            X.append(feats)
        ifm.fit(X)
        export = ifm.export_native()
        if export is not None and native.has_if_api:
            native.load_iforest(export)

        for _ in range(loops):
            tp = gen_tp()
            fv = native.push_compute_features(tp) if native.has_feature_api else None
            feats = feats0 if fv is None else fv[0]
            if native.has_if_api and export is not None:
                _ = native.score_if_batch([feats])
            _ = native.score(feats)

    print("")
    n2, us2 = _bench("native_auto_us/sample", lambda: bench_native_pipeline(0), loops)
    print(f"{n2}: {us2:.2f}")
    n3, us3 = _bench("native_force_scalar_us/sample", lambda: bench_native_pipeline(1), loops)
    print(f"{n3}: {us3:.2f}")
    if us2 > 0:
        print(f"speedup(native_auto vs native_scalar): {us3/us2:.2f}x")


@dataclass
class DemoConfig:
    sample_hz: float = 1.0
    window_seconds: int = 60
    warmup_seconds: int = 90
    max_history_points: int = 900
    fusion_w_if: float = 0.4
    fusion_w_ae: float = 0.6
    level_thresholds: Tuple[float, float, float] = (0.40, 0.60, 0.80)
    cpu_affinity_acq: Optional[int] = None
    cpu_affinity_feat: Optional[int] = None
    cpu_affinity_infer: Optional[int] = None


@dataclass
class FaultToggles:
    cn0_drop: bool = False
    vswr_rise: bool = False
    tx_power_drop: bool = False
    cabinet_overheat: bool = False
    voltage_noise: bool = False
    gradual_fault: bool = False


@dataclass
class TelemetryPoint:
    ts_ms: int
    cn0_dbhz: float
    multipath_m: float
    phase_noise: float
    vswr: float
    rx_temp_c: float
    tx_freq_ppm: float
    tx_power_w: float
    timeslot_ok: float
    channel_ok: float
    cabinet_temp_c: float
    humidity_rh: float
    supply_v: float


class RingBuffer:
    def __init__(self, capacity: int) -> None:
        self._buf: Deque[Any] = deque(maxlen=capacity)
        self._lock = threading.Lock()

    def push(self, item: Any) -> None:
        with self._lock:
            self._buf.append(item)

    def pop_latest(self) -> Optional[Any]:
        with self._lock:
            if not self._buf:
                return None
            return self._buf.pop()

    def snapshot(self) -> List[Any]:
        with self._lock:
            return list(self._buf)


class Simulator:
    def __init__(self, rng: random.Random, faults: FaultToggles) -> None:
        self._rng = rng
        self._faults = faults
        self._t = 0
        self._gradual = 0.0

    def next_point(self) -> TelemetryPoint:
        self._t += 1
        if self._faults.gradual_fault:
            self._gradual = min(1.0, self._gradual + 0.002)
        else:
            self._gradual = max(0.0, self._gradual - 0.010)

        ts_ms = _now_ms()
        base_cn0 = 46.0 + self._rng.gauss(0, 0.6)
        base_multipath = 0.20 + abs(self._rng.gauss(0, 0.06))
        base_phase_noise = 0.020 + abs(self._rng.gauss(0, 0.006))
        base_vswr = 1.20 + abs(self._rng.gauss(0, 0.05))
        base_rx_temp = 44.0 + self._rng.gauss(0, 0.8)
        base_tx_freq_ppm = self._rng.gauss(0.0, 0.15)
        base_tx_power = 18.0 + self._rng.gauss(0, 0.3)
        base_timeslot_ok = 1.0 if self._rng.random() > 0.01 else 0.0
        base_channel_ok = 1.0 if self._rng.random() > 0.015 else 0.0
        base_cab_temp = 32.0 + self._rng.gauss(0, 0.7)
        base_humidity = 45.0 + self._rng.gauss(0, 2.0)
        base_supply_v = 24.0 + self._rng.gauss(0, 0.08)

        if self._faults.cn0_drop:
            base_cn0 -= 6.0 + self._rng.random() * 2.0
        if self._faults.vswr_rise:
            base_vswr += 0.60 + self._rng.random() * 0.30
        if self._faults.tx_power_drop:
            base_tx_power -= 4.0 + self._rng.random() * 1.5
            base_tx_freq_ppm += self._rng.gauss(0.0, 0.4)
        if self._faults.cabinet_overheat:
            base_cab_temp += 10.0 + self._rng.random() * 3.0
            base_rx_temp += 6.0 + self._rng.random() * 2.0
        if self._faults.voltage_noise:
            base_supply_v += self._rng.gauss(0, 0.6)
        if self._gradual > 0:
            base_vswr += 0.45 * self._gradual
            base_cab_temp += 5.0 * self._gradual
            base_cn0 -= 3.5 * self._gradual

        return TelemetryPoint(
            ts_ms=ts_ms,
            cn0_dbhz=float(base_cn0),
            multipath_m=float(base_multipath),
            phase_noise=float(base_phase_noise),
            vswr=float(base_vswr),
            rx_temp_c=float(base_rx_temp),
            tx_freq_ppm=float(base_tx_freq_ppm),
            tx_power_w=float(base_tx_power),
            timeslot_ok=float(base_timeslot_ok),
            channel_ok=float(base_channel_ok),
            cabinet_temp_c=float(base_cab_temp),
            humidity_rh=float(base_humidity),
            supply_v=float(base_supply_v),
        )


class SlidingWindow:
    def __init__(self, size: int) -> None:
        self._size = size
        self._buf: Deque[float] = deque(maxlen=size)
        self._sum = 0.0
        self._sum2 = 0.0

    def push(self, x: float) -> None:
        if len(self._buf) == self._size:
            old = self._buf[0]
            self._sum -= old
            self._sum2 -= old * old
        self._buf.append(x)
        self._sum += x
        self._sum2 += x * x

    def ready(self) -> bool:
        return len(self._buf) >= self._size

    def mean_var(self) -> Tuple[float, float]:
        n = len(self._buf)
        if n == 0:
            return 0.0, 0.0
        mean = self._sum / n
        var = max(0.0, (self._sum2 / n) - (mean * mean))
        return mean, var


class FeatureEngineer:
    def __init__(self, window_size: int) -> None:
        self._window_size = window_size
        self._windows: Dict[str, SlidingWindow] = {
            "cn0": SlidingWindow(window_size),
            "vswr": SlidingWindow(window_size),
            "txp": SlidingWindow(window_size),
            "cab": SlidingWindow(window_size),
            "rxt": SlidingWindow(window_size),
            "v": SlidingWindow(window_size),
        }

    def push(self, p: TelemetryPoint) -> None:
        self._windows["cn0"].push(p.cn0_dbhz)
        self._windows["vswr"].push(p.vswr)
        self._windows["txp"].push(p.tx_power_w)
        self._windows["cab"].push(p.cabinet_temp_c)
        self._windows["rxt"].push(p.rx_temp_c)
        self._windows["v"].push(p.supply_v)

    def ready(self) -> bool:
        return all(w.ready() for w in self._windows.values())

    def compute_features(self, p: TelemetryPoint) -> Tuple[List[float], Dict[str, float]]:
        stats: Dict[str, float] = {}
        for k, w in self._windows.items():
            mu, var = w.mean_var()
            stats[f"{k}_mu"] = mu
            stats[f"{k}_var"] = var
        eps = 1e-9

        def z(name: str, x: float) -> float:
            mu = stats[f"{name}_mu"]
            var = stats[f"{name}_var"]
            sigma = math.sqrt(max(var, eps))
            return (x - mu) / sigma

        z_cn0 = z("cn0", p.cn0_dbhz)
        z_vswr = z("vswr", p.vswr)
        z_txp = z("txp", p.tx_power_w)
        z_cab = z("cab", p.cabinet_temp_c)
        z_rxt = z("rxt", p.rx_temp_c)
        z_v = z("v", p.supply_v)

        features = [
            z_cn0,
            z_vswr,
            z_txp,
            z_cab,
            z_rxt,
            z_v,
            z_cab * z_cn0,
            z_cab * z_txp,
            z_cn0 * z_vswr,
            z_vswr * z_txp,
            z_cab * z_rxt,
            p.timeslot_ok,
            p.channel_ok,
        ]

        devi = {
            "C/N0": abs(z_cn0),
            "VSWR": abs(z_vswr),
            "TX_PWR": abs(z_txp),
            "CAB_TEMP": abs(z_cab),
            "RX_TEMP": abs(z_rxt),
            "SUPPLY_V": abs(z_v),
        }
        return features, devi


def _c_factor(n: int) -> float:
    if n <= 1:
        return 0.0
    return 2.0 * (math.log(n - 1) + 0.5772156649) - (2.0 * (n - 1) / n)


@dataclass
class _IFNode:
    feature: int = -1
    split: float = 0.0
    left: Optional["_IFNode"] = None
    right: Optional["_IFNode"] = None
    size: int = 0

    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


class IsolationForest:
    def __init__(self, rng: random.Random, n_trees: int = 100, sample_size: int = 64) -> None:
        self._rng = rng
        self._n_trees = n_trees
        self._sample_size = sample_size
        self._trees: List[_IFNode] = []
        self._c = _c_factor(sample_size)
        self._dim = 0

    def fit(self, X: List[List[float]]) -> None:
        if not X:
            self._trees = []
            return
        dim = len(X[0])
        self._dim = dim
        self._trees = []
        max_depth = int(math.ceil(math.log2(self._sample_size)))
        for _ in range(self._n_trees):
            sample = [X[self._rng.randrange(0, len(X))] for _ in range(min(self._sample_size, len(X)))]
            self._trees.append(self._build_tree(sample, dim=dim, depth=0, max_depth=max_depth))

    def _build_tree(self, X: List[List[float]], dim: int, depth: int, max_depth: int) -> _IFNode:
        node = _IFNode(size=len(X))
        if depth >= max_depth or len(X) <= 1:
            return node
        feat = self._rng.randrange(0, dim)
        values = [x[feat] for x in X]
        lo = min(values)
        hi = max(values)
        if lo == hi:
            return node
        split = lo + (hi - lo) * self._rng.random()
        left = [x for x in X if x[feat] < split]
        right = [x for x in X if x[feat] >= split]
        if not left or not right:
            return node
        node.feature = feat
        node.split = split
        node.left = self._build_tree(left, dim, depth + 1, max_depth)
        node.right = self._build_tree(right, dim, depth + 1, max_depth)
        return node

    def _path_length(self, x: List[float], node: _IFNode, depth: int) -> float:
        if node.is_leaf() or node.feature < 0:
            if node.size <= 1:
                return float(depth)
            return float(depth) + _c_factor(node.size)
        if x[node.feature] < node.split and node.left is not None:
            return self._path_length(x, node.left, depth + 1)
        if node.right is not None:
            return self._path_length(x, node.right, depth + 1)
        return float(depth)

    def score(self, x: List[float]) -> float:
        if not self._trees or self._c <= 0:
            return 0.0
        h = 0.0
        for t in self._trees:
            h += self._path_length(x, t, 0)
        eh = h / len(self._trees)
        s = 2.0 ** (-eh / self._c)
        return float(_clamp(s, 0.0, 1.0))

    def export_native(self) -> Optional[Dict[str, Any]]:
        if not self._trees or self._dim <= 0:
            return None

        roots: List[int] = []
        feature: List[int] = []
        split: List[float] = []
        left: List[int] = []
        right: List[int] = []
        size: List[int] = []

        def walk(node: _IFNode) -> int:
            idx = len(feature)
            feature.append(node.feature)
            split.append(float(node.split))
            left.append(-1)
            right.append(-1)
            size.append(int(node.size))
            if node.left is not None:
                left[idx] = walk(node.left)
            if node.right is not None:
                right[idx] = walk(node.right)
            return idx

        for tree in self._trees:
            roots.append(walk(tree))

        return {
            "tree_count": len(roots),
            "node_count": len(feature),
            "feature_dim": self._dim,
            "c_norm": self._c,
            "roots": roots,
            "feature": feature,
            "split": split,
            "left": left,
            "right": right,
            "size": size,
        }


class AutoEncoder:
    def __init__(self, rng: random.Random, input_dim: int, hidden1: int = 128, hidden2: int = 64, bottleneck: int = 32) -> None:
        self._rng = rng
        self._in = input_dim
        self._h1 = hidden1
        self._h2 = hidden2
        self._b = bottleneck
        
        self._w1 = self._rand_matrix(hidden1, input_dim)
        self._b1 = [0.0] * hidden1
        self._w2 = self._rand_matrix(hidden2, hidden1)
        self._b2 = [0.0] * hidden2
        self._w3 = self._rand_matrix(bottleneck, hidden2)
        self._b3 = [0.0] * bottleneck
        
        self._w4 = self._rand_matrix(hidden2, bottleneck)
        self._b4 = [0.0] * hidden2
        self._w5 = self._rand_matrix(hidden1, hidden2)
        self._b5 = [0.0] * hidden1
        self._w6 = self._rand_matrix(input_dim, hidden1)
        self._b6 = [0.0] * input_dim

        self._mse_mu = 0.0
        self._mse_var = 1.0
        self._mse_n = 0

    def _rand_matrix(self, r: int, c: int) -> List[List[float]]:
        scale = 1.0 / math.sqrt(max(1, c))
        return [[self._rng.uniform(-scale, scale) for _ in range(c)] for _ in range(r)]

    @staticmethod
    def _relu(v: List[float]) -> List[float]:
        return [x if x > 0.0 else 0.0 for x in v]

    @staticmethod
    def _relu_grad(v: List[float]) -> List[float]:
        return [1.0 if x > 0.0 else 0.0 for x in v]

    @staticmethod
    def _matvec(W: List[List[float]], x: List[float], b: List[float]) -> List[float]:
        out = []
        for i, row in enumerate(W):
            s = b[i]
            for j, w in enumerate(row):
                s += w * x[j]
            out.append(s)
        return out

    @staticmethod
    def _tmatvec(W: List[List[float]], x: List[float]) -> List[float]:
        if not W:
            return []
        r = len(W)
        c = len(W[0])
        out = [0.0] * c
        for i in range(r):
            xi = x[i]
            row = W[i]
            for j in range(c):
                out[j] += row[j] * xi
        return out

    def forward(self, x: List[float]) -> Tuple[List[float], Dict[str, List[float]]]:
        z1 = self._matvec(self._w1, x, self._b1)
        a1 = self._relu(z1)
        z2 = self._matvec(self._w2, a1, self._b2)
        a2 = self._relu(z2)
        z3 = self._matvec(self._w3, a2, self._b3)
        a3 = self._relu(z3)
        z4 = self._matvec(self._w4, a3, self._b4)
        a4 = self._relu(z4)
        z5 = self._matvec(self._w5, a4, self._b5)
        a5 = self._relu(z5)
        y = self._matvec(self._w6, a5, self._b6)
        cache = {
            "x": x, 
            "z1": z1, "a1": a1, 
            "z2": z2, "a2": a2, 
            "z3": z3, "a3": a3,
            "z4": z4, "a4": a4,
            "z5": z5, "a5": a5,
            "y": y
        }
        return y, cache

    @staticmethod
    def _mse(x: List[float], y: List[float]) -> float:
        s = 0.0
        for a, b in zip(x, y):
            d = a - b
            s += d * d
        return s / max(1, len(x))

    def _update_mse_stats(self, mse: float) -> None:
        self._mse_n += 1
        if self._mse_n == 1:
            self._mse_mu = mse
            self._mse_var = 1e-6
            return
        delta = mse - self._mse_mu
        self._mse_mu += delta / self._mse_n
        delta2 = mse - self._mse_mu
        self._mse_var += delta * delta2

    def train_step(self, x: List[float], lr: float = 0.01) -> float:
        y, c = self.forward(x)
        mse = self._mse(x, y)
        self._update_mse_stats(mse)

        dy = [(c["y"][i] - x[i]) * (2.0 / max(1, len(x))) for i in range(len(x))]
        da5 = self._tmatvec(self._w6, dy)
        dz5 = [da5[i] * g for i, g in enumerate(self._relu_grad(c["z5"]))]
        da4 = self._tmatvec(self._w5, dz5)
        dz4 = [da4[i] * g for i, g in enumerate(self._relu_grad(c["z4"]))]
        da3 = self._tmatvec(self._w4, dz4)
        dz3 = [da3[i] * g for i, g in enumerate(self._relu_grad(c["z3"]))]
        da2 = self._tmatvec(self._w3, dz3)
        dz2 = [da2[i] * g for i, g in enumerate(self._relu_grad(c["z2"]))]
        da1 = self._tmatvec(self._w2, dz2)
        dz1 = [da1[i] * g for i, g in enumerate(self._relu_grad(c["z1"]))]

        def sgd_update(W: List[List[float]], b: List[float], grad_out: List[float], inp: List[float]) -> None:
            for i in range(len(W)):
                gi = grad_out[i]
                b[i] -= lr * gi
                row = W[i]
                for j in range(len(row)):
                    row[j] -= lr * gi * inp[j]

        sgd_update(self._w6, self._b6, dy, c["a5"])
        sgd_update(self._w5, self._b5, dz5, c["a4"])
        sgd_update(self._w4, self._b4, dz4, c["a3"])
        sgd_update(self._w3, self._b3, dz3, c["a2"])
        sgd_update(self._w2, self._b2, dz2, c["a1"])
        sgd_update(self._w1, self._b1, dz1, c["x"])
        return mse

    def score(self, x: List[float]) -> float:
        y, _ = self.forward(x)
        mse = self._mse(x, y)
        if self._mse_n < 5:
            return 0.0
        var = max(1e-9, self._mse_var / max(1, self._mse_n - 1))
        sigma = math.sqrt(var)
        z = (mse - self._mse_mu) / sigma
        return float(_clamp(_sigmoid((z - 1.0) * 1.3), 0.0, 1.0))


def _alert_level(score: float, thresholds: Tuple[float, float, float]) -> str:
    t1, t2, t3 = thresholds
    if score < t1:
        return "正常"
    if score < t2:
        return "黄"
    if score < t3:
        return "橙"
    return "红"


def _suggestions(level: str) -> List[str]:
    if level == "正常":
        return ["系统状态正常，持续监测。"]
    if level == "黄":
        return ["建议核查近期环境变化（温湿度/供电），观察趋势。"]
    if level == "橙":
        return ["建议检查天线馈线与驻波比、发射功率与散热，准备现场维护。"]
    return ["建议立即介入处置：核查关键链路与供电散热，必要时降级/切换备份。"]


@dataclass
class EngineState:
    status: str = "warming_up"
    last_ts_ms: int = 0
    telemetry: Optional[TelemetryPoint] = None
    fusion_score: float = 0.0
    score_if: float = 0.0
    score_ae: float = 0.0
    level: str = "正常"
    top_deviations: List[Tuple[str, float]] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    history: Deque[Dict[str, Any]] = field(default_factory=deque)


class DemoEngine:
    def __init__(self, config: DemoConfig) -> None:
        self._config = config
        self._faults = FaultToggles()
        self._rng = random.Random(20260629)
        self._sim = Simulator(self._rng, self._faults)
        self._native_ae = NativeAE.try_load()
        self._simd_flags = _detect_loongarch_simd_flags()
        self._window_size = max(5, int(config.window_seconds * config.sample_hz))

        self._raw_rb = RingBuffer(capacity=2048)
        self._q_feat: "Queue[Tuple[TelemetryPoint, List[float], Dict[str, float]]]" = Queue(maxsize=256)
        self._q_infer: "Queue[Tuple[TelemetryPoint, List[float], Dict[str, float]]]" = Queue(maxsize=256)

        self._feat = FeatureEngineer(window_size=self._window_size)
        self._if = IsolationForest(self._rng, n_trees=100, sample_size=64)
        self._ae: Optional[AutoEncoder] = None
        self._train_X: List[List[float]] = []
        self._warmup_start = time.time()
        self._native_if_loaded = False
        self._infer_batch_size = 8

        self._state = EngineState()
        self._lock = threading.Lock()
        self._stop = threading.Event()

        self._th_acq = threading.Thread(target=self._loop_acquire, name="acq", daemon=True)
        self._th_feat = threading.Thread(target=self._loop_feature, name="feat", daemon=True)
        self._th_inf = threading.Thread(target=self._loop_infer, name="infer", daemon=True)

        if self._native_ae is not None and self._native_ae.has_feature_api:
            self._native_ae.reset_features(self._window_size)

    def start(self) -> None:
        self._stop.clear()
        self._th_acq.start()
        self._th_feat.start()
        self._th_inf.start()

    def stop(self) -> None:
        self._stop.set()

    def set_fault(self, name: str, enabled: bool) -> None:
        if hasattr(self._faults, name):
            setattr(self._faults, name, bool(enabled))

    def reset_models(self) -> None:
        with self._lock:
            self._feat = FeatureEngineer(window_size=self._window_size)
            self._if = IsolationForest(self._rng, n_trees=100, sample_size=64)
            self._ae = None
            self._train_X = []
            self._warmup_start = time.time()
            self._native_if_loaded = False
            self._state = EngineState(status="warming_up")
            if self._native_ae is not None:
                self._native_ae.reset()
                if self._native_ae.has_feature_api:
                    self._native_ae.reset_features(self._window_size)

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            t = self._state.telemetry
            payload = {
                "status": self._state.status,
                "ts_ms": self._state.last_ts_ms,
                "backend": "python" if self._native_ae is None else self._native_ae.backend_name,
                "backend_detail": {
                    "caps": None if self._native_ae is None else self._native_ae.caps,
                    "lib_path": None if self._native_ae is None else self._native_ae.path,
                    "cpu_flags": self._simd_flags,
                    "feature_backend": (
                        "native"
                        if (self._native_ae is not None and self._native_ae.has_feature_api)
                        else "python"
                    ),
                    "if_backend": (
                        "native_batch"
                        if (self._native_ae is not None and self._native_ae.has_if_api and self._native_if_loaded)
                        else "python"
                    ),
                },
                "scores": {
                    "fusion": self._state.fusion_score,
                    "if": self._state.score_if,
                    "ae": self._state.score_ae,
                },
                "level": self._state.level,
                "top_deviations": self._state.top_deviations,
                "suggestions": self._state.suggestions,
                "faults": self._faults.__dict__.copy(),
                "telemetry": None if t is None else t.__dict__.copy(),
                "history": list(self._state.history),
            }
            return payload

    def _loop_acquire(self) -> None:
        _try_set_affinity(self._config.cpu_affinity_acq)
        period = 1.0 / max(0.1, self._config.sample_hz)
        while not self._stop.is_set():
            p = self._sim.next_point()
            self._raw_rb.push(p)
            try:
                self._q_feat.put(p, timeout=0.05)
            except Exception:
                pass
            time.sleep(period)

    def _loop_feature(self) -> None:
        _try_set_affinity(self._config.cpu_affinity_feat)
        while not self._stop.is_set():
            try:
                p = self._q_feat.get(timeout=0.2)
            except Empty:
                continue
            native_features = None
            if self._native_ae is not None and self._native_ae.has_feature_api:
                native_features = self._native_ae.push_compute_features(p)
            if native_features is not None:
                feats, devi = native_features
            else:
                self._feat.push(p)
                if not self._feat.ready():
                    continue
                feats, devi = self._feat.compute_features(p)
            try:
                self._q_infer.put((p, feats, devi), timeout=0.05)
            except Exception:
                pass

    def _loop_infer(self) -> None:
        _try_set_affinity(self._config.cpu_affinity_infer)
        while not self._stop.is_set():
            try:
                batch: List[Tuple[TelemetryPoint, List[float], Dict[str, float]]] = [self._q_infer.get(timeout=0.2)]
            except Empty:
                continue
            for _ in range(self._infer_batch_size - 1):
                try:
                    batch.append(self._q_infer.get_nowait())
                except Empty:
                    break

            warmup_elapsed = time.time() - self._warmup_start
            native_ae_ok = self._native_ae is not None and len(batch[0][1]) == 13

            if warmup_elapsed < self._config.warmup_seconds:
                status = "warming_up"
                for p, feats, devi in batch:
                    self._train_X.append(feats)
                    if native_ae_ok:
                        self._native_ae.train_step(feats, lr=0.010)
                    else:
                        if self._ae is None:
                            self._ae = AutoEncoder(self._rng, input_dim=len(feats), hidden1=128, hidden2=64, bottleneck=32)
                        self._ae.train_step(feats, lr=0.010)
                    score_if = 0.0
                    score_ae = 0.0
                    fusion = 0.0
                    level = _alert_level(fusion, self._config.level_thresholds)
                    top = sorted(devi.items(), key=lambda kv: kv[1], reverse=True)[:3]
                    sugg = _suggestions(level)
                    event = {
                        "ts_ms": p.ts_ms,
                        "fusion": fusion,
                        "if": score_if,
                        "ae": score_ae,
                        "level": level,
                        "cn0": p.cn0_dbhz,
                        "vswr": p.vswr,
                        "txp": p.tx_power_w,
                        "cab": p.cabinet_temp_c,
                        "v": p.supply_v,
                    }
                    with self._lock:
                        self._state.status = status
                        self._state.last_ts_ms = p.ts_ms
                        self._state.telemetry = p
                        self._state.fusion_score = fusion
                        self._state.score_if = score_if
                        self._state.score_ae = score_ae
                        self._state.level = level
                        self._state.top_deviations = [(k, float(v)) for k, v in top]
                        self._state.suggestions = sugg
                        self._state.history.append(event)
                        while len(self._state.history) > self._config.max_history_points:
                            self._state.history.popleft()
                continue

            if not self._if._trees and len(self._train_X) >= 20:
                self._if.fit(self._train_X)
                if self._native_ae is not None and self._native_ae.has_if_api:
                    export = self._if.export_native()
                    self._native_if_loaded = bool(export is not None and self._native_ae.load_iforest(export))

            feats_batch = [feats for _, feats, _ in batch]
            score_if_batch: List[float]
            if self._native_ae is not None and self._native_ae.has_if_api and self._native_if_loaded:
                native_scores = self._native_ae.score_if_batch(feats_batch)
                score_if_batch = native_scores if native_scores is not None else [self._if.score(feats) for feats in feats_batch]
            else:
                score_if_batch = [self._if.score(feats) for feats in feats_batch]

            score_ae_batch: List[float] = []
            for feats in feats_batch:
                if native_ae_ok:
                    score_ae_batch.append(self._native_ae.score(feats))
                else:
                    if self._ae is None:
                        self._ae = AutoEncoder(self._rng, input_dim=len(feats), hidden1=128, hidden2=64, bottleneck=32)
                    score_ae_batch.append(self._ae.score(feats))

            status = "running"
            for i, (p, _feats, devi) in enumerate(batch):
                score_if = score_if_batch[i]
                score_ae = score_ae_batch[i]
                fusion = _clamp(
                    self._config.fusion_w_if * score_if + self._config.fusion_w_ae * score_ae,
                    0.0,
                    1.0,
                )
                level = _alert_level(fusion, self._config.level_thresholds)
                top = sorted(devi.items(), key=lambda kv: kv[1], reverse=True)[:3]
                sugg = _suggestions(level)
                event = {
                    "ts_ms": p.ts_ms,
                    "fusion": fusion,
                    "if": score_if,
                    "ae": score_ae,
                    "level": level,
                    "cn0": p.cn0_dbhz,
                    "vswr": p.vswr,
                    "txp": p.tx_power_w,
                    "cab": p.cabinet_temp_c,
                    "v": p.supply_v,
                }
                with self._lock:
                    self._state.status = status
                    self._state.last_ts_ms = p.ts_ms
                    self._state.telemetry = p
                    self._state.fusion_score = fusion
                    self._state.score_if = score_if
                    self._state.score_ae = score_ae
                    self._state.level = level
                    self._state.top_deviations = [(k, float(v)) for k, v in top]
                    self._state.suggestions = sugg
                    self._state.history.append(event)
                    while len(self._state.history) > self._config.max_history_points:
                        self._state.history.popleft()


_INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>GBAS智能故障预警演示</title>
  <style>
    body{font-family:system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial; margin:16px; color:#111;}
    .row{display:flex; gap:16px; flex-wrap:wrap;}
    .card{border:1px solid #e5e7eb; border-radius:10px; padding:12px 14px; min-width:320px;}
    .k{color:#6b7280; font-size:12px;}
    .v{font-size:22px; font-weight:600;}
    .pill{display:inline-block; padding:2px 10px; border-radius:999px; border:1px solid #ddd; font-size:12px;}
    .pill.ok{background:#ecfdf5;border-color:#10b981;color:#065f46;}
    .pill.y{background:#fffbeb;border-color:#f59e0b;color:#92400e;}
    .pill.o{background:#fff7ed;border-color:#fb923c;color:#9a3412;}
    .pill.r{background:#fef2f2;border-color:#ef4444;color:#991b1b;}
    button{padding:8px 10px; border-radius:8px; border:1px solid #ddd; background:#fff; cursor:pointer;}
    button.on{border-color:#2563eb; color:#1d4ed8;}
    canvas{border:1px solid #e5e7eb; border-radius:10px;}
    .grid{display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:10px;}
    .small{font-size:12px; color:#6b7280;}
    pre{white-space:pre-wrap; word-break:break-word; background:#f9fafb; border:1px solid #e5e7eb; border-radius:10px; padding:10px; margin:0;}
  </style>
</head>
<body>
  <h2>GBAS基准站智能故障预警（演示软件）</h2>
  <div class="row">
    <div class="card">
      <div class="k">运行状态</div>
      <div id="status" class="v">-</div>
      <div style="margin-top:6px" class="small">推理后端：<span id="backend">-</span></div>
      <div style="margin-top:4px" class="small">特征后端：<span id="feature_backend">-</span></div>
      <div style="margin-top:4px" class="small">IF 后端：<span id="if_backend">-</span></div>
      <div style="margin-top:4px" class="small">原生库：<span id="libpath">-</span></div>
      <div style="margin-top:4px" class="small">CPU Flags：LSX=<span id="cpu_lsx">-</span> LASX=<span id="cpu_lasx">-</span></div>
      <div style="margin-top:10px">
        <span class="k">预警等级：</span>
        <span id="level" class="pill">-</span>
      </div>
      <div class="grid" style="margin-top:12px">
        <div><div class="k">融合评分</div><div id="fusion" class="v">-</div></div>
        <div><div class="k">IF / AE</div><div id="sub" class="v">-</div></div>
      </div>
      <div style="margin-top:10px" class="small">提示：暖启动训练完成后进入running；可通过“重置训练”重新采集正常样本。</div>
      <div style="margin-top:10px">
        <button onclick="resetModels()">重置训练</button>
      </div>
    </div>

    <div class="card">
      <div class="k">故障注入（用于演示）</div>
      <div style="display:flex; gap:8px; flex-wrap:wrap; margin-top:10px">
        <button id="cn0_drop" onclick="toggle('cn0_drop')">C/N0下降</button>
        <button id="vswr_rise" onclick="toggle('vswr_rise')">驻波比升高</button>
        <button id="tx_power_drop" onclick="toggle('tx_power_drop')">发射功率下降</button>
        <button id="cabinet_overheat" onclick="toggle('cabinet_overheat')">机柜过热</button>
        <button id="voltage_noise" onclick="toggle('voltage_noise')">供电波动</button>
        <button id="gradual_fault" onclick="toggle('gradual_fault')">渐进故障</button>
      </div>
      <div style="margin-top:12px">
        <div class="k">偏离程度TOP3</div>
        <pre id="devi">-</pre>
      </div>
      <div style="margin-top:12px">
        <div class="k">处置建议</div>
        <pre id="sugg">-</pre>
      </div>
    </div>
  </div>

  <div style="margin-top:16px" class="row">
    <div class="card" style="min-width:680px">
      <div class="k">融合评分趋势（最近300点）</div>
      <canvas id="chart" width="960" height="240"></canvas>
      <div class="small" style="margin-top:8px">同时展示：C/N0、VSWR、发射功率、机柜温度、供电电压等原始量可通过API扩展。</div>
    </div>
  </div>

  <script>
    function pillClass(level){
      if(level==='正常') return 'pill ok';
      if(level==='黄') return 'pill y';
      if(level==='橙') return 'pill o';
      if(level==='红') return 'pill r';
      return 'pill';
    }
    async function apiGet(path){ return (await fetch(path)).json(); }
    async function apiPost(path, body){
      return (await fetch(path, {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)})).json();
    }
    async function toggle(name){
      const st = await apiGet('/api/state');
      const enabled = !st.faults[name];
      await apiPost('/api/control', {faults: {[name]: enabled}});
    }
    async function resetModels(){ await apiPost('/api/reset', {}); }

    function drawChart(canvas, points){
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0,0,canvas.width,canvas.height);
      const pad = 20;
      const w = canvas.width - pad*2;
      const h = canvas.height - pad*2;
      ctx.strokeStyle = '#e5e7eb';
      ctx.beginPath();
      for(let i=0;i<=5;i++){
        const y = pad + h*(i/5);
        ctx.moveTo(pad, y); ctx.lineTo(pad+w, y);
      }
      ctx.stroke();

      if(points.length < 2) return;
      const xs = (i)=> pad + w * (i/(points.length-1));
      const ys = (v)=> pad + h * (1 - Math.max(0, Math.min(1, v)));
      ctx.strokeStyle = '#2563eb';
      ctx.lineWidth = 2;
      ctx.beginPath();
      for(let i=0;i<points.length;i++){
        const p = points[i];
        const x = xs(i);
        const y = ys(p.fusion);
        if(i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
      }
      ctx.stroke();
    }

    async function refresh(){
      const st = await apiGet('/api/state');
      document.getElementById('status').textContent = st.status;
      document.getElementById('backend').textContent = st.backend || '-';
      const bd = st.backend_detail || {};
      document.getElementById('feature_backend').textContent = bd.feature_backend || '-';
      document.getElementById('if_backend').textContent = bd.if_backend || '-';
      document.getElementById('libpath').textContent = bd.lib_path || '-';
      const flags = bd.cpu_flags || {};
      document.getElementById('cpu_lsx').textContent = (flags.lsx===true ? 'true' : flags.lsx===false ? 'false' : '-');
      document.getElementById('cpu_lasx').textContent = (flags.lasx===true ? 'true' : flags.lasx===false ? 'false' : '-');
      document.getElementById('fusion').textContent = st.scores.fusion.toFixed(3);
      document.getElementById('sub').textContent = st.scores.if.toFixed(3) + ' / ' + st.scores.ae.toFixed(3);
      const lvl = document.getElementById('level');
      lvl.textContent = st.level;
      lvl.className = pillClass(st.level);
      const d = st.top_deviations.map(x => x[0] + ': ' + x[1].toFixed(2)).join('\\n');
      document.getElementById('devi').textContent = d || '-';
      document.getElementById('sugg').textContent = (st.suggestions || []).join('\\n') || '-';

      for(const k in st.faults){
        const btn = document.getElementById(k);
        if(!btn) continue;
        if(st.faults[k]) btn.classList.add('on'); else btn.classList.remove('on');
      }
      const points = (st.history || []).slice(-300);
      drawChart(document.getElementById('chart'), points);
    }
    setInterval(refresh, 1000);
    refresh();
  </script>
</body>
</html>
"""


class DemoHTTPHandler(BaseHTTPRequestHandler):
    server_version = "GBASDemo/0.1"

    def _send_json(self, obj: Any, status: int = 200) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_html(self, html: str) -> None:
        data = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> Dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except Exception:
            length = 0
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return {}

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/index.html"):
            self._send_html(_INDEX_HTML)
            return
        if self.path.startswith("/api/state"):
            eng: DemoEngine = self.server.engine  # type: ignore[attr-defined]
            self._send_json(eng.get_state())
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def do_POST(self) -> None:
        eng: DemoEngine = self.server.engine  # type: ignore[attr-defined]
        if self.path.startswith("/api/control"):
            body = self._read_json()
            faults = body.get("faults") or {}
            if isinstance(faults, dict):
                for k, v in faults.items():
                    eng.set_fault(str(k), bool(v))
            self._send_json({"ok": True, "faults": eng.get_state().get("faults", {})})
            return
        if self.path.startswith("/api/reset"):
            eng.reset_models()
            self._send_json({"ok": True})
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def log_message(self, format: str, *args: Any) -> None:
        return


def main() -> None:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--loops", type=int, default=5000)
    ap.add_argument("--window", type=int, default=60)
    args, _ = ap.parse_known_args()
    if args.bench:
        run_benchmark(loops=max(100, int(args.loops)), window_size=max(5, int(args.window)))
        return

    config = DemoConfig()
    engine = DemoEngine(config)
    engine.start()

    host = "127.0.0.1"
    port = int(os.environ.get("GBAS_DEMO_PORT", "8080"))
    httpd = ThreadingHTTPServer((host, port), DemoHTTPHandler)
    httpd.engine = engine  # type: ignore[attr-defined]
    print(f"[GBAS Demo] http://{host}:{port}/")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()


if __name__ == "__main__":
    main()
