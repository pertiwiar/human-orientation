#!/usr/bin/env python3
"""Human Orientation (arah hadap manusia) - ZED 2 + Jetson Orin Nano, ZED SDK 5.4.1, PyZED, BODY_38.

Satu skrip, modul terpisah di dalamnya:
  [1] Quaternion & YawCalculator      -> global_root_orientation -> yaw 0-360 (searah jarum jam dari atas)
  [2] DirectionClassifier             -> 8 arah, sektor 45 derajat, hysteresis
  [3] Calibrator                      -> kalibrasi FRONT = 0 derajat + verifikasi konvensi dari uji nyata
  [4] Visualizer                      -> tampilan hitam-putih minimalis
  [5] OrientationTester               -> uji 8 arah + uji putaran 360 derajat (hasil dihitung dari data nyata)
  [6] Adapter PyZED + main

Konvensi quaternion global_root_orientation: [x, y, z, w] (dokumentasi Stereolabs). Sumbu lokal "depan" dan arah
komposisinya TIDAK dianggap diketahui: ditentukan dari langkah verifikasi (tombol v) saat dijalankan.

Kontrol:  c = kalibrasi FRONT (hadap depan, diam 1 dtk)
          v = verifikasi: putar +-90 derajat ke KANAN BADAN SENDIRI, diam 1 dtk
          t = mulai uji 8 arah (SPASI = rekam arah saat ini)
          w = mulai/stop uji putaran penuh (putar searah jarum jam pelan-pelan)
          p = cetak quaternion & arah sumbu lokal ke konsol (diagnostik)
          x = hapus kalibrasi,  q / ESC = keluar
Tanpa kamera:  python3 human_orientation_zed2.py --selftest
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

LABELS = ["DEPAN", "DEPAN-KANAN", "KANAN", "BELAKANG-KANAN", "BELAKANG", "BELAKANG-KIRI", "KIRI", "DEPAN-KIRI"]
REF_ANGLES = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]   # searah jarum jam dari FRONT


# =====================================================================================================
# [1] QUATERNION & YAW  (format [x, y, z, w])
# =====================================================================================================
def wrap360(a: float) -> float:
    return a % 360.0


def wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def ang_diff(a: float, b: float) -> float:
    """Selisih bertanda a-b dalam (-180, 180]; aman melewati batas 0/360."""
    return wrap180(a - b)


def q_valid(q) -> Optional[np.ndarray]:
    """Validasi + normalisasi. None bila NaN/Inf, ukuran salah, atau panjang jauh dari 1."""
    try:
        a = np.asarray(q, dtype=float).reshape(-1)
    except Exception:
        return None
    if a.size != 4 or not np.all(np.isfinite(a)):
        return None
    n = float(np.linalg.norm(a))
    if n < 0.8 or n > 1.2:
        return None
    return a / n


def q_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]])


def q_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def q_from_axis_angle(axis, angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=float)
    ax = ax / np.linalg.norm(ax)
    s = math.sin(angle_rad / 2.0)
    return np.array([ax[0] * s, ax[1] * s, ax[2] * s, math.cos(angle_rad / 2.0)])


def q_rotate(q: np.ndarray, v) -> np.ndarray:
    qv = np.array([v[0], v[1], v[2], 0.0])
    return q_mul(q_mul(q, qv), q_conj(q))[:3]


def q_to_axis_angle(q: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
    """(sumbu satuan, sudut 0..pi). None bila rotasi hampir nol."""
    if q[3] < 0:
        q = -q
    w = float(np.clip(q[3], -1.0, 1.0))
    s = math.sqrt(max(0.0, 1.0 - w * w))
    if s < 1e-6:
        return None
    return q[:3] / s, 2.0 * math.acos(w)


def q_average(qs: List[np.ndarray]) -> np.ndarray:
    """Rata-rata quaternion (Markley): vektor eigen terbesar dari sum(q q^T)."""
    A = np.zeros((4, 4))
    for q in qs:
        A += np.outer(q, q)
    vals, vecs = np.linalg.eigh(A)
    v = vecs[:, -1]
    v = v / np.linalg.norm(v)
    return v if v[3] >= 0 else -v


def q_dispersion_deg(qs: List[np.ndarray], qa: np.ndarray) -> float:
    d = [2.0 * math.degrees(math.acos(float(np.clip(abs(np.dot(q, qa)), 0.0, 1.0)))) for q in qs]
    return float(np.percentile(d, 90)) if d else 0.0


def twist_angle(dq: np.ndarray, axis: np.ndarray) -> Optional[float]:
    """Komponen putar (twist) dq terhadap sumbu satuan `axis`, radian. None bila singular."""
    s = float(np.dot(dq[:3], axis))
    w = float(dq[3])
    if math.hypot(s, w) < 0.1:
        return None
    return 2.0 * math.atan2(s, w)


@dataclass
class CalibrationData:
    q_ref: Optional[np.ndarray] = None            # orientasi saat menghadap FRONT (0 derajat)
    mode: str = "world"                           # 'world': dq = q*q_ref^-1 ; 'body': dq = q_ref^-1*q
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, -1.0, 0.0]))  # sementara (belum terverifikasi)
    verified: bool = False
    measured_turn_deg: Optional[float] = None     # sudut putar hasil uji verifikasi
    axis_alignment: Optional[float] = None        # |komponen vertikal| sumbu rotasi hasil uji (1.0 = sempurna)
    right_turn_axis_y: Optional[float] = None     # tanda Y sumbu rotasi belok kanan (informasi konvensi)
    f_ref_xz: Optional[List[float]] = None        # arah depan horizontal (WORLD) saat kalibrasi, dari geometri tubuh
    created: str = ""
    geo_offset_deg: float = 0.0                   # mode geometri: yaw_keluar = yaw_geometri - offset

    def to_json(self) -> dict:
        return {"q_ref": None if self.q_ref is None else [float(x) for x in self.q_ref],
                "mode": self.mode, "axis": [float(x) for x in self.axis], "verified": self.verified,
                "measured_turn_deg": self.measured_turn_deg, "axis_alignment": self.axis_alignment,
                "right_turn_axis_y": self.right_turn_axis_y, "f_ref_xz": self.f_ref_xz, "created": self.created,
                "geo_offset_deg": self.geo_offset_deg}

    @staticmethod
    def from_json(d: dict) -> "CalibrationData":
        c = CalibrationData()
        if d.get("q_ref"):
            c.q_ref = np.array(d["q_ref"], dtype=float)
        c.mode = d.get("mode", "world")
        c.axis = np.array(d.get("axis", [0.0, -1.0, 0.0]), dtype=float)
        c.verified = bool(d.get("verified", False))
        c.measured_turn_deg = d.get("measured_turn_deg")
        c.axis_alignment = d.get("axis_alignment")
        c.right_turn_axis_y = d.get("right_turn_axis_y")
        c.f_ref_xz = d.get("f_ref_xz")
        c.created = d.get("created", "")
        c.geo_offset_deg = float(d.get("geo_offset_deg", 0.0))
        return c


class YawCalculator:
    """global_root_orientation -> yaw 0..360 (searah jarum jam dari atas, FRONT terkalibrasi = 0)."""

    def __init__(self, calib: CalibrationData):
        self.calib = calib

    def yaw_deg(self, q_raw) -> Optional[float]:
        q = q_valid(q_raw)
        c = self.calib
        if q is None or c.q_ref is None:
            return None
        dq = q_mul(q, q_conj(c.q_ref)) if c.mode == "world" else q_mul(q_conj(c.q_ref), q)
        th = twist_angle(dq, c.axis)
        if th is None:
            return None
        return wrap360(math.degrees(th))


def verify_from_turn(q_ref: np.ndarray, q_turn: np.ndarray) -> dict:
    """Tentukan konvensi dari data nyata: pengguna berputar +-90 derajat ke kanan badannya.

    Dua urutan komposisi diuji; yang sumbu rotasinya paling sejajar vertikal dunia (Y) dipilih
    (seri -> 'world'). Sumbu dipakai dengan tanda sehingga putaran ke kanan = +sudut.
    """
    best = None
    for mode in ("world", "body"):
        d = q_mul(q_turn, q_conj(q_ref)) if mode == "world" else q_mul(q_conj(q_ref), q_turn)
        aa = q_to_axis_angle(d)
        if aa is None:
            continue
        axis, ang = aa
        align = abs(float(axis[1]))
        if best is None or align > best["align"] + 1e-3:
            best = {"mode": mode, "align": align, "axis_y": float(axis[1]), "angle_deg": math.degrees(ang)}
    if best is None:
        return {"ok": False, "msg": "Tidak ada rotasi terdeteksi. Putar badan ke kanan lalu ulangi."}
    sign = 1.0 if best["axis_y"] >= 0 else -1.0
    axis = np.array([0.0, sign, 0.0])
    c = CalibrationData(q_ref=q_ref, mode=best["mode"], axis=axis)
    qt = q_valid(q_turn)
    dq = q_mul(qt, q_conj(q_ref)) if best["mode"] == "world" else q_mul(q_conj(q_ref), qt)
    th = twist_angle(dq, axis)
    meas = wrap360(math.degrees(th)) if th is not None else float("nan")
    ok = best["align"] >= 0.85 and th is not None and 60.0 <= meas <= 120.0
    msg = (f"mode={best['mode']} selaras_vertikal={best['align']:.3f} sudut_terukur={meas:.1f} deg "
           f"axis_y_belok_kanan={best['axis_y']:+.2f}")
    if not ok:
        msg += " -> TIDAK LOLOS (sumbu tidak vertikal atau sudut jauh dari 90). Ulangi, putar tepat ke kanan badan."
    return {"ok": ok, "mode": best["mode"], "axis": axis, "align": best["align"], "turn_deg": meas,
            "axis_y": best["axis_y"], "msg": msg}


# =====================================================================================================
# [2] KLASIFIKASI 8 ARAH + SMOOTHING
# =====================================================================================================
class CircularSmoother:
    """EMA pada vektor (cos, sin): aman melewati 359 -> 1 derajat."""

    def __init__(self, tau_s: float = 0.15):
        self.tau = tau_s
        self.reset()

    def reset(self) -> None:
        self.v: Optional[np.ndarray] = None
        self.t: Optional[float] = None

    def update(self, yaw_deg: float, t: float) -> float:
        u = np.array([math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))])
        if self.v is None or self.t is None:
            self.v = u
        else:
            a = 1.0 - math.exp(-max(t - self.t, 1e-3) / self.tau)
            self.v = (1 - a) * self.v + a * u
        self.t = t
        if float(np.linalg.norm(self.v)) < 1e-6:
            return yaw_deg
        return wrap360(math.degrees(math.atan2(self.v[1], self.v[0])))


class DirectionClassifier:
    """Sektor 45 derajat berpusat di 0,45,...,315. Batas di +-22.5 derajat dari pusat.
    Hysteresis: tetap di sektor saat ini sampai melewati batas + margin."""

    def __init__(self, margin_deg: float = 5.0):
        self.margin = margin_deg
        self.idx: Optional[int] = None

    @staticmethod
    def sector(yaw: float) -> int:
        return int(((yaw + 22.5) % 360.0) // 45.0) % 8

    def reset(self) -> None:
        self.idx = None

    def update(self, yaw: float) -> int:
        if self.idx is None:
            self.idx = self.sector(yaw)
        elif abs(ang_diff(yaw, 45.0 * self.idx)) > 22.5 + self.margin:
            self.idx = self.sector(yaw)
        return self.idx


@dataclass
class OrientationResult:
    status: str = "LOST"            # OK | HOLD | LOST | NO_CALIB
    yaw_raw: Optional[float] = None
    yaw: Optional[float] = None     # setelah smoothing
    idx: Optional[int] = None

    @property
    def label(self) -> Optional[str]:
        return None if self.idx is None else LABELS[self.idx]


class BodyOrientationTracker:
    """Satu instans per ID manusia."""

    def __init__(self, hold_s: float = 0.5, reset_s: float = 1.0, tau_s: float = 0.15, margin_deg: float = 5.0):
        self.hold_s, self.reset_s = hold_s, reset_s
        self.sm = CircularSmoother(tau_s)
        self.cl = DirectionClassifier(margin_deg)
        self.last_ok_t: Optional[float] = None
        self.last = OrientationResult()

    def _lost(self, t: float, status_if_hold: str = "HOLD") -> OrientationResult:
        if self.last_ok_t is not None and t - self.last_ok_t <= self.hold_s:
            r = OrientationResult(status_if_hold, self.last.yaw_raw, self.last.yaw, self.last.idx)
        else:
            if self.last_ok_t is None or t - self.last_ok_t > self.reset_s:
                self.sm.reset()
                self.cl.reset()
            r = OrientationResult("LOST")
        self.last = r if r.status != "LOST" else OrientationResult("LOST")
        return r

    def update(self, t: float, tracking_ok: bool, q_raw, yawcalc: YawCalculator) -> OrientationResult:
        if yawcalc.calib.q_ref is None:
            return OrientationResult("NO_CALIB")
        if not tracking_ok:
            return self._lost(t)
        return self.update_yaw(t, True, yawcalc.yaw_deg(q_raw))

    def update_yaw(self, t: float, tracking_ok: bool, yaw_raw: Optional[float]) -> OrientationResult:
        """yaw_raw 0..360 dari sumber apa pun (quaternion atau geometri); None = tidak valid (NaN dsb)."""
        if not tracking_ok or yaw_raw is None:
            return self._lost(t)
        if self.last_ok_t is not None and t - self.last_ok_t > self.reset_s:
            self.sm.reset()
            self.cl.reset()
        ys = self.sm.update(yaw_raw, t)
        idx = self.cl.update(ys)
        self.last_ok_t = t
        self.last = OrientationResult("OK", yaw_raw, ys, idx)
        return self.last


# =====================================================================================================
# [3] KALIBRASI
# =====================================================================================================
def facing_xz_from_body(kp: np.ndarray, idx: Dict[str, int]) -> Optional[np.ndarray]:
    """Arah depan horizontal (x,z WORLD) dari geometri tubuh: kepala relatif leher. Bukan dari posisi kamera."""
    try:
        neck = kp[idx["NECK"]]
        head = kp[idx["NOSE"]] if "NOSE" in idx else None
        if head is None or not np.all(np.isfinite(head)):
            le, re_ = kp[idx["LEFT_EYE"]], kp[idx["RIGHT_EYE"]]
            head = 0.5 * (le + re_)
        d = head - neck
        v = np.array([d[0], d[2]], dtype=float)
        n = float(np.linalg.norm(v))
        if not np.all(np.isfinite(v)) or n < 0.02:
            return None
        return v / n
    except Exception:
        return None


def geometry_yaw_deg(kp, idx: Dict[str, int], R: np.ndarray, t: np.ndarray, min_width_m: float = 0.12):
    """Arah hadap dari geometri 3D (tanpa quaternion, tanpa kalibrasi).

    Titik tubuh (WORLD) diubah ke frame kamera (x kanan, y atas, z ke belakang kamera). Vektor bahu
    (kanan - kiri) dan pinggul (kanan - kiri) diproyeksikan ke bidang horizontal; arah hadap = tegak lurus
    vektor itu. Nilai 0 deg = menghadap kamera; putar ke kanan badan sendiri = bertambah (searah jarum jam
    dari atas). Hidung relatif leher dipakai hanya untuk menolak hasil yang bertentangan (depan/belakang).
    Mengembalikan (yaw_deg 0..360, vektor_hadap_xz_frame_kamera) atau None bila tidak andal.
    """
    def P(n):
        i = idx.get(n)
        if i is None or i >= len(kp):
            return None
        p = np.asarray(kp[i], dtype=float)
        return p if np.all(np.isfinite(p)) else None

    def cam(p):
        return R.T @ (p - t)

    acc = np.zeros(2)
    for l, r in (("LEFT_SHOULDER", "RIGHT_SHOULDER"), ("LEFT_HIP", "RIGHT_HIP")):
        pl, pr = P(l), P(r)
        if pl is None or pr is None:
            continue
        s = cam(pr) - cam(pl)
        sxz = np.array([s[0], s[2]])
        w = float(np.linalg.norm(sxz))
        if w >= min_width_m:
            acc += sxz / w
    n = float(np.linalg.norm(acc))
    if n < 0.5:                      # tidak ada pasangan sendi, atau bahu & pinggul saling bertentangan
        return None
    sd = acc / n
    f = np.array([sd[1], -sd[0]])
    neck, nose = P("NECK"), P("NOSE")
    if neck is not None and nose is not None:
        d = cam(nose) - cam(neck)
        dxz = np.array([d[0], d[2]])
        dn = float(np.linalg.norm(dxz))
        if dn > 0.06 and float(np.dot(dxz / dn, f)) < -0.3:
            return None              # hidung di sisi berlawanan: depan/belakang meragukan, jangan menebak
    yaw = wrap360(math.degrees(math.atan2(f[0], -f[1])) + 180.0)
    return yaw, f


class GeoOffsetCalibrator:
    """Opsional (tombol c, mode geometri): definisikan FRONT = arah hadap saat ini. Tanpa ini 0 deg = menghadap kamera."""

    def __init__(self, path: str, calib: CalibrationData, duration_s: float = 1.0, min_samples: int = 15,
                 max_std_deg: float = 8.0):
        self.path, self.calib = path, calib
        self.duration, self.min_samples, self.max_std = duration_s, min_samples, max_std_deg
        self.active = False
        self.t_end = 0.0
        self.ys: List[float] = []
        self.message = ""

    def start(self, t: float) -> None:
        self.active, self.t_end, self.ys = True, t + self.duration, []
        self.message = "Merekam FRONT... diam menghadap arah yang kamu sebut depan"

    def save(self) -> None:
        try:
            with open(self.path, "w") as f:
                json.dump(self.calib.to_json(), f, indent=2)
        except Exception as e:
            self.message += f" (gagal simpan: {e})"

    def feed(self, t: float, yaw_geo: Optional[float]) -> None:
        if not self.active:
            return
        if yaw_geo is not None:
            self.ys.append(yaw_geo)
        if t < self.t_end:
            return
        self.active = False
        if len(self.ys) < self.min_samples:
            self.message = f"Sampel valid kurang ({len(self.ys)}<{self.min_samples}); ulangi."
            return
        mean, std = circ_mean_std(self.ys)
        if std > self.max_std:
            self.message = f"Badan bergerak (std {std:.1f} deg); ulangi dan diam."
            return
        self.calib.geo_offset_deg = mean
        self.message = f"FRONT diset (offset {mean:+.1f} deg dari arah menghadap kamera, std {std:.1f})."
        self.save()


class Calibrator:
    def __init__(self, path: str, calib: CalibrationData, duration_s: float = 1.0, min_samples: int = 15,
                 max_disp_deg: float = 8.0):
        self.path, self.calib = path, calib
        self.duration, self.min_samples, self.max_disp = duration_s, min_samples, max_disp_deg
        self.kind: Optional[str] = None
        self.t_end = 0.0
        self.qs: List[np.ndarray] = []
        self.fs: List[np.ndarray] = []
        self.message = ""

    @property
    def active(self) -> bool:
        return self.kind is not None

    def start(self, kind: str, t: float) -> None:
        if kind == "turn" and self.calib.q_ref is None:
            self.message = "Kalibrasi FRONT (c) dulu sebelum verifikasi (v)."
            return
        self.kind, self.t_end, self.qs, self.fs = kind, t + self.duration, [], []
        self.message = "Merekam FRONT... diam menghadap depan" if kind == "front" else \
            "Merekam... diam, badan sudah menghadap 90 deg ke KANAN badan sendiri"

    def save(self) -> None:
        try:
            with open(self.path, "w") as f:
                json.dump(self.calib.to_json(), f, indent=2)
        except Exception as e:
            self.message += f" (gagal simpan: {e})"

    def clear(self) -> None:
        self.calib.__dict__.update(CalibrationData().__dict__)
        self.message = "Kalibrasi dihapus."
        self.kind = None
        try:
            os.remove(self.path)
        except OSError:
            pass

    def feed(self, t: float, q_raw, f_xz: Optional[np.ndarray]) -> None:
        if not self.active:
            return
        q = q_valid(q_raw)
        if q is not None:
            self.qs.append(q)
            if f_xz is not None:
                self.fs.append(f_xz)
        if t < self.t_end:
            return
        kind, self.kind = self.kind, None
        if len(self.qs) < self.min_samples:
            self.message = f"Sampel valid kurang ({len(self.qs)}<{self.min_samples}); pastikan tubuh terlacak, ulangi."
            return
        qa = q_average(self.qs)
        disp = q_dispersion_deg(self.qs, qa)
        if disp > self.max_disp:
            self.message = f"Badan bergerak (sebaran {disp:.1f} deg > {self.max_disp:.0f}); ulangi dan diam."
            return
        if kind == "front":
            c = self.calib
            c.q_ref, c.verified, c.measured_turn_deg, c.axis_alignment = qa, False, None, None
            c.mode, c.axis = "world", np.array([0.0, -1.0, 0.0])
            if self.fs:
                f = np.mean(self.fs, axis=0)
                n = float(np.linalg.norm(f))
                c.f_ref_xz = [float(f[0] / n), float(f[1] / n)] if n > 1e-6 else None
            else:
                c.f_ref_xz = None
            c.created = time.strftime("%Y-%m-%d %H:%M:%S")
            self.message = f"FRONT terkalibrasi (sebaran {disp:.1f} deg). Lanjut verifikasi: putar ke kanan, tekan v."
            self.save()
        else:
            res = verify_from_turn(self.calib.q_ref, qa)
            self.message = res["msg"]
            if res.get("ok"):
                c = self.calib
                c.mode, c.axis, c.verified = res["mode"], res["axis"], True
                c.measured_turn_deg, c.axis_alignment, c.right_turn_axis_y = res["turn_deg"], res["align"], res["axis_y"]
                self.message = "TERVERIFIKASI: " + res["msg"]
                if res["axis_y"] > 0:
                    self.message += " | catatan: belok kanan memberi sumbu +Y (di Y-up kanan biasanya -Y); " \
                                    "cek bahwa Anda memang belok ke KANAN badan"
                self.save()


# =====================================================================================================
# [4] VISUALISASI (hitam-putih)
# =====================================================================================================
BONES = (("PELVIS", "SPINE_1"), ("SPINE_1", "SPINE_2"), ("SPINE_2", "SPINE_3"), ("SPINE_3", "NECK"),
         ("NECK", "NOSE"), ("NOSE", "LEFT_EYE"), ("NOSE", "RIGHT_EYE"), ("LEFT_EYE", "LEFT_EAR"),
         ("RIGHT_EYE", "RIGHT_EAR"), ("NECK", "LEFT_CLAVICLE"), ("NECK", "RIGHT_CLAVICLE"),
         ("LEFT_CLAVICLE", "LEFT_SHOULDER"), ("RIGHT_CLAVICLE", "RIGHT_SHOULDER"),
         ("LEFT_SHOULDER", "LEFT_ELBOW"), ("LEFT_ELBOW", "LEFT_WRIST"),
         ("RIGHT_SHOULDER", "RIGHT_ELBOW"), ("RIGHT_ELBOW", "RIGHT_WRIST"),
         ("PELVIS", "LEFT_HIP"), ("PELVIS", "RIGHT_HIP"), ("LEFT_HIP", "LEFT_KNEE"), ("LEFT_KNEE", "LEFT_ANKLE"),
         ("RIGHT_HIP", "RIGHT_KNEE"), ("RIGHT_KNEE", "RIGHT_ANKLE"),
         ("LEFT_ANKLE", "LEFT_HEEL"), ("LEFT_ANKLE", "LEFT_BIG_TOE"),
         ("RIGHT_ANKLE", "RIGHT_HEEL"), ("RIGHT_ANKLE", "RIGHT_BIG_TOE"))
NAMES_NEEDED = ("PELVIS", "NECK")
NAMES_OPTIONAL = tuple(sorted({n for b in BONES for n in b} - set(NAMES_NEEDED)))
WHITE, BLACK = (255, 255, 255), (0, 0, 0)


class Visualizer:
    def __init__(self, idx: Dict[str, int], bw: bool = False):
        import cv2
        self.cv2 = cv2
        self.idx = idx
        self.bw = bw
        # BGR. Mode --bw: semua putih. Default: berwarna.
        self.skel = WHITE if bw else (0, 255, 0)        # tulang skeleton: hijau
        self.joint = WHITE if bw else (0, 165, 255)     # sendi: oranye
        self.arrow = WHITE if bw else (0, 255, 255)     # panah arah hadap: kuning

    def text(self, img, s, org, scale=0.55, th=1):
        cv2 = self.cv2
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, th + 3, cv2.LINE_AA)
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, th, cv2.LINE_AA)

    def line(self, img, p0, p1, th=2, col=None):
        cv2 = self.cv2
        cv2.line(img, p0, p1, BLACK, th + 3, cv2.LINE_AA)
        cv2.line(img, p0, p1, col or WHITE, th, cv2.LINE_AA)

    def to_gray(self, bgra):
        cv2 = self.cv2
        if not self.bw:
            return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
        g = cv2.cvtColor(bgra, cv2.COLOR_BGRA2GRAY)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    def skeleton(self, img, kp2d, kp_conf, min_conf=30.0):
        h, w = img.shape[:2]
        pts = {}
        for n, i in self.idx.items():
            if i < len(kp2d):
                x, y = kp2d[i]
                c = kp_conf[i] if i < len(kp_conf) else np.nan
                if np.isfinite(x) and np.isfinite(y) and np.isfinite(c) and c >= min_conf and 0 <= x < w and 0 <= y < h:
                    pts[n] = (int(x), int(y))
        for a, b in BONES:
            if a in pts and b in pts:
                self.line(img, pts[a], pts[b], 2, self.skel)
        for p in pts.values():
            self.cv2.circle(img, p, 3, self.joint, -1, self.cv2.LINE_AA)
        return pts

    def compass(self, img, yaw: Optional[float], label: Optional[str], center, r=55):
        cv2 = self.cv2
        cx, cy = center
        cv2.circle(img, center, r, BLACK, 5, cv2.LINE_AA)
        cv2.circle(img, center, r, WHITE, 1, cv2.LINE_AA)
        for k in range(8):
            a = math.radians(45 * k)
            p0 = (int(cx + (r - 6) * math.sin(a)), int(cy - (r - 6) * math.cos(a)))
            p1 = (int(cx + r * math.sin(a)), int(cy - r * math.cos(a)))
            cv2.line(img, p0, p1, WHITE, 1, cv2.LINE_AA)
        self.text(img, "F", (cx - 6, cy - r - 6), 0.5)
        if yaw is not None:
            a = math.radians(yaw)
            tip = (int(cx + (r - 8) * math.sin(a)), int(cy - (r - 8) * math.cos(a)))
            cv2.arrowedLine(img, center, tip, BLACK, 5, cv2.LINE_AA, tipLength=0.3)
            cv2.arrowedLine(img, center, tip, self.arrow, 2, cv2.LINE_AA, tipLength=0.3)

    def scene_arrow(self, img, p0_px, p1_px):
        cv2 = self.cv2
        cv2.arrowedLine(img, p0_px, p1_px, BLACK, 7, cv2.LINE_AA, tipLength=0.25)
        cv2.arrowedLine(img, p0_px, p1_px, self.arrow, 3, cv2.LINE_AA, tipLength=0.25)

    def panel(self, img, lines: List[str]):
        cv2 = self.cv2
        pad, lh = 8, 20
        w = min(img.shape[1] - 2 * pad, 760)
        cv2.rectangle(img, (pad, pad), (pad + w, pad + lh * len(lines) + 10), BLACK, -1)
        cv2.rectangle(img, (pad, pad), (pad + w, pad + lh * len(lines) + 10), WHITE, 1)
        for i, s in enumerate(lines):
            cv2.putText(img, s, (pad + 8, pad + 20 + i * lh), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)


class Projector:
    """Proyeksi titik WORLD ke piksel kiri. Kamera RIGHT_HANDED_Y_UP: x kanan, y atas, z ke belakang."""

    def __init__(self, fx, fy, cx, cy):
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy

    def project(self, p_world, R, t) -> Optional[Tuple[int, int]]:
        pc = R.T @ (np.asarray(p_world, dtype=float) - t)
        depth = -pc[2]
        if depth < 0.2 or not np.all(np.isfinite(pc)):
            return None
        return int(self.fx * pc[0] / depth + self.cx), int(-self.fy * pc[1] / depth + self.cy)


def rotate_cw_xz(f_xz, yaw_deg: float) -> np.ndarray:
    """Putar vektor (x,z) searah jarum jam dari atas (WORLD Y-up) sebesar yaw."""
    a = math.radians(yaw_deg)
    x, z = f_xz
    return np.array([x * math.cos(a) - z * math.sin(a), x * math.sin(a) + z * math.cos(a)])


# =====================================================================================================
# [5] PENGUJIAN (hasil dihitung dari data yang direkam, bukan nilai bawaan)
# =====================================================================================================
def circ_mean_std(angles: List[float]) -> Tuple[float, float]:
    a = np.radians(angles)
    c, s = float(np.mean(np.cos(a))), float(np.mean(np.sin(a)))
    mean = wrap360(math.degrees(math.atan2(s, c)))
    R = min(1.0, math.hypot(c, s))
    std = math.degrees(math.sqrt(max(0.0, -2.0 * math.log(max(R, 1e-9)))))
    return mean, std


class OrientationTester:
    def __init__(self, prefix: str, capture_s: float = 2.0, min_samples: int = 20,
                 max_jump_deg: float = 40.0):
        self.prefix = prefix
        self.capture_s, self.min_samples, self.max_jump = capture_s, min_samples, max_jump_deg
        self.state = "IDLE"            # IDLE | WAIT | CAPTURE | WRAP
        self.step = 0
        self.t_end = 0.0
        self.buf: List[Tuple[float, float, float, int]] = []   # t, yaw_raw, yaw_smooth, idx
        self.rows: List[list] = []
        self.results: List[dict] = []
        self.wrap: List[Tuple[float, float, int]] = []
        self.message = ""
        self.ts = time.strftime("%Y%m%d_%H%M%S")

    def start_8dir(self):
        self.state, self.step, self.results, self.rows = "WAIT", 0, [], []
        self.message = ""

    def instruction(self) -> List[str]:
        if self.state == "WAIT":
            lab, ref = LABELS[self.step], REF_ANGLES[self.step]
            return [f"UJI 8 ARAH {self.step + 1}/8: hadapkan badan ke {lab} ({ref:.0f} deg dari FRONT)",
                    "Diam di posisi itu, lalu tekan SPASI untuk merekam 2 detik"]
        if self.state == "CAPTURE":
            return [f"MEREKAM {LABELS[self.step]} ... diam"]
        if self.state == "WRAP":
            return ["UJI PUTARAN: berputar pelan SEARAH JARUM JAM (belok kanan) 1 putaran penuh",
                    "Tekan w lagi untuk mengakhiri"]
        return [self.message] if self.message else []

    def space(self, t: float):
        if self.state == "WAIT":
            self.state, self.t_end, self.buf = "CAPTURE", t + self.capture_s, []

    def toggle_wrap(self, t: float):
        if self.state == "WRAP":
            self._finish_wrap()
        elif self.state in ("IDLE",):
            self.state, self.wrap = "WRAP", []

    def feed(self, t: float, bid: Optional[int], res: OrientationResult):
        valid = res.status == "OK" and res.yaw_raw is not None
        if self.state == "CAPTURE":
            if valid:
                self.buf.append((t, res.yaw_raw, res.yaw, res.idx))
                self.rows.append([f"{t:.3f}", bid, LABELS[self.step], REF_ANGLES[self.step],
                                  f"{res.yaw_raw:.2f}", f"{res.yaw:.2f}", res.label])
            if t >= self.t_end:
                self._finish_step()
        elif self.state == "WRAP" and valid:
            self.wrap.append((t, res.yaw_raw, res.idx))

    def _finish_step(self):
        lab, ref = LABELS[self.step], REF_ANGLES[self.step]
        n = len(self.buf)
        if n < self.min_samples:
            self.message = f"{lab}: sampel valid {n}<{self.min_samples}; tracking terputus. Ulangi dengan SPASI."
            self.state = "WAIT"
            return
        raw = [b[1] for b in self.buf]
        mean, std = circ_mean_std(raw)
        err = ang_diff(mean, ref)
        max_err = max(abs(ang_diff(y, ref)) for y in raw)
        idxs = [b[3] for b in self.buf]
        acc = 100.0 * sum(1 for i in idxs if i == self.step) / n
        flips = sum(1 for a, b in zip(idxs, idxs[1:]) if a != b)
        self.results.append({"label": lab, "ref": ref, "n": n, "mean": mean, "std": std, "err": err,
                             "max_err": max_err, "acc": acc, "flips": flips})
        self.step += 1
        if self.step >= len(LABELS):
            self.state = "IDLE"
            self._report_8dir()
        else:
            self.state = "WAIT"

    def _report_8dir(self):
        r = self.results
        lines = [f"{'ARAH':<12}{'REF':>6}{'MEAN':>8}{'ERR':>8}{'STD':>6}{'MAXERR':>8}{'AKURASI%':>9}{'KEDIP':>6}{'N':>5}"]
        for x in r:
            lines.append(f"{x['label']:<12}{x['ref']:>6.0f}{x['mean']:>8.1f}{x['err']:>+8.1f}{x['std']:>6.1f}"
                         f"{x['max_err']:>8.1f}{x['acc']:>9.1f}{x['flips']:>6d}{x['n']:>5d}")
        mae = float(np.mean([abs(x["err"]) for x in r]))
        mx = max(abs(x["err"]) for x in r)
        lines.append(f"MAE={mae:.2f} deg   max|err|={mx:.2f} deg   akurasi label rata-rata="
                     f"{np.mean([x['acc'] for x in r]):.1f}%")
        txt = "\n".join(lines)
        print("\n=== HASIL UJI 8 ARAH (data aktual) ===\n" + txt)
        base = f"{self.prefix}_8dir_{self.ts}"
        with open(base + ".txt", "w") as f:
            f.write(txt + "\n")
        with open(base + ".csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "id", "arah_target", "ref_deg", "yaw_raw", "yaw_smooth", "label"])
            w.writerows(self.rows)
        self.message = f"Uji 8 arah selesai: MAE {mae:.1f} deg, maks {mx:.1f} deg. Tersimpan {base}.txt/.csv"

    def _finish_wrap(self):
        self.state = "IDLE"
        w = self.wrap
        if len(w) < 30:
            self.message = "Uji putaran: data terlalu sedikit."
            return
        yaws = [x[1] for x in w]
        steps = [ang_diff(b, a) for a, b in zip(yaws, yaws[1:])]
        total = float(np.sum(steps))
        max_jump = float(np.max(np.abs(steps)))
        labels = [x[2] for x in w]
        seq = [labels[0]] + [b for a, b in zip(labels, labels[1:]) if a != b]
        times = [w[0][0]] + [w[i + 1][0] for i in range(len(labels) - 1) if labels[i] != labels[i + 1]]
        chatter = sum(1 for i in range(len(seq) - 2) if seq[i] == seq[i + 2] and times[i + 2] - times[i] < 1.0)
        fwd = sum(1 for a, b in zip(seq, seq[1:]) if (b - a) % 8 == 1)
        bwd = sum(1 for a, b in zip(seq, seq[1:]) if (b - a) % 8 == 7)
        lines = [f"Putaran total (unwrapped): {total:+.1f} deg",
                 f"Lompatan maks antar-frame: {max_jump:.1f} deg (batas uji {self.max_jump:.0f})",
                 "Urutan label: " + " > ".join(LABELS[i] for i in seq),
                 f"Transisi maju/mundur: {fwd}/{bwd}   Bolak-balik (A>B>A <1 s): {chatter}",
                 f"Melewati 0/360: {sum(1 for a, b in zip(yaws, yaws[1:]) if abs(b - a) > 180)} kali"]
        ok_jump = max_jump <= self.max_jump
        ok_chat = chatter == 0
        lines.append(f"Kriteria: lompatan<={self.max_jump:.0f}: {'LOLOS' if ok_jump else 'GAGAL'}; "
                     f"tanpa label bolak-balik: {'LOLOS' if ok_chat else 'GAGAL'}")
        txt = "\n".join(lines)
        print("\n=== HASIL UJI PUTARAN (data aktual) ===\n" + txt)
        base = f"{self.prefix}_wrap_{self.ts}"
        with open(base + ".txt", "w") as f:
            f.write(txt + "\n")
        with open(base + ".csv", "w", newline="") as f:
            ww = csv.writer(f)
            ww.writerow(["t", "yaw_raw", "label_idx"])
            ww.writerows([[f"{a:.3f}", f"{b:.2f}", c] for a, b, c in w])
        self.message = f"Uji putaran selesai: {total:+.0f} deg, lompatan maks {max_jump:.0f} deg, bolak-balik {chatter}"


# =====================================================================================================
# SELFTEST: hanya matematika murni (BUKAN hasil uji kamera)
# =====================================================================================================
def selftest() -> int:
    rng = np.random.default_rng(1)
    ok_all = True

    def check(name, cond, info=""):
        nonlocal ok_all
        ok_all &= bool(cond)
        print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""))

    up = np.array([0.0, 1.0, 0.0])
    yc = YawCalculator(CalibrationData(q_ref=np.array([0, 0, 0, 1.0]), axis=np.array([0.0, -1.0, 0.0])))
    check("identitas -> 0 deg", abs(yc.yaw_deg([0, 0, 0, 1])) < 1e-6 or abs(yc.yaw_deg([0, 0, 0, 1]) - 360) < 1e-6)
    for turn_cw in (45, 90, 135, 180, 225, 270, 315, 359, 1):
        q = q_from_axis_angle(up, -math.radians(turn_cw))       # CW dari atas = rotasi -Y
        y = yc.yaw_deg(q)
        check(f"putar CW {turn_cw} deg -> yaw", abs(ang_diff(y, turn_cw)) < 1e-6, f"{y:.3f}")
    # independen dari orientasi lokal q_ref (frame lokal miring), rotasi dilakukan di frame dunia
    qr = q_from_axis_angle([1, 2, 3], 0.7)
    yc2 = YawCalculator(CalibrationData(q_ref=qr, axis=np.array([0.0, -1.0, 0.0]), mode="world"))
    for turn in (30, 90, 200, 300):
        q = q_mul(q_from_axis_angle(up, -math.radians(turn)), qr)
        check(f"frame lokal sembarang, CW {turn}", abs(ang_diff(yc2.yaw_deg(q), turn)) < 1e-6, f"{yc2.yaw_deg(q):.3f}")
    # mode 'body': q dibaca sebaliknya (q_ref^-1 * q) -> verifikasi harus memilihnya
    qr2 = q_from_axis_angle([0, 0, 1], 0.9)
    qt = q_mul(qr2, q_from_axis_angle(up, -math.radians(90)))    # rotasi 90 CW di frame dunia pada inversnya
    qt_inv = q_conj(qt)
    qr_inv = q_conj(qr2)
    vr = verify_from_turn(qr_inv, qt_inv)
    check("verify: konvensi terdeteksi, 90 deg", vr["ok"] and abs(ang_diff(vr["turn_deg"], 90)) < 1e-3, vr["msg"])
    vr2 = verify_from_turn(qr2, q_mul(q_from_axis_angle(up, -math.radians(90)), qr2))
    check("verify: mode world, belok kanan = sumbu -Y",
          vr2["ok"] and vr2["mode"] == "world" and vr2["axis_y"] < 0, vr2["msg"])
    # NaN / invalid
    for bad in ([np.nan, 0, 0, 1], [0, 0, 0, 0], [1, 2, 3], None, [0, 0, 0, 5]):
        check(f"quaternion tidak valid {bad}", yc.yaw_deg(bad) is None)
    # klasifikasi batas
    cl = DirectionClassifier()
    cases = {0: 0, 22.4: 0, 22.6: 1, 44.9: 1, 67.4: 1, 67.6: 2, 90: 2, 180: 4, 270: 6, 337.4: 7, 337.6: 0, 359.9: 0}
    for yv, exp in cases.items():
        check(f"sektor({yv}) = {LABELS[exp]}", DirectionClassifier.sector(yv) == exp)
    # hysteresis: yaw berfluktuasi di sekitar batas 22.5 tidak boleh berkedip
    cl = DirectionClassifier(5.0)
    idxs = [cl.update(22.5 + rng.uniform(-3, 3)) for _ in range(500)]
    flips = sum(1 for a, b in zip(idxs, idxs[1:]) if a != b)
    check("hysteresis di batas 22.5", flips <= 1, f"flips={flips}")
    cl = DirectionClassifier(5.0)
    idxs = [cl.update(wrap360(0.0 + rng.uniform(-3, 3))) for _ in range(500)]
    check("hysteresis di batas 0/360 (FRONT)", len(set(idxs)) == 1, f"label={set(idxs)}")
    # smoothing melewati 0/360
    sm = CircularSmoother(0.15)
    out = [sm.update(wrap360(rng.normal(0, 4)), i / 30.0) for i in range(300)]
    dev = max(abs(ang_diff(o, 0.0)) for o in out)
    check("smoothing di sekitar 0/360 tanpa lompatan 180", dev < 15, f"dev maks={dev:.1f}")
    # putaran penuh CW dengan noise 3 deg, lewat pipeline tracker
    trk = BodyOrientationTracker()
    seq = []
    for i in range(0, 600):
        t = i / 30.0
        yaw_true = (360.0 * t / 20.0) % 360.0                    # 1 putaran per 20 detik
        q = q_from_axis_angle(up, -math.radians(yaw_true + rng.normal(0, 3)))
        r = trk.update(t, True, q, yc)
        seq.append(r.idx)
    tr = [seq[0]] + [b for a, b in zip(seq, seq[1:]) if a != b]
    fwd = all((b - a) % 8 == 1 for a, b in zip(tr, tr[1:]))
    check("putaran penuh noise 3 deg: urutan label maju tanpa bolak-balik", fwd, "urutan=" + ">".join(map(str, tr)))
    # tracking hilang
    trk = BodyOrientationTracker(hold_s=0.5, reset_s=1.0)
    q0 = q_from_axis_angle(up, -math.radians(90))
    for i in range(10):
        trk.update(i / 30.0, True, q0, yc)
    r_hold = trk.update(0.4, False, q0, yc)
    r_lost = trk.update(1.2, False, q0, yc)
    check("hilang <0.5s -> HOLD", r_hold.status == "HOLD" and r_hold.label == "KANAN")
    check("hilang >0.5s -> LOST", r_lost.status == "LOST" and r_lost.label is None)
    check("circ_mean_std melewati 0/360", abs(ang_diff(circ_mean_std([359, 1, 358, 2])[0], 0)) < 1.0)

    # ---- mode geometri (skeleton sintetis; frame kamera: x kanan, y atas, z ke belakang)
    idxg = {"LEFT_SHOULDER": 0, "RIGHT_SHOULDER": 1, "LEFT_HIP": 2, "RIGHT_HIP": 3, "NECK": 4, "NOSE": 5}

    def make_kp(yaw, Rw, tw, nose_front=True):
        f = np.array([-math.sin(math.radians(yaw)), math.cos(math.radians(yaw))])   # hadap, (x,z) kamera
        rr = np.array([-f[1], f[0]])                                                # kanan badan
        c0 = np.array([0.0, -3.0])
        kp = np.full((6, 3), np.nan)

        def put(i, off_r, off_f, y):
            xz = c0 + off_r * rr + off_f * f
            kp[i] = Rw @ np.array([xz[0], y, xz[1]]) + tw
        put(0, -0.19, 0, 1.4); put(1, 0.19, 0, 1.4); put(2, -0.12, 0, 0.9); put(3, 0.12, 0, 0.9)
        put(4, 0, 0, 1.45); put(5, 0, 0.08 if nose_front else -0.08, 1.6)
        return kp

    ca, sa = math.cos(math.radians(30)), math.sin(math.radians(30))
    Rrot = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
    for nm, Rw, tw in (("kamera identitas", np.eye(3), np.zeros(3)),
                       ("kamera diputar 30 deg + bergeser", Rrot, np.array([1.0, 0.5, -2.0]))):
        errs = []
        for yt in range(0, 360, 15):
            g = geometry_yaw_deg(make_kp(yt, Rw, tw), idxg, Rw, tw)
            errs.append(999.0 if g is None else abs(ang_diff(g[0], yt)))
        check(f"geometri: yaw 0..345 step 15, {nm}", max(errs) < 1e-6, f"galat maks={max(errs):.2e}")
    g0 = geometry_yaw_deg(make_kp(0, np.eye(3), np.zeros(3)), idxg, np.eye(3), np.zeros(3))
    g90 = geometry_yaw_deg(make_kp(90, np.eye(3), np.zeros(3)), idxg, np.eye(3), np.zeros(3))
    check("geometri: menghadap kamera = 0, putar kanan 90 = 90", abs(ang_diff(g0[0], 0)) < 1e-6 and abs(g90[0] - 90) < 1e-6)
    kpn = make_kp(0, np.eye(3), np.zeros(3)); kpn[[0, 1, 2, 3]] = np.nan
    check("geometri: bahu & pinggul hilang -> None", geometry_yaw_deg(kpn, idxg, np.eye(3), np.zeros(3)) is None)
    check("geometri: hidung bertentangan -> None (tidak menebak)",
          geometry_yaw_deg(make_kp(0, np.eye(3), np.zeros(3), nose_front=False), idxg, np.eye(3), np.zeros(3)) is None)
    kpn2 = make_kp(40, np.eye(3), np.zeros(3)); kpn2[0] = np.nan
    gh = geometry_yaw_deg(kpn2, idxg, np.eye(3), np.zeros(3))
    check("geometri: hanya pinggul tersedia masih benar", gh is not None and abs(ang_diff(gh[0], 40)) < 1e-6)
    trk = BodyOrientationTracker()
    res = [trk.update_yaw(i / 30.0, True, v) for i, v in enumerate([10, 12, None])]
    check("update_yaw: nilai None -> HOLD", res[2].status == "HOLD")
    print("\nSELFTEST (matematika murni, bukan hasil kamera): " + ("SEMUA LULUS" if ok_all else "ADA YANG GAGAL"))
    return 0 if ok_all else 1


# =====================================================================================================
# [6] ADAPTER PyZED + MAIN
# =====================================================================================================
def enum_by_name(enum_cls, name, what):
    m = getattr(enum_cls, name, None)
    if m is None:
        sys.exit(f"{what} '{name}' tidak ada di SDK ini. Tersedia: {sorted(n for n in dir(enum_cls) if n.isupper())}")
    return m


def ename(x) -> str:
    return getattr(x, "name", str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="uji matematika murni tanpa kamera")
    ap.add_argument("--resolution", default="HD720")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--depth-mode", default="auto", help="auto = NEURAL_LIGHT > NEURAL > PERFORMANCE (yang ada di SDK)")
    ap.add_argument("--model", default="medium", choices=["fast", "medium", "accurate"])
    ap.add_argument("--svo", default="", help="opsional: putar ulang file SVO")
    ap.add_argument("--calib-file", default="orientation_calib.json")
    ap.add_argument("--out-prefix", default="orientation_test")
    ap.add_argument("--tau", type=float, default=0.15, help="konstanta waktu smoothing (detik)")
    ap.add_argument("--margin", type=float, default=5.0, help="hysteresis label (derajat)")
    ap.add_argument("--display-width", type=int, default=1280)
    ap.add_argument("--source", default="geometry", choices=["geometry", "quaternion"],
                    help="geometry = dari bahu/pinggul 3D, otomatis tanpa kalibrasi (default); "
                         "quaternion = global_root_orientation, butuh kalibrasi c lalu v")
    ap.add_argument("--bw", action="store_true", help="tampilan hitam-putih minimalis (default: berwarna)")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())

    import cv2
    import pyzed.sl as sl

    # ---- resolve indeks BODY_38 berdasarkan nama
    idx: Dict[str, int] = {}
    missing_req = []
    for n in NAMES_NEEDED + NAMES_OPTIONAL + ("LEFT_EYE", "RIGHT_EYE"):
        m = getattr(sl.BODY_38_PARTS, n, None)
        if m is None:
            (missing_req if n in NAMES_NEEDED else []).append(n)
            continue
        idx[n] = int(getattr(m, "value", m))
    if missing_req:
        sys.exit(f"Nama keypoint wajib tidak ada: {missing_req}. Tersedia: "
                 f"{sorted(n for n in dir(sl.BODY_38_PARTS) if n.isupper())}")

    zed = sl.Camera()
    init = sl.InitParameters()
    if args.svo:
        init.set_from_svo_file(args.svo)
    init.camera_resolution = enum_by_name(sl.RESOLUTION, args.resolution, "Resolusi")
    init.camera_fps = args.fps
    dm = args.depth_mode
    if dm == "auto":
        dm = next((n for n in ("NEURAL_LIGHT", "NEURAL", "PERFORMANCE") if hasattr(sl.DEPTH_MODE, n)), "PERFORMANCE")
    init.depth_mode = enum_by_name(sl.DEPTH_MODE, dm, "Depth mode")
    print(f"[info] depth mode: {dm}")
    init.coordinate_units = sl.UNIT.METER
    init.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
    err = zed.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        sys.exit(f"Gagal membuka kamera: {err}")

    pt = sl.PositionalTrackingParameters()      # wajib agar keluaran 3D dapat dalam frame WORLD
    pt.enable_pose_smoothing = False
    if zed.enable_positional_tracking(pt) != sl.ERROR_CODE.SUCCESS:
        zed.close(); sys.exit("enable_positional_tracking gagal")
    bt = sl.BodyTrackingParameters()
    bt.detection_model = enum_by_name(sl.BODY_TRACKING_MODEL, {"fast": "HUMAN_BODY_FAST", "medium": "HUMAN_BODY_MEDIUM",
                                                               "accurate": "HUMAN_BODY_ACCURATE"}[args.model], "Model")
    bt.body_format = sl.BODY_FORMAT.BODY_38
    bt.enable_tracking = True
    bt.enable_body_fitting = True
    bt.enable_segmentation = False
    if zed.enable_body_tracking(bt) != sl.ERROR_CODE.SUCCESS:
        zed.close(); sys.exit("enable_body_tracking gagal")

    rt = sl.RuntimeParameters()
    rt.measure3D_reference_frame = sl.REFERENCE_FRAME.WORLD
    brt = sl.BodyTrackingRuntimeParameters()
    brt.detection_confidence_threshold = 40

    projector = None
    try:
        cc = zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
        projector = Projector(cc.fx, cc.fy, cc.cx, cc.cy)
    except Exception as e:
        print(f"[info] intrinsik tidak terbaca ({e}); panah di video dinonaktifkan, kompas tetap tampil")

    calib = CalibrationData()
    if os.path.exists(args.calib_file):
        try:
            with open(args.calib_file) as f:
                calib = CalibrationData.from_json(json.load(f))
            print(f"[info] kalibrasi dimuat dari {args.calib_file} (verified={calib.verified})")
        except Exception as e:
            print(f"[info] gagal memuat kalibrasi: {e}")
    yawc = YawCalculator(calib)
    calibrator = Calibrator(args.calib_file, calib)
    tester = OrientationTester(args.out_prefix)
    use_geo = args.source == "geometry"
    geocal = GeoOffsetCalibrator(args.calib_file, calib)
    print(f"[info] sumber yaw: {'GEOMETRI 3D (otomatis)' if use_geo else 'QUATERNION (butuh kalibrasi c, v)'}")
    vis = Visualizer(idx, bw=args.bw)
    msg_t: Dict[str, float] = {}
    trackers: Dict[int, BodyOrientationTracker] = {}
    primary: Optional[int] = None

    bodies, image, pose = sl.Bodies(), sl.Mat(), sl.Pose()
    win = "Human Orientation"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    fps, t_fps, n_fps = 0.0, time.monotonic(), 0
    try:
        while True:
            e = zed.grab(rt)
            if e != sl.ERROR_CODE.SUCCESS:
                if e == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
                    break
                continue
            try:
                t = zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_milliseconds() / 1000.0
            except Exception:
                t = time.monotonic()
            zed.retrieve_bodies(bodies, brt)
            zed.retrieve_image(image, sl.VIEW.LEFT)
            pstate = ename(zed.get_position(pose, sl.REFERENCE_FRAME.WORLD))
            R = np.array(pose.get_rotation_matrix().r, dtype=float)
            tr = np.array(pose.get_translation().get(), dtype=float)

            frame = vis.to_gray(image.get_data())
            ok_bodies = [b for b in bodies.body_list if ename(b.tracking_state) == "OK"]
            ids_now = {int(b.id) for b in bodies.body_list}
            if primary not in {int(b.id) for b in ok_bodies}:
                primary = int(max(ok_bodies, key=lambda b: float(b.confidence)).id) if ok_bodies else None

            results: Dict[int, OrientationResult] = {}
            geo_now: Dict[int, Optional[tuple]] = {}
            for b in bodies.body_list:
                bid = int(b.id)
                trk = trackers.setdefault(bid, BodyOrientationTracker(tau_s=args.tau, margin_deg=args.margin))
                ok_b = ename(b.tracking_state) == "OK" and pstate == "OK"
                if use_geo:
                    g = geometry_yaw_deg(np.array(b.keypoint, dtype=float), idx, R, tr)
                    geo_now[bid] = g
                    results[bid] = trk.update_yaw(t, ok_b, None if g is None else wrap360(g[0] - calib.geo_offset_deg))
                else:
                    q = np.array(b.global_root_orientation, dtype=float)
                    results[bid] = trk.update(t, ok_b, q, yawc)
            for gone in [k for k in trackers if k not in ids_now]:
                if t - (trackers[gone].last_ok_t or -1e9) > 5.0:
                    del trackers[gone]

            prim_res = results.get(primary) if primary is not None else None
            if primary is not None:
                pb = next(b for b in ok_bodies if int(b.id) == primary)
                kp = np.array(pb.keypoint, dtype=float)
                if use_geo:
                    if geocal.active:
                        g = geo_now.get(primary)
                        geocal.feed(t, None if g is None else g[0])
                elif calibrator.active:
                    calibrator.feed(t, np.array(pb.global_root_orientation, dtype=float),
                                    facing_xz_from_body(kp, idx))
                tester.feed(t, primary, prim_res if prim_res else OrientationResult())
            else:
                if use_geo:
                    if geocal.active:
                        geocal.feed(t, None)
                elif calibrator.active:
                    calibrator.feed(t, None, None)
                tester.feed(t, None, OrientationResult())

            # ---- gambar (minimalis: hanya arah dan sudut)
            for b in bodies.body_list:
                bid = int(b.id)
                r = results[bid]
                pts = vis.skeleton(frame, np.array(b.keypoint_2d, dtype=float), np.array(b.keypoint_confidence, dtype=float))
                anchor = pts.get("NECK") or pts.get("NOSE")
                if anchor is not None and r.yaw is not None:
                    vis.text(frame, f"{r.label}  {r.yaw:.0f} derajat", (anchor[0] - 40, max(anchor[1] - 40, 20)), 0.7, 2)

            now = time.monotonic()
            if prim_res is None:
                l1 = "Tidak ada orang terdeteksi"
            elif prim_res.yaw is None:
                l1 = "Arah: tidak terbaca"
            else:
                l1 = f"ARAH: {prim_res.label}   {prim_res.yaw:.0f} derajat"
                if prim_res.status == "HOLD":
                    l1 += "   (menahan nilai terakhir)"
            lines = [l1]
            if not use_geo:
                if calib.q_ref is None:
                    lines.append("Kalibrasi belum: hadap depan lalu tekan c")
                elif not calib.verified:
                    lines.append("Putar 90 derajat ke kanan badan lalu tekan v")
            for m in (calibrator.message, geocal.message, tester.message):
                if m:
                    first = msg_t.setdefault(m, now)
                    if now - first < 8.0:
                        lines.append(m)
            lines += tester.instruction()
            vis.panel(frame, lines[:6])

            if frame.shape[1] > args.display_width:
                s = args.display_width / frame.shape[1]
                frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            cv2.imshow(win, frame)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            elif k == ord("c"):
                if use_geo:
                    geocal.start(t)
                else:
                    calibrator.start("front", t)
            elif k == ord("v"):
                if use_geo:
                    geocal.message = "Mode geometri tidak butuh v."
                else:
                    calibrator.start("turn", t)
            elif k == ord("t"):
                if (not use_geo) and (calib.q_ref is None or not calib.verified):
                    tester.message = "Kalibrasi + verifikasi dulu (c lalu v) sebelum uji."
                else:
                    tester.start_8dir()
            elif k == ord(" "):
                tester.space(t)
            elif k == ord("w"):
                if (not use_geo) and (calib.q_ref is None or not calib.verified):
                    tester.message = "Kalibrasi + verifikasi dulu (c lalu v) sebelum uji."
                else:
                    tester.toggle_wrap(t)
            elif k == ord("x"):
                if use_geo:
                    calib.geo_offset_deg = 0.0
                    geocal.message = "Offset direset: 0 deg = menghadap kamera."
                    geocal.save()
                else:
                    calibrator.clear()
            elif k == ord("p") and primary is not None:
                pb = next(b for b in ok_bodies if int(b.id) == primary)
                q = q_valid(np.array(pb.global_root_orientation, dtype=float))
                if q is None:
                    print("[probe] quaternion tidak valid")
                else:
                    print(f"[probe] q[xyzw]={np.round(q, 4)}")
                    for nm, ax in (("X", [1, 0, 0]), ("Y", [0, 1, 0]), ("Z", [0, 0, 1])):
                        print(f"[probe] sumbu lokal {nm}: q*v -> {np.round(q_rotate(q, ax), 3)}   "
                              f"q^-1*v -> {np.round(q_rotate(q_conj(q), ax), 3)}")
    finally:
        cv2.destroyAllWindows()
        zed.disable_body_tracking()
        zed.disable_positional_tracking()
        zed.close()


if __name__ == "__main__":
    main()
