"""
Lesen radiometrischer FLIR-JPEG-Dateien (FFF-Daten im APP1-Segment)
und Umrechnung der Rohwerte in Temperaturen.

Die Struktur folgt der öffentlichen Dokumentation von ExifTool (FLIR.pm),
die Temperaturberechnung der bekannten Planck-/Atmosphären-Formel
(u. a. Thermimage, R-Paket).

Übernommen aus Wärmebild-Studio MK1, damit beide Programme dieselben Temperaturen zeigen.
"""
from __future__ import annotations

import io
import math
import struct
import datetime as _dt
from dataclasses import dataclass, field, asdict

import numpy as np
from PIL import Image

# FFF-Record-Typen
REC_RAWDATA = 0x01
REC_EMBEDDED = 0x0E
REC_CAMERAINFO = 0x20
REC_MEASINFO = 0x21
REC_PALETTE = 0x22

MEAS_TYPES = {1: "spot", 2: "box", 3: "ellipse", 4: "line"}


class FlirError(Exception):
    pass


@dataclass
class ObjectParams:
    """Objektparameter (wie in FLIR Thermal Studio)."""
    emissivity: float = 0.95
    distance: float = 1.0            # m
    refl_temp: float = 20.0          # °C reflektierte scheinbare Temperatur
    atm_temp: float = 20.0           # °C Atmosphärentemperatur
    humidity: float = 0.5            # 0..1
    ext_optics_temp: float = 20.0    # °C externe Optik / IR-Fenster
    ext_optics_trans: float = 1.0    # 0..1

    def copy(self) -> "ObjectParams":
        return ObjectParams(**asdict(self))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ObjectParams":
        p = cls()
        for k, v in (d or {}).items():
            if hasattr(p, k):
                setattr(p, k, float(v))
        return p


@dataclass
class CameraMeasurement:
    kind: str
    params: list
    label: str = ""


@dataclass
class FlirImage:
    path: str
    raw: np.ndarray                      # uint16, H x W
    planck_r1: float
    planck_r2: float
    planck_b: float
    planck_f: float
    planck_o: float
    atm_a1: float = 0.006569
    atm_a2: float = 0.012620
    atm_b1: float = -0.002276
    atm_b2: float = -0.006670
    atm_x: float = 1.9
    params: ObjectParams = field(default_factory=ObjectParams)
    camera: dict = field(default_factory=dict)
    taken: _dt.datetime | None = None
    visual: Image.Image | None = None     # eingebettetes Digitalfoto
    display: Image.Image | None = None    # Haupt-JPEG (wie von der Kamera angezeigt)
    camera_measurements: list = field(default_factory=list)

    @property
    def width(self) -> int:
        return int(self.raw.shape[1])

    @property
    def height(self) -> int:
        return int(self.raw.shape[0])

    # ------------------------------------------------------------ Umrechnung
    def _raw_from_temp(self, t_c: float) -> float:
        return self.planck_r1 / (self.planck_r2 * (math.exp(self.planck_b / (t_c + 273.15)) - self.planck_f)) - self.planck_o

    def temperatures(self, p: ObjectParams | None = None, raw: np.ndarray | None = None) -> np.ndarray:
        """Rohwerte -> Temperatur in °C (float32)."""
        p = p or self.params
        raw = self.raw if raw is None else raw
        e = max(min(float(p.emissivity), 1.0), 0.01)
        irt = max(min(float(p.ext_optics_trans), 1.0), 0.01)
        od = max(float(p.distance), 0.0)
        rh = max(min(float(p.humidity), 1.0), 0.0)
        ta = float(p.atm_temp)

        h2o = rh * math.exp(1.5587 + 0.06939 * ta - 0.00027816 * ta ** 2 + 0.00000068455 * ta ** 3)
        sq = math.sqrt(h2o)
        d = math.sqrt(od / 2.0)
        tau1 = self.atm_x * math.exp(-d * (self.atm_a1 + self.atm_b1 * sq)) + \
            (1 - self.atm_x) * math.exp(-d * (self.atm_a2 + self.atm_b2 * sq))
        tau2 = tau1
        emiss_wind = 1 - irt
        refl_wind = 0.0

        raw_refl1 = self._raw_from_temp(p.refl_temp)
        raw_refl1_attn = (1 - e) / e * raw_refl1
        raw_atm1 = self._raw_from_temp(ta)
        raw_atm1_attn = (1 - tau1) / e / tau1 * raw_atm1
        raw_wind = self._raw_from_temp(p.ext_optics_temp)
        raw_wind_attn = emiss_wind / e / tau1 / irt * raw_wind
        raw_refl2_attn = refl_wind / e / tau1 / irt * raw_refl1
        raw_atm2_attn = (1 - tau2) / e / tau1 / irt / tau2 * raw_atm1

        r = raw.astype(np.float64)
        raw_obj = r / e / tau1 / irt / tau2 - raw_atm1_attn - raw_atm2_attn - raw_wind_attn - raw_refl1_attn - raw_refl2_attn
        with np.errstate(divide="ignore", invalid="ignore"):
            arg = self.planck_r1 / (self.planck_r2 * (raw_obj + self.planck_o)) + self.planck_f
            arg = np.where(arg > 1.0000001, arg, 1.0000001)
            t = self.planck_b / np.log(arg) - 273.15
        t = np.nan_to_num(t, nan=-273.15, posinf=2000.0, neginf=-273.15)
        return t.astype(np.float32)


# ======================================================================
# JPEG / FFF lesen
# ======================================================================
def _jpeg_flir_chunks(data: bytes) -> bytes:
    if data[:2] != b"\xff\xd8":
        raise FlirError("Keine JPEG-Datei")
    pos = 2
    chunks: dict[int, bytes] = {}
    total = None
    n = len(data)
    while pos + 4 <= n:
        if data[pos] != 0xFF:
            pos += 1
            continue
        marker = data[pos + 1]
        if marker == 0xFF:
            pos += 1
            continue
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            pos += 2
            continue
        if marker in (0xD9, 0xDA):   # EOI / Start of Scan -> Ende der Header
            break
        seglen = struct.unpack(">H", data[pos + 2:pos + 4])[0]
        seg = data[pos + 4:pos + 2 + seglen]
        if marker == 0xE1 and seg[:5] == b"FLIR\x00" and len(seg) >= 8:
            num = seg[6]
            tot = seg[7] + 1
            total = total or tot
            chunks[num] = chunks.get(num, b"") + seg[8:]
        pos += 2 + seglen
    if not chunks:
        raise FlirError("Keine radiometrischen FLIR-Daten gefunden (kein FLIR-APP1-Segment)")
    return b"".join(chunks[k] for k in sorted(chunks))


def _bo16(rec: bytes) -> str:
    """Byte-Reihenfolge anhand des ersten int16u bestimmen (Wert < 0x100 => korrekt)."""
    v = struct.unpack("<H", rec[:2])[0]
    return "<" if v < 0x100 else ">"


def _f(rec, off, bo):
    if off + 4 > len(rec):
        return None
    return struct.unpack(bo + "f", rec[off:off + 4])[0]


def _s(rec, off, size):
    if off + size > len(rec):
        return ""
    raw = rec[off:off + size].split(b"\x00", 1)[0]
    try:
        return raw.decode("latin-1").strip()
    except Exception:
        return ""


def _parse_fff(fff: bytes) -> dict:
    if fff[:4] not in (b"FFF\x00", b"AFF\x00"):
        raise FlirError("Ungültiger FFF-Header")
    bo = ">"
    ver = struct.unpack(">I", fff[0x14:0x18])[0]
    if not (100 <= ver < 200):
        bo = "<"
    dir_off = struct.unpack(bo + "I", fff[0x18:0x1C])[0]
    num = struct.unpack(bo + "I", fff[0x1C:0x20])[0]
    recs = {}
    for i in range(min(num, 1024)):
        e = dir_off + i * 0x20
        if e + 0x20 > len(fff):
            break
        rtype = struct.unpack(bo + "H", fff[e:e + 2])[0]
        if rtype == 0:
            continue
        roff = struct.unpack(bo + "I", fff[e + 0x0C:e + 0x10])[0]
        rlen = struct.unpack(bo + "I", fff[e + 0x10:e + 0x14])[0]
        if roff + rlen > len(fff):
            rlen = max(0, len(fff) - roff)
        recs.setdefault(rtype, fff[roff:roff + rlen])
    return recs


def _decode_raw(rec: bytes, camera: dict) -> np.ndarray:
    bo = _bo16(rec)
    w, h = struct.unpack(bo + "HH", rec[2:6])
    payload = rec[0x20:]
    if payload[:8] == b"\x89PNG\r\n\x1a\n":
        im = Image.open(io.BytesIO(payload))
        im.load()
        arr = np.array(im)
        if arr.dtype != np.uint16:
            arr = arr.astype(np.uint16)
        swapped = arr.byteswap()
        # FLIR speichert die 16-bit-Werte im PNG meist byte-vertauscht.
        med = camera.get("raw_median")
        if med:
            a = abs(float(np.median(arr)) - med)
            b = abs(float(np.median(swapped)) - med)
            arr = arr if a < b else swapped
        else:
            arr = swapped
        return arr
    if payload[:3] == b"\xff\xd8\xff":
        raise FlirError("JPEG-komprimierte Rohdaten werden nicht unterstützt")
    if len(payload) < w * h * 2:
        raise FlirError("Rohdaten unvollständig")
    dt = np.dtype(bo + "u2")
    arr = np.frombuffer(payload[:w * h * 2], dtype=dt).reshape(h, w)
    return arr.astype(np.uint16)


def _parse_camera(rec: bytes) -> dict:
    bo = _bo16(rec)
    c = {"bo": bo}
    c["emissivity"] = _f(rec, 0x20, bo)
    c["distance"] = _f(rec, 0x24, bo)
    c["refl_temp_k"] = _f(rec, 0x28, bo)
    c["atm_temp_k"] = _f(rec, 0x2C, bo)
    c["window_temp_k"] = _f(rec, 0x30, bo)
    c["window_trans"] = _f(rec, 0x34, bo)
    rh = _f(rec, 0x3C, bo)
    if rh is not None and rh > 2:
        rh /= 100.0
    c["humidity"] = rh
    c["r1"] = _f(rec, 0x58, bo)
    c["b"] = _f(rec, 0x5C, bo)
    c["f"] = _f(rec, 0x60, bo)
    c["a1"] = _f(rec, 0x70, bo)
    c["a2"] = _f(rec, 0x74, bo)
    c["b1"] = _f(rec, 0x78, bo)
    c["b2"] = _f(rec, 0x7C, bo)
    c["x"] = _f(rec, 0x80, bo)
    c["range_max_k"] = _f(rec, 0x90, bo)
    c["range_min_k"] = _f(rec, 0x94, bo)
    c["model"] = _s(rec, 0xD4, 32)
    c["part"] = _s(rec, 0xF4, 16)
    c["serial"] = _s(rec, 0x104, 16)
    c["software"] = _s(rec, 0x114, 16)
    c["lens"] = _s(rec, 0x170, 32)
    c["fov"] = _f(rec, 0x1B4, bo)
    if len(rec) >= 0x310:
        c["o"] = struct.unpack(bo + "i", rec[0x308:0x30C])[0]
        c["r2"] = _f(rec, 0x30C, bo)
    if len(rec) >= 0x33E:
        c["raw_median"] = struct.unpack(bo + "H", rec[0x338:0x33A])[0]
        c["raw_range"] = struct.unpack(bo + "H", rec[0x33C:0x33E])[0]
    if len(rec) >= 0x38E:
        try:
            tm, ms = struct.unpack(bo + "II", rec[0x384:0x38C])
            tz = struct.unpack(bo + "h", rec[0x38C:0x38E])[0]
            if tm > 0:
                tzinfo = _dt.timezone(_dt.timedelta(minutes=-tz))
                c["taken"] = _dt.datetime.fromtimestamp(tm, _dt.timezone.utc).astimezone(tzinfo) \
                    + _dt.timedelta(milliseconds=ms & 0xFFFF)
        except Exception:
            pass
    if len(rec) >= 0x460:
        c["focus_distance"] = _f(rec, 0x45C, bo)
    return c


def _parse_measinfo(rec: bytes) -> list:
    out = []
    if len(rec) < 14:
        return out
    bo = _bo16(rec)
    pos = 12
    end = len(rec)
    while pos + 2 <= end:
        rlen = struct.unpack(bo + "H", rec[pos:pos + 2])[0]
        if rlen < 0x28 or pos + rlen > end:
            break
        clen = struct.unpack(bo + "H", rec[pos + 4:pos + 6])[0]
        mtype = struct.unpack(bo + "H", rec[pos + 0x0A:pos + 0x0C])[0]
        if pos + 0x24 + clen > end:
            break
        n = clen // 2
        params = list(struct.unpack(bo + "%dh" % n, rec[pos + 0x24:pos + 0x24 + 2 * n])) if n else []
        label_chars = []
        p = pos + 0x24 + clen
        while p < pos + rlen - 1:
            ch = struct.unpack(bo + "H", rec[p:p + 2])[0]
            if ch < 0x20 or ch > 0x2FFF:
                break
            label_chars.append(chr(ch))
            p += 2
        if mtype in MEAS_TYPES:
            out.append(CameraMeasurement(MEAS_TYPES[mtype], params, "".join(label_chars)))
        pos += rlen
    return out


def _parse_embedded(rec: bytes) -> Image.Image | None:
    payload = rec[0x20:]
    if payload[:3] == b"\xff\xd8\xff" or payload[:8] == b"\x89PNG\r\n\x1a\n":
        try:
            im = Image.open(io.BytesIO(payload))
            im.load()
            return im.convert("RGB")
        except Exception:
            return None
    return None


def _num(v, default):
    try:
        if v is None or not math.isfinite(float(v)):
            return default
        return float(v)
    except Exception:
        return default


def load_flir(path: str) -> FlirImage:
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:4] in (b"FFF\x00", b"AFF\x00"):
        fff = data
        display = None
    else:
        fff = _jpeg_flir_chunks(data)
        try:
            display = Image.open(io.BytesIO(data))
            display.load()
            display = display.convert("RGB")
        except Exception:
            display = None
    recs = _parse_fff(fff)
    if REC_RAWDATA not in recs:
        raise FlirError("Datei enthält keine Wärmebild-Rohdaten")
    if REC_CAMERAINFO not in recs:
        raise FlirError("Datei enthält keine Kalibrierdaten (CameraInfo)")
    cam = _parse_camera(recs[REC_CAMERAINFO])
    raw = _decode_raw(recs[REC_RAWDATA], cam)

    for k in ("r1", "b", "f"):
        if not cam.get(k):
            raise FlirError("Kalibrierdaten (Planck-Konstanten) fehlen")
    params = ObjectParams(
        emissivity=_num(cam.get("emissivity"), 0.95),
        distance=_num(cam.get("distance"), 1.0),
        refl_temp=_num(cam.get("refl_temp_k"), 293.15) - 273.15,
        atm_temp=_num(cam.get("atm_temp_k"), 293.15) - 273.15,
        humidity=_num(cam.get("humidity"), 0.5),
        ext_optics_temp=_num(cam.get("window_temp_k"), 293.15) - 273.15,
        ext_optics_trans=_num(cam.get("window_trans"), 1.0),
    )
    if not (0.01 <= params.emissivity <= 1.0):
        params.emissivity = 0.95
    if not (0.01 <= params.ext_optics_trans <= 1.0):
        params.ext_optics_trans = 1.0

    img = FlirImage(
        path=path, raw=raw,
        planck_r1=float(cam["r1"]), planck_r2=_num(cam.get("r2"), 1.0),
        planck_b=float(cam["b"]), planck_f=float(cam["f"]),
        planck_o=_num(cam.get("o"), 0.0),
        atm_a1=_num(cam.get("a1"), 0.006569), atm_a2=_num(cam.get("a2"), 0.012620),
        atm_b1=_num(cam.get("b1"), -0.002276), atm_b2=_num(cam.get("b2"), -0.006670),
        atm_x=_num(cam.get("x"), 1.9),
        params=params, camera=cam, taken=cam.get("taken"),
        display=display,
    )
    if REC_EMBEDDED in recs:
        img.visual = _parse_embedded(recs[REC_EMBEDDED])
    if REC_MEASINFO in recs:
        try:
            img.camera_measurements = _parse_measinfo(recs[REC_MEASINFO])
        except Exception:
            img.camera_measurements = []
    return img


def is_flir_file(path: str) -> bool:
    try:
        with open(path, "rb") as fh:
            head = fh.read(65536 * 4)
        if head[:4] in (b"FFF\x00", b"AFF\x00"):
            return True
        return b"FLIR\x00" in head
    except Exception:
        return False
