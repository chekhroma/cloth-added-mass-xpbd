# One-pass streaming Lucas-Kanade motion extraction for hanging-fabric video
import os
import re
import sys
import time
import argparse

sys.dont_write_bytecode = True
PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
LOCK = os.path.join(PROJECT, "stage0", "H1", "lock")

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out-dir", default=None)
ap.add_argument("--manifest", default=None)
ap.add_argument("--work", default=os.path.join(PROJECT, "_work", "h1_extract_v4"))
args = ap.parse_args()

def _under_project(p):
    return os.path.abspath(p).lower().startswith(PROJECT.lower())

URL_RE = {
    "canon": re.compile(r"^https://data\.csail\.mit\.edu/vidmag/VisualVibrometry/fabrics/Canon6DOct25/(id_(\d+)_silence_1_R\.MOV)$"),
    "pg": re.compile(r"^https://data\.csail\.mit\.edu/vidmag/VisualVibrometry/fabrics/pointGrayOct25/(ID(\d+)_silence1_L(?:_[0-9-]+)?\.avi)$"),
}
NAME_RE = {"canon": re.compile(r"^(id_(\d+)_silence_1_R\.MOV)$"), "pg": re.compile(r"^(ID(\d+)_silence1_L(?:_[0-9-]+)?\.avi)$")}
SRC = args.src
IS_URL = SRC.lower().startswith("http")
cam = vid = fname = None
for c, rx in (URL_RE if IS_URL else NAME_RE).items():
    m = rx.match(SRC if IS_URL else os.path.basename(SRC))
    if m:
        cam, fname, vid = c, m.group(1), int(m.group(2))
if cam is None:
    sys.exit("REFUSED: --src is not a Visual Vibrometry silence clip (Canon id_<k>_silence_1_R.MOV / PG ID<k>_silence1_L_*.avi): " + SRC)
if not IS_URL:
    SRC = os.path.abspath(SRC)
    if not os.path.isfile(SRC):
        sys.exit("REFUSED: local source must be an existing file inside " + PROJECT)
MODE = "stream" if IS_URL else "local"
OUT_DIR = args.out_dir or os.path.join(PROJECT, "data", "derived", "H1", "v4_stream" if IS_URL else "v4_local")
MANIFEST = args.manifest or os.path.join(HERE, "stream_manifest.csv" if IS_URL else "local_manifest.csv")
RUNS = os.path.join(HERE, "runs")
WORK = args.work
for p in (OUT_DIR, MANIFEST, RUNS, WORK):
    pass
for d_ in (OUT_DIR, os.path.join(OUT_DIR, "packets"), RUNS, WORK, os.path.join(WORK, "_mplconfig")):
    os.makedirs(d_, exist_ok=True)
for _k in ("TEMP", "TMP", "TMPDIR"):
    os.environ[_k] = WORK
os.environ["MPLCONFIGDIR"] = os.path.join(WORK, "_mplconfig")

import io
import csv
import json
import shutil
import struct
import hashlib
import threading
import subprocess
import tempfile
import urllib.request
import urllib.error
import http.client
from fractions import Fraction
from datetime import datetime, timezone
tempfile.tempdir = WORK
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"
CANON_HW = (540, 960)
PG_HW_ALLOWED = ((600, 800), (680, 800))
FS_CANON = 30000.0 / 1001.0
FS_PG_NOMINAL = 500000.0 / 8333.0
UA = {"User-Agent": "cloth-added-mass-xpbd/1.1"}
CHUNK = 1 << 20
HEAD_BYTES = 4 << 20
VV_N, VV_FMAX = 150, 15.0
OUT_NPZ = os.path.join(OUT_DIR, f"motion_{cam}_{vid}.npz")
TAG = f"h1x_{cam}_{vid}_{MODE}"
FMT = "mov" if cam == "canon" else "avi"

def utcnow():
    return datetime.now(timezone.utc).isoformat()

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest().upper()

def check_out(p):
    ap_ = os.path.abspath(p)
    if not ap_.lower().startswith(PROJECT.lower()):
        raise RuntimeError("refusing to write outside the project folder: " + ap_)
    return ap_

def _conv(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, bytes):
        return o.decode("utf-8", "replace")
    raise TypeError(type(o))

def save_json(obj, path):
    with open(check_out(path), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_conv, ensure_ascii=False)
    return path

if os.path.exists(OUT_NPZ):
    sys.exit("REFUSED: output exists (nothing is overwritten or deleted): " + OUT_NPZ)
free = shutil.disk_usage(OUT_DIR).free
if free < (2 << 30):
    sys.exit(f"REFUSED: less than 2 GiB free on the output drive ({free} B)")

_lock = json.load(open(os.path.join(LOCK, "lock.json"), encoding="utf-8"))
H1_LIB_SHA = sha256_file(os.path.join(LOCK, "h1_lib.py"))
if H1_LIB_SHA != _lock["sha256"]["h1_lib.py"] or sha256_file(os.path.join(LOCK, "h1_settings.json")) != _lock["sha256"]["h1_settings.json"]:
    sys.exit("REFUSED: h1_lib.py / h1_settings.json differ from stage0/H1/lock/lock.json")
sys.path.insert(0, LOCK)
import h1_lib as HL
S_H1 = json.load(open(os.path.join(LOCK, "h1_settings.json"), encoding="utf-8"))
WRAPPER_SHA = sha256_file(os.path.abspath(__file__))

def url_chunks(url, st, stop):
    pos = 0
    total = None
    tries = 0
    st["resumes"] = []
    while True:
        hdr = dict(UA)
        if pos > 0:
            hdr["Range"] = f"bytes={pos}-"
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=120)
            h = dict(r.headers.items())
            if pos == 0:
                st["status"] = r.status
                st["headers"] = h
                st["utc_start"] = utcnow()
                total = int(h["Content-Length"])
                st["content_length"] = total
            else:
                cr = h.get("Content-Range", "")
                if r.status != 206 or not cr.startswith(f"bytes {pos}-"):
                    raise RuntimeError(f"resume refused: status {r.status}, Content-Range {cr!r}")
                if h.get("ETag") != st["headers"].get("ETag") or h.get("Last-Modified") != st["headers"].get("Last-Modified"):
                    raise RuntimeError("ETag/Last-Modified changed between resumes: " + repr((h.get("ETag"), h.get("Last-Modified"))))
                st["resumes"][-1]["resumed_status"] = r.status
            while True:
                if stop.is_set():
                    r.close()
                    return
                b = r.read(CHUNK)
                if not b:
                    break
                pos += len(b)
                yield b
            r.close()
            if pos >= total:
                st["utc_end"] = utcnow()
                return
            raise IOError(f"short body: {pos} of {total}")
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError, IOError, OSError) as e:
            tries += 1
            st["resumes"].append({"offset": pos, "error": repr(e)[:300], "utc": utcnow()})
            if tries > 30:
                raise
            time.sleep(min(60, 3 * tries))

def file_chunks(path, st, stop):
    st["status"] = None
    st["headers"] = {}
    st["resumes"] = []
    st["utc_start"] = utcnow()
    st["content_length"] = os.path.getsize(path)
    with open(path, "rb") as f:
        while not stop.is_set():
            b = f.read(CHUNK)
            if not b:
                break
            yield b
    st["utc_end"] = utcnow()

def _drain(stream, sink):
    try:
        while True:
            b = stream.read(1 << 16)
            if not b:
                break
            sink.append(b)
    except Exception as e:
        sink.append(("drain error " + repr(e)).encode())

FFPROBE_PACKETS = ["-v", "error", "-select_streams", "v:0", "-show_packets", "-show_data_hash", "MD5",
                   "-show_entries", "packet=pts,dts,duration,size,flags,data_hash", "-of", "json"]

def head_layout(hb, fmt):
    out = []
    try:
        if fmt == "mov":
            off = 0
            while off + 8 <= len(hb) and len(out) < 8:
                size, typ = struct.unpack(">I4s", hb[off:off + 8])
                if size == 1 and off + 16 <= len(hb):
                    size = struct.unpack(">Q", hb[off + 8:off + 16])[0]
                out.append(dict(offset=off, size=int(size), type=typ.decode("latin1")))
                if size < 8:
                    break
                off += size
            types = [a["type"] for a in out]
            ok = "moov" in types and (("mdat" not in types) or types.index("moov") < types.index("mdat"))
        else:
            riff, sz, form = struct.unpack("<4sI4s", hb[:12])
            out.append(dict(offset=0, id=riff.decode("latin1"), size=int(sz), form=form.decode("latin1")))
            off = 12
            while off + 12 <= len(hb) and len(out) < 8:
                cid, csz = struct.unpack("<4sI", hb[off:off + 8])
                dd = dict(offset=off, id=cid.decode("latin1"), size=int(csz))
                if cid == b"LIST":
                    dd["list_type"] = hb[off + 8:off + 12].decode("latin1")
                out.append(dd)
                off += 8 + csz + (csz & 1)
            ok = riff == b"RIFF" and form == b"AVI " and len(out) > 1 and out[1].get("list_type") == "hdrl"
    except Exception as e:
        return dict(ok=False, error=repr(e)[:200], items=out)
    return dict(ok=bool(ok), items=out)

def probe_head(hb, fmt):
    r = subprocess.run([FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json", "-f", fmt, "-i", "pipe:0"],
                       input=hb, capture_output=True, timeout=300)
    try:
        meta = json.loads(r.stdout.decode("utf-8", "replace") or "{}")
    except Exception:
        meta = {}
    streams = []
    for s in meta.get("streams", []):
        keep_ = {k: s.get(k) for k in ("index", "codec_type", "codec_name", "codec_tag_string", "profile", "width", "height",
                                        "pix_fmt", "color_range", "color_space", "r_frame_rate", "avg_frame_rate",
                                        "time_base", "start_time", "duration", "nb_frames", "sample_rate", "channels",
                                        "channel_layout", "sample_fmt", "bits_per_sample", "bit_rate", "field_order",
                                        "has_b_frames")}
        keep_["tags"] = s.get("tags", {})
        streams.append(keep_)
    fmt_ = {k: meta.get("format", {}).get(k) for k in ("format_name", "start_time", "duration", "size", "bit_rate")}
    fmt_["tags"] = meta.get("format", {}).get("tags", {})
    return {"returncode": r.returncode, "stderr": r.stderr.decode("utf-8", "replace")[-2000:], "format": fmt_, "streams": streams}

class OnePassStream:

    def __init__(self, src, fmt, st):
        self.src, self.fmt, self.st = src, fmt, st
        self.stop = threading.Event()
        self.chunks = url_chunks(src, st, self.stop) if src.lower().startswith("http") else file_chunks(src, st, self.stop)
        self.head = []
        nb = 0
        for b in self.chunks:
            self.head.append(b)
            nb += len(b)
            if nb >= HEAD_BYTES:
                break
        hb = b"".join(self.head)
        st["head_bytes_probed"] = len(hb)
        st["head_layout"] = head_layout(hb, fmt)
        st["head_probe"] = probe_head(hb, fmt)
        vs = [s for s in st["head_probe"]["streams"] if s.get("codec_type") == "video"]
        self.video = vs[0] if vs else None

    def frames(self, h, w, scale):
        st = self.st
        cmd = [FFMPEG, "-v", "error", "-f", self.fmt, "-i", "pipe:0", "-map", "0:v:0"]
        if scale:
            cmd += ["-vf", f"scale={w}:{h}:flags=area"]
        cmd += ["-fps_mode", "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "-"]
        st["ffmpeg_cmd"] = cmd
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=h * w * 4)
        ff_err = []
        t_err = threading.Thread(target=_drain, args=(p.stderr, ff_err), daemon=True)
        t_err.start()
        pcmd = [FFPROBE] + FFPROBE_PACKETS + ["-f", self.fmt, "-i", "pipe:0"]
        st["ffprobe_cmd"] = pcmd
        probe = subprocess.Popen(pcmd, stdout=subprocess.PIPE, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        pr_out, pr_err = [], []
        tpo = threading.Thread(target=_drain, args=(probe.stdout, pr_out), daemon=True)
        tpe = threading.Thread(target=_drain, args=(probe.stderr, pr_err), daemon=True)
        tpo.start(); tpe.start()
        sinks = [["ffmpeg", p, True], ["ffprobe", probe, True]]
        hs = hashlib.sha256()
        fst = {"bytes": 0, "error": None, "broken": {}}
        head = self.head
        self.head = None

        def feeder():
            try:
                def all_chunks():
                    for b in head:
                        yield b
                    for b in self.chunks:
                        yield b
                for b in all_chunks():
                    hs.update(b)
                    fst["bytes"] += len(b)
                    for s in sinks:
                        if s[2]:
                            try:
                                s[1].stdin.write(b)
                            except (BrokenPipeError, OSError) as e:
                                s[2] = False
                                fst["broken"][s[0]] = {"at_byte": fst["bytes"], "error": repr(e)[:200]}
            except Exception as e:
                fst["error"] = repr(e)[:500]
            finally:
                for s in sinks:
                    try:
                        s[1].stdin.close()
                    except Exception:
                        pass

        tf = threading.Thread(target=feeder, daemon=True)
        tf.start()
        n = h * w
        nfr = 0
        complete = False
        try:
            while True:
                b = p.stdout.read(n)
                if len(b) < n:
                    st["trailing_bytes"] = len(b)
                    break
                nfr += 1
                yield np.frombuffer(b, np.uint8).reshape(h, w)
            complete = True
        finally:
            if not complete:
                self.stop.set()
            try:
                p.stdout.close()
            except Exception:
                pass
            if p.poll() is None and not complete:
                p.kill()
            tf.join()
            p.wait()
            t_err.join(timeout=30)
            if not complete and probe.poll() is None:
                probe.kill()
            probe.wait()
            tpo.join(timeout=120); tpe.join(timeout=30)
            st["frames_yielded"] = nfr
            st["ffmpeg_returncode"] = p.returncode
            st["ffmpeg_stderr"] = b"".join(x for x in ff_err if isinstance(x, bytes)).decode("utf-8", "replace")[-4000:]
            st["bytes_read"] = fst["bytes"]
            st["sha256"] = hs.hexdigest().upper()
            st["feeder_error"] = fst["error"]
            st["sink_broken"] = fst["broken"]
            st["complete_body"] = (fst["error"] is None and fst["bytes"] == st.get("content_length"))
            st["stopped_early"] = not complete
            st["ffprobe_returncode"] = probe.returncode
            st["ffprobe_stderr"] = b"".join(pr_err).decode("utf-8", "replace")[-4000:]
            try:
                st["packets"] = json.loads(b"".join(pr_out).decode("utf-8"))["packets"]
            except Exception as e:
                st["packets"] = None
                st["packets_error"] = repr(e)[:300]

def packet_timing(packets, time_base):
    tb = float(Fraction(time_base))
    pts = np.array([int(q["pts"]) for q in packets], dtype=np.int64)
    dts = np.array([int(q.get("dts", q["pts"])) for q in packets], dtype=np.int64)
    dur = np.array([int(q.get("duration", 0) or 0) for q in packets], dtype=np.int64)
    size = np.array([int(q["size"]) for q in packets], dtype=np.int64)
    key = np.array(["K" in q.get("flags", "") for q in packets])
    md5 = [q.get("data_hash", "") for q in packets]
    ps = np.sort(pts)
    d = np.diff(ps)
    med = np.median(d)
    kidx = np.nonzero(key)[0]
    gop = np.diff(kidx) if len(kidx) > 1 else np.array([])
    gaps = np.nonzero(d > 1.5 * med)[0]
    return {
        "time_base": time_base,
        "n_packets": int(len(pts)),
        "pts_unique": bool(len(np.unique(pts)) == len(pts)),
        "decode_order_monotonic_pts": bool(np.all(np.diff(pts) > 0)),
        "dts_monotonic": bool(np.all(np.diff(dts) > 0)),
        "pts_step_ticks_unique": {str(int(u)): int(c) for u, c in zip(*np.unique(d, return_counts=True))},
        "packet_duration_ticks_unique": {str(int(u)): int(c) for u, c in zip(*np.unique(dur, return_counts=True))},
        "pts_step_median_ticks": int(med),
        "n_irregular_steps": int(np.sum(d != med)),
        "n_gaps_gt_1p5_median": int(len(gaps)),
        "gaps": [{"after_packet_sorted_index": int(g), "step_ticks": int(d[g]), "missing_frames_est": float(d[g] / med - 1)}
                 for g in gaps[:50]],
        "pts_step_seconds_mean": float(d.mean() * tb),
        "pts_step_seconds_std": float(d.std() * tb),
        "pts_step_seconds_min": float(d.min() * tb),
        "pts_step_seconds_max": float(d.max() * tb),
        "fps_from_pts": float(1.0 / (d.mean() * tb)),
        "first_pts_s": float(ps[0] * tb),
        "last_pts_s": float(ps[-1] * tb),
        "duration_s_from_pts": float((ps[-1] - ps[0] + med) * tb),
        "duration_s_n_times_step": float(len(pts) * d.mean() * tb),
        "n_keyframes": int(key.sum()),
        "gop_lengths_unique": {str(int(u)): int(c) for u, c in zip(*np.unique(gop, return_counts=True))} if len(gop) else {},
        "all_intra": bool(key.all()),
        "packets_identical_to_previous": int(sum(1 for a, b in zip(md5[:-1], md5[1:]) if a == b)),
        "packets_duplicate_any": int(len(md5) - len(set(md5))),
        "packet_size_min": int(size.min()), "packet_size_median": float(np.median(size)), "packet_size_max": int(size.max()),
        "packet_bytes_total": int(size.sum()),
    }

def write_packets_csv(packets, path):
    with open(check_out(path), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["pts", "dts", "duration", "size", "flags", "md5"])
        for q in packets:
            wr.writerow([q.get("pts"), q.get("dts"), q.get("duration"), q.get("size"), q.get("flags"), q.get("data_hash", "")])

V4 = dict(topleft=[], absdiff=[], satfrac=[], prev=None, lmin_t=[], rms_t=[], jxx=None, jyy=None, jxy=None, rms=None)

def v4_pass1(fr):
    FRAMES.append(fr)
    if cam == "pg":
        V4["topleft"].append(fr[0, :16].copy())
    f32 = fr.astype(np.float32)
    if V4["prev"] is not None:
        V4["absdiff"].append(float(np.abs(f32 - V4["prev"]).mean()))
    V4["prev"] = f32
    V4["satfrac"].append(float(np.count_nonzero(fr >= 250)) / fr.size)

def pmean_(a, ps, ny_, nx_):
    return a[:ny_ * ps, :nx_ * ps].reshape(ny_, ps, nx_, ps).mean(axis=(1, 3)).ravel()

def v4_pass2(I, ps, ny_, nx_):
    Iy, Ix = np.gradient(I)
    jxx = pmean_(Ix * Ix, ps, ny_, nx_); jyy = pmean_(Iy * Iy, ps, ny_, nx_); jxy = pmean_(Ix * Iy, ps, ny_, nx_)
    m1 = pmean_(I, ps, ny_, nx_); m2 = pmean_(I * I, ps, ny_, nx_)
    rms = np.sqrt(np.maximum(m2.astype(np.float64) - m1.astype(np.float64) ** 2, 0.0))
    if V4["jxx"] is None:
        V4["jxx"] = np.zeros(jxx.size); V4["jyy"] = np.zeros(jxx.size); V4["jxy"] = np.zeros(jxx.size); V4["rms"] = np.zeros(jxx.size)
    V4["jxx"] += jxx; V4["jyy"] += jyy; V4["jxy"] += jxy; V4["rms"] += rms
    tr, df = 0.5 * (jxx + jyy), np.sqrt(0.25 * (jxx - jyy) ** 2 + jxy ** 2)
    V4["lmin_t"].append((tr - df).astype(np.float32))
    V4["rms_t"].append(rms.astype(np.float32))

def eig2(a, b, c):
    tr, df = 0.5 * (a + b), np.sqrt(0.25 * (a - b) ** 2 + c ** 2)
    return tr - df, tr + df

def vv_spectrum(dk, fs):
    T = dk.shape[0]
    x = dk.astype(np.float64)
    x -= x.mean(axis=0, keepdims=True)
    F = np.fft.rfft(x, axis=0)
    psd = (F.real ** 2 + F.imag ** 2).sum(axis=2) * (2.0 / (fs * T))
    psd[0] *= 0.5
    if T % 2 == 0:
        psd[-1] *= 0.5
    fgrid = np.fft.rfftfreq(T, 1.0 / fs)
    sd_hz = VV_FMAX / (2.0 * (VV_N - 1))
    psd_s = gaussian_filter1d(psd, sd_hz / (fs / T), axis=0, mode="reflect", truncate=6.0)
    f150 = np.linspace(0.0, VV_FMAX, VV_N)
    fq = np.minimum(f150, fgrid[-1])
    i0 = np.clip(np.searchsorted(fgrid, fq, side="right") - 1, 0, len(fgrid) - 2)
    wgt = (fq - fgrid[i0]) / (fgrid[i0 + 1] - fgrid[i0])
    spec = psd_s[i0] * (1.0 - wgt)[:, None] + psd_s[i0 + 1] * wgt[:, None]
    allm = spec.mean(axis=1)
    return dict(patch=spec.T.astype(np.float32), all=allm, all_norm=allm / allm.sum(), f=f150, sd_hz=sd_hz,
                above_nyq=f150 > fgrid[-1])

st = {}
t0 = time.time()
ONE = OnePassStream(SRC, FMT, st)
vstream = ONE.video or {}
if cam == "pg":
    hw_pg = (int(vstream.get("height") or 0), int(vstream.get("width") or 0))
    if hw_pg not in PG_HW_ALLOWED:
        ONE.stop.set()
        sys.exit(f"REFUSED: unexpected Point Grey frame size {hw_pg} from the header probe")
else:
    if (int(vstream.get("width") or 0), int(vstream.get("height") or 0)) != (1920, 1080):
        ONE.stop.set()
        sys.exit(f"REFUSED: unexpected Canon frame size {(vstream.get('width'), vstream.get('height'))}")
if not st["head_layout"]["ok"]:
    ONE.stop.set()
    sys.exit("REFUSED: container head not streamable from a pipe: " + json.dumps(st["head_layout"])[:500])
FRAMES = []
if cam == "pg":
    path, (H, W), scale, PS = SRC, hw_pg, False, 20
else:
    path, (H, W), scale, PS = SRC, CANON_HW, True, 16

s1 = np.zeros((H, W)); s2 = np.zeros((H, W)); n = 0
bright = []
for fr in ONE.frames(H, W, scale):
    f = fr.astype(np.float64)
    s1 += f; s2 += f * f; n += 1
    bright.append(f.mean())
    v4_pass1(fr)
mean = s1 / n
std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0))
t1 = time.time()
print(TAG, "pass 1 (stream)", n, "frames", round(t1 - t0, 1), "s", st.get("sha256"), "complete:", st.get("complete_body"), flush=True)

R = gaussian_filter(mean, 1.0)
Ry, Rx = np.gradient(R)
ny, nx = H // PS, W // PS
Hc, Wc = ny * PS, nx * PS

def patches(a):
    return a[:Hc, :Wc].reshape(ny, PS, nx, PS).transpose(0, 2, 1, 3).reshape(ny * nx, PS * PS)

A = np.stack([-patches(Rx), -patches(Ry), patches(R), np.ones((ny * nx, PS * PS))], axis=2)
NM = np.einsum("pni,pnj->pij", A, A)
Sxx = NM[:, 0, 0] / PS ** 2; Syy = NM[:, 1, 1] / PS ** 2; Sxy = NM[:, 0, 1] / PS ** 2
ridge = 0.05 * PS ** 2
NMr = NM.copy()
NMr[:, 0, 0] += ridge; NMr[:, 1, 1] += ridge
NMr[:, 2, 2] += 1e-3 * PS ** 2; NMr[:, 3, 3] += 1e-6 * PS ** 2

Minv = np.linalg.solve(NMr, np.transpose(A, (0, 2, 1)))
Minv = Minv.astype(np.float32)
Rp = patches(R).astype(np.float32)
pmean = patches(mean).mean(axis=1)
psat = (patches(mean) > 250).mean(axis=1)
cy = (np.arange(ny) * PS + PS / 2.0)
cx = (np.arange(nx) * PS + PS / 2.0)
CY, CX = np.meshgrid(cy, cx, indexing="ij")

P = ny * nx
d = np.zeros((n, P, 2), np.float32)
ac = np.zeros((n, P, 2), np.float32)
k = 0
for fr in FRAMES:
    if k >= n:
        break
    I = gaussian_filter(fr.astype(np.float32), 1.0)
    b = patches(I) - Rp
    th = np.einsum("pin,pn->pi", Minv, b)
    d[k] = th[:, :2]
    ac[k] = th[:, 2:]
    v4_pass2(I, PS, ny, nx)
    k += 1
t2 = time.time()
assert k == n, (k, n)

lam_max = 0.5 * (Sxx + Syy) + np.sqrt(0.25 * (Sxx - Syy) ** 2 + Sxy ** 2)
keep = np.nonzero(lam_max >= 0.5)[0]
del FRAMES
print(TAG, "pass 2 (RAM)", k, "frames", round(t2 - t1, 1), "s; kept patches", len(keep), "of", P, flush=True)

packets = st.pop("packets", None)
timing = None
if packets:
    tb_ = (vstream.get("time_base") or ("1/30000" if cam == "canon" else "8333/500000"))
    timing = packet_timing(packets, tb_)
fs_canon = None
if cam == "canon" and timing is not None and timing["n_packets"] > 1:
    pts_ = sorted(int(q["pts"]) for q in packets)
    fs_canon = float(1 / (Fraction(timing["time_base"]) * Fraction(pts_[-1] - pts_[0], len(pts_) - 1)))
hdr_nb = vstream.get("nb_frames")
checks = dict(
    complete_body=bool(st.get("complete_body")),
    bytes_equal_content_length=bool(st.get("bytes_read") == st.get("content_length")),
    ffmpeg_rc0=st.get("ffmpeg_returncode") == 0,
    ffprobe_rc0=st.get("ffprobe_returncode") == 0,
    no_broken_sink=not st.get("sink_broken"),
    no_feeder_error=st.get("feeder_error") is None,
    no_trailing_bytes=st.get("trailing_bytes", 0) == 0,
    packets_parsed=timing is not None,
    frames_equal_packets=bool(timing is not None and n == timing["n_packets"]),
    frames_gt_0=n > 0,
)
warnings_ = dict(
    frames_equal_header_nb_frames=(None if hdr_nb in (None, "", "N/A") else bool(int(hdr_nb) == n)),
    ffmpeg_stderr_empty=not st.get("ffmpeg_stderr"),
    ffprobe_stderr_empty=not st.get("ffprobe_stderr"),
    http_resumes=len(st.get("resumes", [])),
)
ok_all = all(checks.values())
pgfs = None
if cam == "pg" and n > 2:
    tl_arr = np.array(V4["topleft"], np.uint8)
    pgfs = HL.pg_fs_from_topleft(tl_arr)
    pgfs["ok"] = HL.pg_fs_check(pgfs, S_H1) and pgfs["n_frames"] == n
absdiff = np.array(V4["absdiff"], np.float32)
n_dup = int(np.sum(absdiff == 0))

info = dict(tag=TAG, cam=cam, vid=vid, mode=MODE, source=SRC, file_name=fname, utc_done=utcnow(),
            wrapper=os.path.abspath(__file__), wrapper_sha256=WRAPPER_SHA, h1_lib_sha256=H1_LIB_SHA,
            n_frames=n, H=H, W=W, patch=PS, n_patches=P, n_kept=len(keep),
            pass1_stream_s=t1 - t0, pass2_ram_s=t2 - t1, stream=st, packet_timing=timing,
            fs_canon_from_pts=fs_canon, pg_fs_embedded=pgfs, n_duplicate_decoded_frames=n_dup,
            integrity_checks=checks, integrity_ok=bool(ok_all), warnings=warnings_)
json_path = os.path.join(RUNS, TAG + ".json")

def manifest_row(status, npz_sha=None, npz_path=None):
    hdr = st.get("headers") or {}
    row = dict(utc=utcnow(), status=status, mode=MODE, cam=cam, id=vid, file=fname, src=SRC,
               http_status=st.get("status"), content_length=st.get("content_length"), bytes=st.get("bytes_read"),
               sha256=st.get("sha256"), etag=hdr.get("ETag"), last_modified=hdr.get("Last-Modified"),
               content_type=hdr.get("Content-Type"), server_date=hdr.get("Date"),
               headers_json=json.dumps(hdr, ensure_ascii=False), http_resumes=len(st.get("resumes", [])),
               frames=n, packets=(timing or {}).get("n_packets"), header_nb_frames=hdr_nb,
               fps_container_pts=(timing or {}).get("fps_from_pts"), fs_canon_saved=fs_canon,
               fps_embedded_px2=(pgfs or {}).get("fps_px2"), fps_embedded_px1=(pgfs or {}).get("fps_px1"),
               pg_timebase_ok=(pgfs or {}).get("ok"), pg_frac_double_interval=(pgfs or {}).get("frac_double"),
               pts_gaps_gt_1p5=(timing or {}).get("n_gaps_gt_1p5_median"), pts_irregular_steps=(timing or {}).get("n_irregular_steps"),
               duplicate_decoded_frames=n_dup, H=H, W=W, n_kept=len(keep),
               ffmpeg_rc=st.get("ffmpeg_returncode"), ffprobe_rc=st.get("ffprobe_returncode"),
               integrity_ok=bool(ok_all), failed_checks=";".join(k_ for k_, v in checks.items() if not v),
               utc_start=st.get("utc_start"), utc_end=st.get("utc_end"), wall_s=round(time.time() - t0, 1),
               npz=npz_path, npz_sha256=npz_sha, wrapper_sha256=WRAPPER_SHA, run_json=json_path)
    new = not os.path.exists(MANIFEST)
    with open(check_out(MANIFEST), "a", newline="", encoding="utf-8") as fo:
        wr = csv.DictWriter(fo, fieldnames=list(row.keys()))
        if new:
            wr.writeheader()
        wr.writerow(row)

if packets:
    write_packets_csv(packets, os.path.join(OUT_DIR, "packets", f"packets_{fname}.csv"))
if not ok_all:
    info["status"] = "FAIL"
    save_json(info, json_path)
    manifest_row("FAIL")
    print(TAG, "INTEGRITY FAIL:", [k_ for k_, v in checks.items() if not v], "-> no npz written", flush=True)
    sys.exit(3)

Tn = n
lmin_t = np.stack(V4["lmin_t"])
rms_t = np.stack(V4["rms_t"])
tex_lmin_med_t = np.median(lmin_t[:, keep], axis=1).astype(np.float32)
tex_rms_med_t = np.median(rms_t[:, keep], axis=1).astype(np.float32)
del lmin_t, rms_t
jxx, jyy, jxy = V4["jxx"] / Tn, V4["jyy"] / Tn, V4["jxy"] / Tn
fl_min, fl_max = eig2(jxx, jyy, jxy)
ml_min, ml_max = eig2(Sxx, Syy, Sxy)
mean_rms = patches(mean).std(axis=1)
if cam == "canon":
    fs_spec = fs_canon
    fs_src = "Canon container rate from packet pts (exact rational)"
elif pgfs is not None and pgfs["ok"]:
    fs_spec = float(pgfs["fps_px2"])
    fs_src = "Point Grey embedded timestamp (h1_lib.pg_fs_from_topleft fps_px2; pg_fs_check passed)"
else:
    fs_spec = FS_PG_NOMINAL
    fs_src = "Point Grey nominal 500000/8333 (embedded-timestamp check FAILED)"
vv = vv_spectrum(d[:, keep, :], fs_spec)

extra = dict(
    v4_absdiff=absdiff, v4_satfrac=np.array(V4["satfrac"], np.float32),
    v4_tex_mean_lmin=ml_min, v4_tex_mean_lmax=ml_max, v4_tex_mean_rms=mean_rms,
    v4_tex_frame_jxx=jxx, v4_tex_frame_jyy=jyy, v4_tex_frame_jxy=jxy,
    v4_tex_frame_lmin=fl_min, v4_tex_frame_lmax=fl_max, v4_tex_frame_rms=V4["rms"] / Tn,
    v4_tex_lmin_med_t=tex_lmin_med_t, v4_tex_rms_med_t=tex_rms_med_t,
    v4_vvspec_patch=vv["patch"], v4_vvspec_all=vv["all"], v4_vvspec_all_norm=vv["all_norm"], v4_vvspec_f=vv["f"],
    v4_vvspec_fs=np.float64(fs_spec), v4_vvspec_sd_hz=np.float64(vv["sd_hz"]), v4_vvspec_above_nyquist=vv["above_nyq"],
    v4_vvspec_fs_source=np.array(fs_src),
    v4_src_name=np.array(fname), v4_src_sha256=np.array(st["sha256"]), v4_src_bytes=np.int64(st["bytes_read"]),
    v4_wrapper_sha256=np.array(WRAPPER_SHA), v4_h1_lib_sha256=np.array(H1_LIB_SHA),
)
if cam == "pg":
    extra["topleft"] = np.array(V4["topleft"], np.uint8)
    extra["v4_pg_fs_px2"] = np.float64(pgfs["fps_px2"])
    extra["v4_pg_fs_px1"] = np.float64(pgfs["fps_px1"])
    extra["v4_pg_fs_ok"] = np.bool_(pgfs["ok"])
else:
    extra["fs"] = np.float64(fs_canon)

fn = check_out(OUT_NPZ)
tmp_fn = check_out(os.path.join(OUT_DIR, f".partial_motion_{cam}_{vid}.npz"))
if os.path.exists(tmp_fn):
    sys.exit("REFUSED: stale partial file exists (not deleted): " + tmp_fn)
np.savez_compressed(tmp_fn, d=d[:, keep, :], keep=keep, gain_med=np.median(ac[:, :, 0], axis=1),
                    off_med=np.median(ac[:, :, 1], axis=1), Sxx=Sxx, Syy=Syy, Sxy=Sxy, cy=CY.ravel(), cx=CX.ravel(),
                    pmean=pmean, psat=psat, mean=mean.astype(np.float32), std=std.astype(np.float32),
                    bright=np.array(bright), ps=PS, ny=ny, nx=nx, **extra)
os.replace(tmp_fn, fn)
npz_sha = sha256_file(fn)
nan_counts = {k_: int(np.size(v) - np.count_nonzero(np.isfinite(v))) for k_, v in extra.items()
              if isinstance(v, np.ndarray) and v.dtype.kind == "f"}
info.update(status="OK", out=fn, npz_sha256=npz_sha, npz_bytes=os.path.getsize(fn),
            v4_shapes={k_: list(np.shape(v)) for k_, v in extra.items()}, v4_nonfinite_counts=nan_counts,
            vvspec_fs=fs_spec, vvspec_fs_source=fs_src, total_s=time.time() - t0)
save_json(info, json_path)
manifest_row("OK", npz_sha, fn)
print(TAG, "OK", n, "frames", round(time.time() - t0, 1), "s ->", fn, npz_sha, flush=True)
