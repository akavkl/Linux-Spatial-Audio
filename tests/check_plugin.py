"""Check the v2 plugins through their C ABI against generate.py's reference maths.

The plugin is pointed at private config files (SPATIAL_AUDIO_CONFIG /
SPATIAL_AUDIO_SETTINGS), so the user's real settings are never touched. For
standard and random layouts (with angle overrides and LFE gain), every input
is fed on its own and the plugin's effective gain matrix is measured and
compared with generate.py's bed_matrix (master) or scene_matrix
(master_decoder). Also checked: matched channels bit-exact, the limiter
(never above its threshold, one gain for all outputs), the crossfade shape
when the configuration changes, and the Applied/latency ports. The HRTF disk
cache (M7) is checked across separate processes (`--cache-child` runs one
plugin instance for the parent and reports back); every run uses a private
cache directory (SPATIAL_AUDIO_CACHE). --bench adds
the time per 1024-sample run() call; pin it to a P-core with taskset
(P-cores are CPUs 0-7 on this machine).

usage: python3 -I tests/check_plugin.py <plugin .so> [--bench]
"""
import ctypes as C
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import generate as g  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
if not args:
    sys.exit(__doc__)
SO, BENCH = args[0], "--bench" in sys.argv
print("plugin: %s" % SO)

TMP = tempfile.mkdtemp(prefix="spatial-audio-check-")
ACTIVE, SETTINGS = os.path.join(TMP, "active"), os.path.join(TMP, "settings.ini")
os.environ["SPATIAL_AUDIO_CONFIG"] = ACTIVE
os.environ["SPATIAL_AUDIO_SETTINGS"] = SETTINGS
os.environ["XDG_RUNTIME_DIR"] = TMP
CACHE_CHILD = "--cache-child" in sys.argv
if not CACHE_CHILD:
    os.environ["SPATIAL_AUDIO_CACHE"] = os.path.join(TMP, "cache")
RATE = 48000
THR = 10 ** (-0.5 / 20)


class Hint(C.Structure):
    _fields_ = [("hint", C.c_int), ("lo", C.c_float), ("hi", C.c_float)]


class Desc(C.Structure):
    pass


Desc._fields_ = [
    ("UniqueID", C.c_ulong), ("Label", C.c_char_p), ("Properties", C.c_int),
    ("Name", C.c_char_p), ("Maker", C.c_char_p), ("Copyright", C.c_char_p),
    ("PortCount", C.c_ulong), ("PortDescriptors", C.POINTER(C.c_int)),
    ("PortNames", C.POINTER(C.c_char_p)), ("PortRangeHints", C.POINTER(Hint)),
    ("ImplementationData", C.c_void_p),
    ("instantiate", C.CFUNCTYPE(C.c_void_p, C.POINTER(Desc), C.c_ulong)),
    ("connect_port", C.CFUNCTYPE(None, C.c_void_p, C.c_ulong, C.POINTER(C.c_float))),
    ("activate", C.CFUNCTYPE(None, C.c_void_p)),
    ("run", C.CFUNCTYPE(None, C.c_void_p, C.c_ulong)),
    ("run_adding", C.c_void_p), ("set_run_adding_gain", C.c_void_p),
    ("deactivate", C.c_void_p),
    ("cleanup", C.CFUNCTYPE(None, C.c_void_p)),
]

lib = C.CDLL(SO)
lib.ladspa_descriptor.restype = C.POINTER(Desc)
descs, i = {}, 0
while lib.ladspa_descriptor(i):
    p = lib.ladspa_descriptor(i)
    descs[p.contents.Label.decode()] = p
    i += 1
assert set(descs) == {"master", "master_decoder", "master_objects"}, descs.keys()

AIN, AOUT, CIN, COUT = 0x9, 0xA, 0x5, 0x6
OUTS = [("Out %s" % n, AOUT) for n in g.NAMES]
CTRL = [("Serial", CIN), ("Applied", COUT), ("latency", COUT)]


def ports_of(d):
    d = d.contents
    return [(d.PortNames[k].decode(), d.PortDescriptors[k]) for k in range(d.PortCount)]


assert ports_of(descs["master"]) == [("In %s" % n, AIN) for n in g.NAMES] + OUTS + CTRL
assert ports_of(descs["master_decoder"]) == [("ACN %d" % c, AIN) for c in range(g.NCH)] + OUTS + CTRL
OBJ_CTRL = ["X", "Y", "Z", "Gain", "Ramp", "Distance", "Commit"]
assert ports_of(descs["master_objects"]) == ([("Object %d" % k, AIN) for k in range(1, 65)] + OUTS + CTRL
                                             + [("%s %d" % (c, k), CIN) for k in range(1, 65) for c in OBJ_CTRL])
print("descriptors: labels, port names and kinds OK")


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


SERIAL = [0]


def configure(positions, angles=None, lfe_gain_db=0.0, mode="passthrough", extra=(), headroom=False, rates=None):
    """Write both config files with a fresh serial; returns the serial."""
    SERIAL[0] += 1
    with open(ACTIVE + ".tmp", "w") as f:
        f.write("[spatial-audio-active]\nserial=%d\ndevice=check\npositions=%s\ntype=speakers\n"
                % (SERIAL[0], ",".join(positions)))
        if rates:
            f.write("allowed_rates=%s\n" % ",".join(map(str, rates)))
    os.replace(ACTIVE + ".tmp", ACTIVE)
    lines = ["[global]", "mode = %s" % mode, "lfe_gain_db = %r" % lfe_gain_db]
    if angles:
        lines.append("angles = " + ", ".join("%s:%r:%r" % (n, a, e) for n, (a, e) in angles.items()))
    lines += list(extra)
    if not headroom:
        # Mechanism checks measure the designs; the beds' headroom has its own check.
        lines.append("test_no_headroom = 1")
    with open(SETTINGS + ".tmp", "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(SETTINGS + ".tmp", SETTINGS)
    return SERIAL[0]


MAXN = 8192


class Inst:
    def __init__(self, label, rate=None):
        self.d = descs[label]
        self.h = self.d.contents.instantiate(self.d, rate or RATE)
        assert self.h
        self.n_in = g.NPOS if label == "master" else g.NCH
        self.ins = [(C.c_float * MAXN)() for _ in range(self.n_in)]
        self.outs = [(C.c_float * MAXN)() for _ in range(g.NPOS)]
        # Serial, Applied, latency, then master_objects' 7 controls per object
        self.ctrl = [C.c_float(0.0) for _ in range(self.d.contents.PortCount - self.n_in - g.NPOS)]
        for k in range(64 if label == "master_objects" else 0):
            self.ctrl[3 + 7 * k + 3].value = 1.0   # gain (the LADSPA default; ports start at what the host sets)
        cp = self.d.contents.connect_port
        for k, b in enumerate(self.ins + self.outs):
            cp(self.h, k, b)
        for k, c in enumerate(self.ctrl):
            cp(self.h, self.n_in + g.NPOS + k, C.cast(C.pointer(c), C.POINTER(C.c_float)))
        self.d.contents.activate(self.h)

    def run(self, n):
        self.d.contents.run(self.h, n)

    def silence(self, n=MAXN):
        for b in self.ins:
            C.memset(b, 0, 4 * n)

    def apply(self, serial):
        """Bump Serial and run until the new design is rendered and its crossfade is over."""
        self.ctrl[0].value = float(serial)
        self.silence(1024)
        start = time.time()
        while int(self.ctrl[1].value) != serial:
            assert time.time() - start < 60, "serial %d never applied" % serial
            self.run(1024)
            time.sleep(0.002)
        self.run(1024)      # the 20 ms crossfade (960 samples) is over after one more block

    def free(self):
        self.d.contents.cleanup(self.h)


# --cache-child RATE RATES OUT [--prebuild]: one headphones master_decoder
# instance at RATE (allowed rates RATES), in the cache directory the parent
# gave (SPATIAL_AUDIO_CACHE). Writes to OUT: the status right after
# instantiate, the response to impulses on ACN 0, 1 and 3 from the very first
# call, and (after the HRTF design is in place, and with --prebuild after the
# prebuilding is done, through two serial changes) the status and the response
# again.
if CACHE_CHILD:
    a = sys.argv[sys.argv.index("--cache-child") + 1:]
    c_rate, c_rates, c_out = int(a[0]), [int(r) for r in a[1].split(",")], a[2]
    status_path = os.path.join(TMP, "spatial-audio", "master_decoder.status")

    def first_response(inst):
        # In calls of the engine's small block (PipeWire's smallest quantum:
        # 32 samples at 44.1 and 48 kHz), so every run takes the same block
        # sizes: the response is exact at any block size, but its rounding
        # depends on the block sizes the engine went through.
        small = 32
        out = []
        for ch in (0, 1, 3):
            inst.silence(1024)
            inst.ins[ch][0] = 1.0
            got = ([], [])
            for _ in range(1024 // small):
                inst.run(small)
                for e in (0, 1):
                    got[e].extend(inst.outs[e][i] for i in range(small))
                inst.silence(small)
            out.append([got[e][h * 512 + i] for h in range(2) for e in (0, 1) for i in range(512)])
        return out

    def hp_config():
        return configure(g.STANDARD_LAYOUTS["stereo"], mode="headphones", rates=c_rates)

    serial = hp_config()
    inst = Inst("master_decoder", c_rate)
    inst.ctrl[0].value = float(serial)      # as PipeWire would: no extra rebuild on the first call
    res = {"status0": open(status_path).read()}
    res["ir0"] = first_response(inst)
    start = time.time()
    while "while the HRTF tables are built" in open(status_path).read():
        assert time.time() - start < 120, "HRTF design never built"
        inst.run(1024); time.sleep(0.01)
    if "--prebuild" in sys.argv:
        for _ in range(2):          # serial changes cancel a prebuild step; it must resume
            time.sleep(0.3)
            inst.apply(hp_config())
        want = "sh_cached_rates=%s\n" % ",".join(map(str, sorted(c_rates)))
        while want not in open(status_path).read() or "sh_prebuild_rates=\n" not in open(status_path).read():
            assert time.time() - start < 300, "prebuilding never finished:\n" + open(status_path).read()
            inst.run(1024); time.sleep(0.05)
    for _ in range(4):
        inst.silence(1024); inst.run(1024)
    res["status1"] = open(status_path).read()
    res["ir1"] = first_response(inst)
    inst.free()
    with open(c_out, "w") as f:
        json.dump(res, f)
    sys.exit(0)

rng = random.Random(1)
N = 256
SIG = [f32(rng.uniform(-0.5, 0.5)) for _ in range(N)]
SIG_E = sum(x * x for x in SIG)


def measure(inst):
    """The plugin's gain matrix [35][n_in], one input at a time. Matched-channel
    exactness is checked with the raw samples."""
    G = [[0.0] * inst.n_in for _ in range(g.NPOS)]
    exact = {}
    for i in range(inst.n_in):
        inst.silence(N)
        for k, x in enumerate(SIG):
            inst.ins[i][k] = x
        for o in range(g.NPOS):
            for k in range(N):
                inst.outs[o][k] = float("nan")
        inst.run(N)
        for o in range(g.NPOS):
            y = inst.outs[o]
            assert all(y[k] == y[k] for k in range(N)), "output %s not written" % g.NAMES[o]
            G[o][i] = sum(y[k] * SIG[k] for k in range(N)) / SIG_E
            exact[(o, i)] = all(y[k] == SIG[k] for k in range(N))
    return G, exact


def compare(label, inst, positions, angles, lfe_db, what, speakers=False):
    """Pass-through: the plugin's gains vs generate.py's. speakers=True:
    speakers mode with the test hook that plays each virtual speaker's feed
    as gains on a spare output (the k-th position the device doesn't have),
    vs generate.py's virtual-speaker choice and matrices."""
    extra = ["test_virtual_out = 1"] if speakers else []
    serial = configure(positions, angles, lfe_db, mode="speakers" if speakers else "passthrough", extra=extra)
    inst.apply(serial)
    assert inst.ctrl[2].value == 0.0, "latency port should be 0 for gain designs"
    G, exact = measure(inst)
    dev = set(positions)
    v = g.virtual_speakers(dev, angles or {}) if speakers else None
    if label == "master":
        R = g.bed_matrix(dev, angles or {}, lfe_db, v)
    else:
        R = g.scene_matrix(dev, angles or {}, v)
    if speakers:
        R, RV = R
        spare = [n for n in g.NAMES if n not in dev]
        for k, row in enumerate(RV):
            R[g.IDX[spare[k]]] = row
        what = "%s, virtual %s" % (what, ",".join(v[0]) or "none")
    worst = 0.0
    for o in range(g.NPOS):
        for i in range(inst.n_in):
            worst = max(worst, abs(G[o][i] - R[o][i]))
            if label == "master" and R[o][i] == 1.0 and o == i:
                assert exact[(o, i)], "%s: %s -> %s not bit-exact" % (what, g.NAMES[i], g.NAMES[o])
    assert worst < 2e-5, "%s: max gain error %g" % (what, worst)
    print("%-15s %-44s max gain error %.1e" % (label, what, worst))


cases = [(n, lay, None, 0.0) for n, lay in g.STANDARD_LAYOUTS.items()]
cases.append(("MONO", ["MONO"], None, 0.0))
cases.append(("soundbar angles", ["FL", "FR", "FC", "LFE"], {"FL": (12.0, 0.0), "FR": (-12.0, 0.0)}, -6.0))
for k in range(6):
    names = [n for n in g.NAMES if rng.random() < 0.3] or ["FC"]
    ang = {n: (g.POS[n][0] + rng.uniform(-15, 15), g.POS[n][1] + rng.uniform(-10, 10))
           for n in names if n not in g.LFE_POSITIONS and rng.random() < 0.4}
    cases.append(("random %d (%d ch)" % (k, len(names)), names, ang, rng.choice([0.0, -3.0, 4.0])))

for label in ("master", "master_decoder"):
    inst = Inst(label)
    for what, lay, ang, lfe in cases:
        compare(label, inst, lay, ang, lfe, what)
    inst.free()

# Speakers mode (M5): which targets become virtual, their pairs, and the gains
# over real + virtual speakers, against generate.py.
for label in ("master", "master_decoder"):
    inst = Inst(label)
    for what, lay, ang, lfe in cases:
        compare(label, inst, lay, ang, lfe, what, speakers=True)
    inst.free()

# Convolution engine (via the hidden test_fir setting): gains + filters must
# equal gains + direct convolution, for irregular call lengths (block-size
# switches, partial blocks), at zero latency and with latency_ms set (then the
# whole output is D samples late and the latency port says D).
def engine_check(label, latency_ms):
    rr = random.Random(5)
    n_in = g.NPOS if label == "master" else g.NCH
    pairs = [(0, 0), (2, 1), (4, 0), (12 if label == "master" else 9, 1)]
    taps = {pq: [f32(rr.uniform(-0.05, 0.05)) for _ in range(rr.randint(150, 260))] for pq in pairs}
    fir_path = os.path.join(TMP, "fir.txt")
    with open(fir_path, "w") as f:
        for (i, o), h in taps.items():
            f.write("%d %d %s\n" % (i, o, " ".join(repr(v) for v in h)))
    extra = ["test_fir = %s" % fir_path] + (["latency_ms = %r" % latency_ms] if latency_ms else [])
    stereo = g.STANDARD_LAYOUTS["stereo"]
    serial = configure(stereo, extra=extra)
    inst = Inst(label)
    inst.apply(serial)
    D = int(round(latency_ms * RATE / 1000.0))
    assert int(inst.ctrl[2].value) == D, "latency port %r, expected %d" % (inst.ctrl[2].value, D)
    calls = [1024, 1024, 512, 512, 512, 1000, 37, 1, 256, 2048, 64, 64, 64, 1024, 777, 1024]
    total = sum(calls)
    used = sorted({i for i, _ in pairs})
    x = {i: [f32(rr.uniform(-0.1, 0.1)) for _ in range(total)] for i in used}
    y = {o: [] for o in (0, 1)}
    pos = 0
    for n in calls:
        inst.silence(n)
        for i in used:
            for k in range(n):
                inst.ins[i][k] = x[i][pos + k]
        inst.run(n)
        for o in (0, 1):
            y[o].extend(inst.outs[o][k] for k in range(n))
        pos += n
    G = g.bed_matrix(set(stereo), {}) if label == "master" else g.scene_matrix(set(stereo), {})
    worst = 0.0
    for o in (0, 1):
        for t_ in range(total):
            tt = t_ - D
            want = 0.0
            if tt >= 0:
                want = sum(G[o][i] * x[i][tt] for i in used)
                for (i, oo), h in taps.items():
                    if oo == o:
                        want += sum(h[k] * x[i][tt - k] for k in range(min(len(h), tt + 1)))
            worst = max(worst, abs(y[o][t_] - want))
    assert worst < 2e-5, "%s engine (latency %r ms): max error %g" % (label, latency_ms, worst)
    print("%-15s engine, latency %-5r ms: gains + filters vs direct convolution, max error %.1e, latency port %d"
          % (label, latency_ms, worst, D))
    inst.free()


for label in ("master", "master_decoder"):
    for lat in (0.0, 10.0, 0.3):
        engine_check(label, lat)


# The input history is kept only while a design has filters (rendering or
# being prepared). Filters, then pass-through (history paused, signal still
# playing), then filters again: the new filters start from silence where
# their preparation began (a call boundary at or a few calls before the swap;
# no stale samples), and the switch is the usual 20 ms crossfade.
def history_restart_check():
    rr = random.Random(8)
    h = [f32(rr.uniform(-0.05, 0.05)) for _ in range(300)]
    fir_path = os.path.join(TMP, "fir-restart.txt")
    with open(fir_path, "w") as f:
        f.write("0 0 %s\n" % " ".join(repr(v) for v in h))
    stereo = g.STANDARD_LAYOUTS["stereo"]
    inst = Inst("master")
    blk = 64

    def play():
        inst.silence(blk)
        for k in range(blk):
            inst.ins[0][k] = f32(rr.uniform(-0.1, 0.1))
        inst.run(blk)

    inst.apply(configure(stereo, extra=["test_fir = %s" % fir_path]))
    for _ in range(200):
        play()
    inst.apply(configure(stereo))
    for _ in range(200):
        play()
    serial = configure(stereo, extra=["test_fir = %s" % fir_path])
    inst.ctrl[0].value = float(serial)
    x, y, swapped_at = [], [], None
    start = time.time()
    while swapped_at is None or len(y) - swapped_at < len(h) + 2048:
        assert time.time() - start < 10, "configuration never applied"
        play()
        if swapped_at is None and int(inst.ctrl[1].value) == serial:
            swapped_at = len(y)
        x.extend(inst.ins[0][k] for k in range(blk))
        y.extend(inst.outs[0][k] for k in range(blk))
        time.sleep(0.0005)
    fade = int(0.020 * RATE)

    def error(s0):
        worst = 0.0
        for t_ in range(swapped_at, len(y)):
            w = min((t_ - swapped_at) / fade, 1.0)
            conv = sum(h[k] * x[t_ - k] for k in range(min(len(h), t_ - s0 + 1)))
            worst = max(worst, abs(y[t_] - (x[t_] + w * conv)))
        return worst
    worst, s0 = min((error(s0), s0) for s0 in range(swapped_at, max(swapped_at - 16 * blk, 0) - 1, -blk))
    assert worst < 2e-6, "filters after pass-through off by %g (best start %d samples before the swap)" % (worst, swapped_at - s0)
    print("history: filters after pass-through start from silence where their preparation began, %d samples "
          "before the swap; max error %.1e" % (swapped_at - s0, worst))
    inst.free()


history_restart_check()

# Headphones (M4), through the C interface: a bed's impulse response is a
# mirror image of its mirror channel's; LFE goes diotic at -6 dB after the
# filters' 5-sample margin; the scene's channels odd in azimuth reach the two
# ears with opposite signs, the even ones identically; the response doesn't
# depend on the block size; the latency port reports the margin. (The filters
# themselves are checked against the HRTF model in Rust.)
KEMAR = "/usr/share/libmysofa/default.sofa"
MARGIN = 5


def impulse_response(inst, ch, n, blocks):
    out = ([], [])
    pos, k = 0, 0
    while pos < n:
        b = min(blocks[k % len(blocks)], n - pos)
        k += 1
        inst.silence(b)
        if pos == 0:
            inst.ins[ch][0] = 1.0
        inst.run(b)
        for e in (0, 1):
            out[e].extend(inst.outs[e][i] for i in range(b))
        pos += b
    for _ in range(48):          # flush (history, partitions)
        inst.silence(1024)
        inst.run(1024)
    return out


if os.path.exists(KEMAR):
    hp = configure(g.STANDARD_LAYOUTS["stereo"], mode="headphones")
    m = Inst("master")
    assert int(m.ctrl[2].value) == MARGIN, "stand-in latency %r" % m.ctrl[2].value
    m.apply(hp)
    st = open(os.path.join(TMP, "spatial-audio", "master.status")).read()
    while "while the HRTF tables are built" in st:
        m.silence(1024); m.run(1024); time.sleep(0.01)
        st = open(os.path.join(TMP, "spatial-audio", "master.status")).read()
    for _ in range(4):
        m.silence(1024); m.run(1024)
    n = 1024
    fl = impulse_response(m, g.IDX["FL"], n, [256])
    fr = impulse_response(m, g.IDX["FR"], n, [256])
    worst = max(max(abs(a - b) for a, b in zip(fl[0], fr[1])), max(abs(a - b) for a, b in zip(fl[1], fr[0])))
    assert worst < 4e-6, "FL/FR not mirrored: %g" % worst
    early = sum(x * x for x in fl[0][:MARGIN]) / sum(x * x for x in fl[0])
    assert early < 1e-4, "%.1f dB of FL's energy before the margin" % (10 * math.log10(early))
    for blocks in ([1024], [37, 1000, 1, 64]):
        other = impulse_response(m, g.IDX["FL"], n, blocks)
        d = max(abs(a - b) for e in (0, 1) for a, b in zip(other[e], fl[e]))
        assert d < 1e-6, "block sizes %r change the response by %g" % (blocks, d)
    lfe = impulse_response(m, g.IDX["LFE"], 64, [64])
    for e in (0, 1):
        assert all(abs(x - (0.5 if i == MARGIN else 0.0)) < 1e-7 for i, x in enumerate(lfe[e])), "LFE not diotic"
    m.free()
    dec = Inst("master_decoder")
    dec.apply(hp)
    st = open(os.path.join(TMP, "spatial-audio", "master_decoder.status")).read()
    while "while the HRTF tables are built" in st:
        dec.silence(1024); dec.run(1024); time.sleep(0.01)
        st = open(os.path.join(TMP, "spatial-audio", "master_decoder.status")).read()
    for _ in range(4):
        dec.silence(1024); dec.run(1024)
    for c in (0, 1, 2, 3, 4, 5, 9, 15, 24, 63):
        n_ord = int(math.isqrt(c)); m_deg = c - n_ord * n_ord - n_ord
        l, r = impulse_response(dec, c, 1024, [512])
        sign = -1.0 if m_deg < 0 else 1.0
        d = max(abs(b - sign * a) for a, b in zip(l, r))
        assert d < 1e-6 and max(abs(a) for a in l) > 1e-4, "ACN %d: right != %+g x left (%g)" % (c, sign, d)
    assert int(dec.ctrl[2].value) == MARGIN
    dec.free()
    print("headphones: beds mirrored, block-size independent, LFE diotic -6 dB at %d samples; "
          "scene parity per ACN channel; latency port %d" % (MARGIN, MARGIN))
else:
    print("headphones: skipped (%s missing)" % KEMAR)

def cache_check():
    """The HRTF disk cache across processes: built and saved on a miss, prebuilt
    for the allowed rates, loaded at instantiate on a hit (HRTF from the first
    sample, identical output), a corrupt file rebuilt and replaced, and older
    builds' files of the same SOFA path deleted."""
    cdir = os.path.join(TMP, "cache-check")
    os.makedirs(cdir)
    env = dict(os.environ, SPATIAL_AUDIO_CACHE=cdir)

    def child(rate, rates, prebuild=False):
        out = os.path.join(TMP, "child.json")
        cmd = [sys.executable, "-I", os.path.abspath(__file__), SO, "--cache-child", str(rate), ",".join(map(str, rates)), out]
        t0 = time.time()
        subprocess.run(cmd + (["--prebuild"] if prebuild else []), env=env, check=True, stdout=subprocess.DEVNULL)
        res = json.load(open(out))
        res["seconds"] = time.time() - t0
        return res

    def field(st, key):
        return next((l.split("=", 1)[1] for l in st.splitlines() if l.startswith(key + "=")), None)

    def files():
        return sorted(os.listdir(cdir))

    rates = [44100, 48000]
    a = child(48000, rates, prebuild=True)
    assert "while the HRTF tables are built" in a["status0"], "cold start should be the stand-in"
    assert field(a["status1"], "hrtf_tables") == "built", a["status1"]
    names = files()
    assert len(names) == 3 and sum(n.endswith(".set") for n in names) == 1, names
    assert {n.rsplit("-", 1)[1] for n in names if n.endswith(".sh")} == {"44100.sh", "48000.sh"}, names
    stem = next(n for n in names if n.endswith(".set"))[:-4]
    ref = a["ir1"]
    assert max(abs(x) for x in ref[0]) > 1e-3

    for rate in (48000, 44100):
        b = child(rate, rates)
        assert field(b["status0"], "hrtf_tables") == "disk", b["status0"]
        assert "while the HRTF" not in b["status0"]
        if rate == 48000:
            assert b["ir0"] == ref, "48 kHz from disk differs from the built design"
        assert b["ir0"] == b["ir1"], "%d Hz: the first call is not the HRTF design" % rate

    # corrupt the 48 kHz filters; plant an older build's file and another SOFA path's
    sh48 = os.path.join(cdir, stem + "-48000.sh")
    raw = bytearray(open(sh48, "rb").read())
    raw[len(raw) // 2] ^= 0x40
    open(sh48, "wb").write(raw)
    old = os.path.join(cdir, stem[:17] + stem[17:34] + "0" * 16 + ".set")
    other = os.path.join(cdir, "0123456789abcdef" + stem[16:] + ".set")
    for f in (old, other):
        open(f, "wb").write(b"older")
    c = child(48000, rates)
    assert "while the HRTF tables are built" in c["status0"], "a corrupt file must be a miss"
    assert field(c["status1"], "hrtf_tables") == "built", c["status1"]
    assert c["ir1"] == ref, "rebuilt filters differ"
    assert open(sh48, "rb").read() != bytes(raw), "the corrupt file was not replaced"
    assert not os.path.exists(old) and os.path.exists(other), files()
    d = child(48000, rates)
    assert field(d["status0"], "hrtf_tables") == "disk" and d["ir0"] == ref
    print("disk cache: cold build %.1f s incl. prebuilding %s Hz (resumed after 2 serial changes); "
          "a new process at either rate renders HRTF from its first call (whole run %.0f ms), identical; "
          "corrupt file rebuilt; older build's file deleted, other SOFA path's kept"
          % (a["seconds"], "/".join(map(str, rates)), d["seconds"] * 1e3))


# Headroom (beds): 7.1 content folded onto a stereo device adds up; one gain
# for all outputs, 1 / sqrt(max over outputs of the summed path energies of
# the inputs carrying signal), keeps the limiter from pumping. From a fresh
# instance the output is exactly that gain x the folded input from the first
# sample; with only stereo content again (after the 2 s hold and the 0.5 s
# glide up) bit-exact; 7.1 starting while stereo plays reaches its gain
# within 5 ms.
def headroom_check():
    rr = random.Random(11)
    stereo, seven = g.STANDARD_LAYOUTS["stereo"], g.STANDARD_LAYOUTS["7.1"]
    inst = Inst("master")
    inst.apply(configure(stereo, headroom=True))
    G = g.bed_matrix(set(stereo), {})
    outs = (g.IDX["FL"], g.IDX["FR"])
    B = 1024
    rms = 10 ** (-20 / 20)

    def play(chans, seconds, check_from):
        worst, exact = 0.0, True
        for b in range(int(seconds * RATE / B)):
            x = {i: [f32(rr.gauss(0, rms)) for _ in range(B)] for i in chans}
            inst.silence(B)
            for i in chans:
                for k in range(B):
                    inst.ins[i][k] = x[i][k]
            inst.run(B)
            if b * B >= check_from * RATE:
                for o in outs:
                    for k in range(B):
                        y = sum(G[o][i] * x[i][k] for i in chans)
                        worst = max(worst, abs(inst.outs[o][k] - gh * y))
                        exact &= inst.outs[o][k] == f32(y) if gh == 1.0 else True
        return worst, exact

    chans = [g.IDX[n] for n in seven]
    P = max(sum(G[o][i] ** 2 for i in chans) for o in outs)
    gh = 1.0 / math.sqrt(P)
    # A fresh instance (nothing played before) starts at its gain: never louder at the start.
    worst, _ = play(chans, 2.0, 0.0)
    assert worst < 1e-5, "7.1 on stereo from the start: output differs from %.3f x the fold-down by %g" % (gh, worst)
    gh7 = gh
    gh = 1.0
    worst, exact = play([g.IDX["FL"], g.IDX["FR"]], 3.0, 2.6)
    assert worst < 1e-6, "stereo content after 7.1: off by %g" % worst
    # 7.1 starting while stereo plays: down to its gain within DROP_S (5 ms), so
    # from the second 1024-sample block on.
    gh = gh7
    worst, _ = play(chans, 1.0, B / RATE)
    assert worst < 1e-5, "7.1 after stereo: not at %.3f x the fold-down after 5 ms (off by %g)" % (gh, worst)
    inst.free()
    print("headroom: 7.1 on stereo plays at %.2f dB (power sum %.2f) from its first sample, within 5 ms of starting "
          "mid-stream, no limiting; stereo content back to unity" % (20 * math.log10(gh7), P))


if os.path.exists(KEMAR):
    cache_check()
headroom_check()

# Master Objects: a still object (Distance off) is the scene's decoder x its
# SN3D direction x gain, half the interpolator late; the latency port says so.
def objects_check():
    stereo = g.STANDARD_LAYOUTS["stereo"]
    inst = Inst("master_objects")
    inst.apply(configure(stereo))
    half = int(inst.ctrl[2].value)
    G = g.scene_matrix(set(stereo), {})
    worst = 0.0
    for k, (x, y, z, az, el) in enumerate([(-1.0, 0.0, 0.0, 90.0, 0.0), (0.5, 0.5, -0.5, -45.0, 35.26438968), (0.0, 0.0, 2.0, 180.0, 0.0)]):
        c = 3 + 7 * k
        for i, v in enumerate((x, y, z, 0.5, 0.0, 0.0)):
            inst.ctrl[c + i].value = v
        inst.ctrl[c + 6].value += 1.0
        for _ in range(4):
            inst.silence(1024)
            inst.run(1024)
        inst.silence(1024)
        inst.ins[k][0] = 1.0
        inst.run(1024)
        Y = g.sh(az, el)
        for o in (g.IDX["FL"], g.IDX["FR"]):
            want = [0.0] * 1024
            want[half] = 0.5 * sum(G[o][ch] * Y[ch] for ch in range(g.NCH))
            worst = max(worst, max(abs(inst.outs[o][t] - want[t]) for t in range(1024)))
        inst.ins[k][0] = 0.0
    assert worst < 1e-5, "objects: off by %g" % worst
    inst.free()
    print("objects: still objects = AllRAD x SN3D direction x gain, %d samples late (latency port), max error %.1e"
          % (half, worst))


objects_check()

# Limiter: everything at full scale on a 7.1 device.
inst = Inst("master")
inst.apply(configure(g.STANDARD_LAYOUTS["7.1"]))
R = g.bed_matrix(set(g.STANDARD_LAYOUTS["7.1"]), {})
n = 2048
x = [f32(math.sin(2 * math.pi * 220 * k / RATE)) for k in range(n)]
for b in inst.ins:
    for k in range(n):
        b[k] = x[k]
inst.run(n)
peak, ratios = 0.0, []
for k in range(n):
    for o in range(g.NPOS):
        y = inst.outs[o][k]
        peak = max(peak, abs(y))
        want = sum(R[o][i] for i in range(g.NPOS)) * x[k]
        if abs(want) > 0.05:
            ratios.append((k, y / want))
assert peak <= THR * (1 + 1e-6), "limiter let %g through" % peak
by_k = {}
for k, r in ratios:
    by_k.setdefault(k, []).append(r)
spread = max(max(v) - min(v) for v in by_k.values())
assert spread < 1e-4, "limiter gain differs between outputs by %g" % spread
print("limiter: peak %.4f <= %.4f with every input at full scale; one gain for all outputs" % (peak, THR))
inst.free()

# Crossfade: FC on a stereo device is panned, on 7.1 it is 1:1; the switch must
# be a linear 20 ms crossfade between the two, starting with the call that swaps.
inst = Inst("master")
stereo, surround = g.STANDARD_LAYOUTS["stereo"], g.STANDARD_LAYOUTS["7.1"]
inst.apply(configure(stereo))
Ra, Rb = g.bed_matrix(set(stereo), {}), g.bed_matrix(set(surround), {})
fc = g.IDX["FC"]
serial = configure(surround)
inst.ctrl[0].value = float(serial)
blk, out = 64, []
start = time.time()
swapped_at = None
for call in range(4000):
    inst.silence(blk)
    for k in range(blk):
        inst.ins[fc][k] = 0.25
    inst.run(blk)
    if swapped_at is None and int(inst.ctrl[1].value) == serial:
        swapped_at = len(out)
    out.extend((inst.outs[g.IDX["FL"]][k], inst.outs[g.IDX["FC"]][k]) for k in range(blk))
    if swapped_at is not None and len(out) - swapped_at > 2048:
        break
    time.sleep(0.0005)
assert swapped_at is not None, "configuration never applied"
fade = int(0.020 * RATE)
worst = 0.0
for k in range(max(0, swapped_at - 256), swapped_at + fade + 256):
    w = min(max((k - swapped_at) / fade, 0.0), 1.0)
    for j, o in enumerate((g.IDX["FL"], fc)):
        want = 0.25 * (w * Rb[o][fc] + (1 - w) * Ra[o][fc])
        worst = max(worst, abs(out[k][j] - want))
assert worst < 1e-5, "crossfade off by %g" % worst
print("crossfade: linear over %d samples from the swapping call, max error %.1e" % (fade, worst))
inst.free()

if BENCH:
    def bench(inst, reps=20000):
        for _ in range(300):
            inst.run(1024)
        t = time.perf_counter()
        for _ in range(reps):
            inst.run(1024)
        return (time.perf_counter() - t) / reps * 1e6

    def feed(inst, chans):
        inst.silence(1024)
        for i in chans:
            for k in range(1024):
                inst.ins[i][k] = f32(rng.uniform(-0.3, 0.3))

    print("\nbenchmark, us per 1024-sample block:")
    seven = [g.IDX[n] for n in g.STANDARD_LAYOUTS["7.1"]]
    for lay in ("7.1", "stereo"):
        inst = Inst("master")
        inst.apply(configure(g.STANDARD_LAYOUTS[lay]))
        for what, chans in (("stereo stream", [0, 1]), ("7.1 stream", seven), ("all 35 positions", range(g.NPOS))):
            feed(inst, chans)
            print("  master  %-7s %-17s %7.2f" % (lay, what, bench(inst)))
        inst.free()
    inst = Inst("master_decoder")
    inst.apply(configure(g.STANDARD_LAYOUTS["7.1"]))
    feed(inst, range(g.NCH))
    print("  decoder 7.1     64 channels       %7.2f" % bench(inst))
    inst.free()

    # Convolution engine, headphone-sized: every input to both ears, 530 taps
    # (MIT KEMAR's length at 48 kHz after onset trim), per call of n samples.
    def bench_n(inst, n, reps):
        for _ in range(200):
            inst.run(n)
        t0 = time.perf_counter()
        for _ in range(reps):
            inst.run(n)
        return (time.perf_counter() - t0) / reps * 1e6 * 1024 / n

    if os.path.exists(KEMAR):
        for mode in ("headphones", "speakers"):
          print("\n%s (KEMAR, stereo device%s, every input busy), us per call and share of the call's duration:"
                % (mode, ", 8 virtual speakers" if mode == "speakers" else ""))
          for rate in (48000, 192000):
            for label, n_in in (("master", g.NPOS), ("master_decoder", g.NCH)):
                inst = Inst(label, rate)
                inst.apply(configure(g.STANDARD_LAYOUTS["stereo"], mode=mode))
                path = os.path.join(TMP, "spatial-audio", label + ".status")
                while "while the HRTF tables are built" in open(path).read():
                    inst.run(1024); time.sleep(0.01)
                feed(inst, range(n_in))
                row = []
                for n in ((1024, 256, 64) if rate == 48000 else (4096, 1024, 128)):
                    us = bench_n(inst, n, max(200, 200000 // n)) * n / 1024
                    row.append("n=%d %.0f us (%.1f%%)" % (n, us, 100.0 * us * 1e-6 / (n / rate)))
                print("  %-15s %6d Hz  %s" % (label, rate, "   ".join(row)))
                inst.free()

    print("\nmaster_objects: 64 objects busy, Distance on, all moving (stereo device), us per call and share of the call:")
    for mode in ("passthrough", "headphones"):
        for rate in (48000, 192000):
            inst = Inst("master_objects", rate)
            inst.apply(configure(g.STANDARD_LAYOUTS["stereo"], mode=mode))
            path = os.path.join(TMP, "spatial-audio", "master_objects.status")
            while "while the HRTF tables are built" in open(path).read():
                inst.run(1024); time.sleep(0.01)
            for k in range(64):
                c = 3 + 7 * k
                vals = (math.sin(k) * 20.0, math.cos(k * 0.7) * 5.0, -math.cos(k) * 30.0, 0.5, 60000.0, 1.0)
                for i, v in enumerate(vals):
                    inst.ctrl[c + i].value = v
                inst.ctrl[c + 6].value += 1.0
            feed(inst, range(64))
            row = []
            for n in ((1024, 256, 64) if rate == 48000 else (4096, 1024, 128)):
                us = bench_n(inst, n, max(200, 100000 // n)) * n / 1024
                row.append("n=%d %.0f us (%.1f%%)" % (n, us, 100.0 * us * 1e-6 / (n / rate)))
            print("  %-11s %6d Hz  %s" % (mode, rate, "   ".join(row)))
            inst.free()

    print("\nconvolution engine, us per 1024 samples (every input -> FL and FR, 530 taps):")
    fir_path = os.path.join(TMP, "fir-bench.txt")
    for label, n_in in (("master", g.NPOS), ("master_decoder", g.NCH)):
        with open(fir_path, "w") as f:
            for i in range(n_in):
                for o in (0, 1):
                    f.write("%d %d %s\n" % (i, o, " ".join("%.6f" % rng.uniform(-0.05, 0.05) for _ in range(530))))
        for lat in (0.0, 10.0):
            inst = Inst(label)
            extra = ["test_fir = %s" % fir_path] + (["latency_ms = %r" % lat] if lat else [])
            inst.apply(configure(g.STANDARD_LAYOUTS["stereo"], extra=extra))
            feed(inst, range(n_in))
            for n in (1024, 256, 64):
                print("  %-15s %2d x 2 filters, latency %4.1f ms, n=%-5d %8.1f" % (
                    label, n_in, lat, n, bench_n(inst, n, max(200, 200000 // n))))
            inst.free()

print("\nall checks passed")
