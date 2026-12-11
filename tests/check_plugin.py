"""Check the v2 plugins through their C ABI against generate.py's reference maths.

The plugin is pointed at private config files (SPATIAL_AUDIO_CONFIG /
SPATIAL_AUDIO_SETTINGS), so the user's real settings are never touched. For
standard and random layouts (with angle overrides and LFE gain), every input
is fed on its own and the plugin's effective gain matrix is measured and
compared with generate.py's bed_matrix (master) or scene_matrix
(master_decoder). Also checked: matched channels bit-exact, the limiter
(never above its threshold, one gain for all outputs), the crossfade shape
when the configuration changes, the Applied/latency ports, and a hand edit of
settings.ini alone (rebuilt by the worker's 1 s file poll). Speaker
distances and levels (speakers mode): every output later and lower as the
formula says, through the input history's end, from a new instance's first
sample, with virtual speakers, when changed mid-signal, after a design without
history, and refused beyond the limit. Bass management: every output's DC
level per input (master, master_decoder) or object (master_objects) against
generate.py's bass_dc, for 7.1, 5.1 without LFE and stereo. Per-speaker EQ:
ParametricEQ against Python's cookbook filters run on the same plugin's
output without EQ, GraphicEQ within 0.1 dB of its curve. The HRTF disk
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
import shutil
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


def configure(positions, angles=None, lfe_gain_db=0.0, mode="passthrough", extra=(), headroom=False, rates=None, device=(), pause=0.0):
    """Write both config files with a fresh serial; returns the serial.
    `device`: lines for the device's own section (`[device "check"]`).
    `pause`: seconds between writing the two files (`configure_race_check`)."""
    SERIAL[0] += 1
    lines = ["[global]", "mode = %s" % mode, "lfe_gain_db = %r" % lfe_gain_db]
    if angles:
        lines.append("angles = " + ", ".join("%s:%r:%r" % (n, a, e) for n, (a, e) in angles.items()))
    lines += list(extra)
    if not headroom:
        # Mechanism checks measure the designs; the beds' headroom has its own check.
        lines.append("test_no_headroom = 1")
    if device:
        lines += ['[device "check"]'] + list(device)
    # The settings first, keeping their previous mtime (set on the temporary
    # file before the rename), then the active file with the serial, which the
    # checks time every switch by. The worker also rebuilds when its 1 s poll
    # sees a file's mtime change (hand edits); in this order the poll sees a
    # change only once both files are written, so it can neither pair the new
    # serial with the old settings nor switch to the new settings under the
    # old serial. Production writers keep this order too (settings.ini, then
    # the script's serial).
    with open(SETTINGS + ".tmp", "w") as f:
        f.write("\n".join(lines) + "\n")
    if os.path.exists(SETTINGS):
        st = os.stat(SETTINGS)
        os.utime(SETTINGS + ".tmp", ns=(st.st_atime_ns, st.st_mtime_ns))
    os.replace(SETTINGS + ".tmp", SETTINGS)
    time.sleep(pause)
    with open(ACTIVE + ".tmp", "w") as f:
        f.write("[spatial-audio-active]\nserial=%d\ndevice=check\npositions=%s\ntype=speakers\n"
                % (SERIAL[0], ",".join(positions)))
        if rates:
            f.write("allowed_rates=%s\n" % ",".join(map(str, rates)))
    os.replace(ACTIVE + ".tmp", ACTIVE)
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

# Speaker distance and level (speakers mode): every real output plays what it
# played without the correction, delay_o later and gain_o lower: delay_o =
# round((d_max - d_o) / 343 x rate), gain_o = d_o / d_max x 10^(level_o / 20).
# Checked with impulses on every input (the gain path, grouped by delay), with
# a run longer than the input history (the delayed windows cross the ring's
# end), for a still object of master_objects, and bit-identical output when
# every distance is equal. Expected values are computed here.
DIST = {"FL": 1.5, "FR": 2.25, "FC": 3.0, "SL": 2.0, "SR": 2.75, "RL": 3.0, "RR": 2.5, "LFE": 3.0}
LEVEL = {"RR": -4.0}
SOUND = 343.0


def correction(dist, level, rate=RATE):
    """{output index: (delay in samples, gain)} for the outputs with a distance or a level."""
    d_max = max(dist.values())
    out = {}
    for n in set(dist) | set(level):
        d = dist.get(n, d_max)
        out[g.IDX[n]] = (int(math.floor((d_max - d) / SOUND * rate + 0.5)), 10 ** (level.get(n, 0.0) / 20.0) * (d / d_max))
    return out


def device_lines(dist, level):
    lines = []
    if dist:
        lines.append("distances = " + ", ".join("%s:%r" % kv for kv in dist.items()))
    if level:
        lines.append("levels = " + ", ".join("%s:%r" % kv for kv in level.items()))
    return lines


def impulse_all(inst, ch, n, blocks):
    """All 35 outputs for an impulse on input `ch`, in calls of `blocks`
    (cycled), per unit of input. The impulse is 0.5 (the scaling back is
    exact): a 1:1 channel at full scale would engage the limiter, whose
    release then colours whatever is measured next."""
    out = [[] for _ in range(g.NPOS)]
    pos, k = 0, 0
    while pos < n:
        b = min(blocks[k % len(blocks)], n - pos)
        k += 1
        inst.silence(b)
        if pos == 0:
            inst.ins[ch][0] = 0.5
        inst.run(b)
        for o in range(g.NPOS):
            out[o].extend(v * 2.0 for v in inst.outs[o][:b])
        pos += b
    return out


def distance_check():
    lay = g.STANDARD_LAYOUTS["7.1"]
    extra = ["test_virtual_out = 1"]
    corr = correction(DIST, LEVEL)
    delays = sorted({d for d, _ in corr.values()})
    assert delays == [0, 35, 70, 105, 140, 210], delays
    top = delays[-1]
    for label in ("master", "master_decoder"):
        inst = Inst(label)
        inst.apply(configure(lay, mode="speakers", extra=extra))
        base = [impulse_all(inst, i, 64, [64]) for i in range(inst.n_in)]
        G0 = [[base[i][o][0] for i in range(inst.n_in)] for o in range(g.NPOS)]
        assert all(v == 0.0 for i in range(inst.n_in) for o in range(g.NPOS) for v in base[i][o][1:]), "%s: undelayed gains expected" % label
        # Every distance equal: nothing changes, bit for bit.
        noise = [[f32(rng.uniform(-0.1, 0.1)) for _ in range(N)] for _ in range(inst.n_in)]

        def play_noise():
            for _ in range(2):          # the second call: history and plans settled
                for i in range(inst.n_in):
                    for k in range(N):
                        inst.ins[i][k] = noise[i][k]
                inst.run(N)
            return [inst.outs[o][:N] for o in range(g.NPOS)]
        plain = play_noise()
        inst.apply(configure(lay, mode="speakers", extra=extra, device=device_lines({n: 2.5 for n in DIST}, {})))
        assert int(inst.ctrl[2].value) == 0, "%s: equal distances must add no latency" % label
        assert play_noise() == plain, "%s: equal distances changed the output" % label

        inst.apply(configure(lay, mode="speakers", extra=extra, device=device_lines(DIST, LEVEL)))
        assert int(inst.ctrl[2].value) == top, "%s: latency port %r, expected %d" % (label, inst.ctrl[2].value, top)
        st = open(os.path.join(TMP, "spatial-audio", label + ".status")).read()
        line = next(l for l in st.splitlines() if l.startswith("speaker_correction="))
        shown = {}
        for item in line.split("=", 1)[1].split(","):
            name, ms, db = item.split(":")
            assert ms.startswith("+") and ms.endswith("ms") and db.endswith("dB"), item
            shown[g.IDX[name]] = (float(ms[1:-2]), float(db[:-2]))
        live = set(lay) if label == "master" else set(lay) - set(g.LFE_POSITIONS)
        want = {o: v for o, v in corr.items() if v != (0, 1.0)}
        assert set(shown) == set(want), "%s: status shows %s" % (label, line)
        for o, (d, gain) in want.items():
            assert abs(shown[o][0] - d * 1000.0 / RATE) < 0.006 and abs(shown[o][1] - 20 * math.log10(gain)) < 0.06, line
        # Impulses: each output's gain, at its delay, zero elsewhere.
        worst, n = 0.0, 1280
        Gd = [[0.0] * inst.n_in for _ in range(g.NPOS)]
        for blocks in ([256], [37, 1000, 1, 64]):
            for i in range(inst.n_in):
                resp = impulse_all(inst, i, n, blocks)
                for o in range(g.NPOS):
                    d, gain = corr.get(o, (0, 1.0))
                    Gd[o][i] = resp[o][d]
                    worst = max(worst, abs(resp[o][d] - G0[o][i] * gain))
                    resp[o][d] = 0.0
                    worst = max(worst, max(abs(v) for v in resp[o]))
        assert worst < 2e-7, "%s: impulses with distances off by %g" % (label, worst)
        # Noise on a few inputs: every live output is its inputs, delay_o late and gain_o
        # lower (the Master's 1:1 channels bit for bit), and silent before its delay.
        chans = [g.IDX[c] for c in ("FL", "FR", "FC", "SL")] if label == "master" else [0, 1, 2, 3]
        outs = [g.IDX[c] for c in lay if c in live]

        def noise_run(it, total, calls, what):
            x = {i: [f32(rng.uniform(-0.1, 0.1)) for _ in range(total)] for i in chans}
            y = {o: [] for o in outs}
            pos, k = 0, 0
            while pos < total:
                b = min(calls[k % len(calls)], total - pos)
                k += 1
                it.silence(b)
                for i in chans:
                    buf, xi = it.ins[i], x[i]
                    for j in range(b):
                        buf[j] = xi[pos + j]
                it.run(b)
                for o in outs:
                    y[o].extend(it.outs[o][:b])
                pos += b
            off = 0.0
            for o in outs:
                d, gain = corr.get(o, (0, 1.0))
                assert all(v == 0.0 for v in y[o][:d]), "%s, %s: %s plays before its delay" % (label, what, g.NAMES[o])
                if label == "master" and o in chans and g.NAMES[o] not in LEVEL:
                    gf = f32(gain)
                    bad = next((t for t in range(d, total) if y[o][t] != f32(gf * x[o][t - d])), None)
                    assert bad is None, "%s, %s: %s not bit-exact at sample %d" % (label, what, g.NAMES[o], bad)
                else:
                    yo = y[o]
                    for t in range(d, total):
                        off = max(off, abs(yo[t] - sum(Gd[o][i] * x[i][t - d] for i in chans)))
            assert off < 2e-6, "%s, %s: off by %g" % (label, what, off)
            return off

        # The long run, through the ring's end (32768 samples).
        for _ in range(2):
            inst.silence(1024)
            inst.run(1024)
        total = 36000
        long_worst = noise_run(inst, total, [8192, 1000, 37, 1024, 256, 1], "long run")
        # A new instance (as after every suspend) with the same settings: right from its
        # first sample, while its history does not reach back as far as the delays yet.
        fresh = Inst(label)
        fresh.ctrl[0].value = float(SERIAL[0])
        assert int(fresh.ctrl[2].value) == top, "%s: a new instance's latency port %r" % (label, fresh.ctrl[2].value)
        first_worst = noise_run(fresh, 3000, [64, 256, 37, 1024, 1], "new instance")
        fresh.free()
        print("%-15s distances: 6 delays (0-%d samples) and a level; impulses max error %.1e; %d samples through the "
              "ring's end and a new instance from its first sample %s; status line; equal distances bit-identical"
              % (label, top, worst, total, "bit-exact on the 1:1 channels" if label == "master"
                 else "max error %.1e" % max(long_worst, first_worst)))
        inst.free()

    # master_objects: a still object's response, later and lower per output.
    inst = Inst("master_objects")
    for i, v in enumerate((-1.0, 0.0, 0.0, 0.5, 0.0, 0.0)):
        inst.ctrl[3 + i].value = v
    inst.ctrl[3 + 6].value += 1.0

    def object_response(serial):
        inst.apply(serial)
        for _ in range(4):
            inst.silence(1024)
            inst.run(1024)
        return impulse_all(inst, 0, 1024, [1024])
    r0 = object_response(configure(lay, mode="speakers", extra=extra))
    r1 = object_response(configure(lay, mode="speakers", extra=extra, device=device_lines(DIST, LEVEL)))
    assert max(abs(v) for v in r0[g.IDX["FL"]]) > 1e-3, "objects: no response"
    worst = 0.0
    for o in range(g.NPOS):
        d, gain = corr.get(o, (0, 1.0))
        for t in range(1024):
            worst = max(worst, abs(r1[o][t] - (r0[o][t - d] * gain if t >= d else 0.0)))
    assert worst < 2e-7, "objects: response with distances off by %g" % worst
    print("master_objects  distances: a still object arrives later and lower per output, max error %.1e" % worst)
    inst.free()


distance_check()


# The plugin's worker rebuilds when Serial changes, and also when its 1 s poll
# sees a config file's mtime change (hand edits). configure() must not let that
# poll pair the new serial with the old settings: once Applied reports a
# serial, the design in place is that serial's configuration, even when the
# writer is held up between its two files (as CPU load can do) for longer
# than the poll's period.
def configure_race_check():
    stereo = g.STANDARD_LAYOUTS["stereo"]
    d_fl = int(math.floor(1.0 / SOUND * RATE + 0.5))        # FL at 2 m, FR at 3 m
    inst = Inst("master")
    inst.apply(configure(stereo, mode="speakers", extra=["virtual = none"]))
    lat0 = int(inst.ctrl[2].value)
    serial = configure(stereo, mode="speakers", extra=["virtual = none"], device=["distances = FL:2, FR:3"], pause=1.2)
    inst.apply(serial)
    lat = int(inst.ctrl[2].value)
    assert lat == lat0 + d_fl, "serial %d applied with latency %d: the design in place is not that serial's (expected %d)" % (serial, lat, lat0 + d_fl)
    inst.free()
    print("configure: held up 1.2 s between its two files, Applied %d still means that configuration (latency %d)" % (serial, lat))


configure_race_check()


# A hand edit: settings.ini changed on its own (no new serial, the active file
# untouched) is rebuilt by the worker's 1 s poll of the files' mtimes, and
# plays, under the same serial.
def settings_poll_check():
    stereo = g.STANDARD_LAYOUTS["stereo"]
    lfe, fl = g.IDX["LFE"], g.IDX["FL"]
    inst = Inst("master")
    serial = configure(stereo)
    inst.apply(serial)

    def lfe_gain():
        inst.silence(N)
        for k, x in enumerate(SIG):
            inst.ins[lfe][k] = x
        inst.run(N)
        return sum(inst.outs[fl][k] * SIG[k] for k in range(N)) / SIG_E

    R = g.bed_matrix(set(stereo), {}, -6.0)
    before, want = lfe_gain(), R[fl][lfe]
    assert abs(before - want) > 0.1, "LFE -> FL is %g before the edit, already %g" % (before, want)
    with open(SETTINGS, "w") as f:                   # a plain write: a new mtime
        f.write("[global]\nmode = passthrough\nlfe_gain_db = -6.0\ntest_no_headroom = 1\n")
    start = time.time()
    while abs(lfe_gain() - want) > 2e-5:
        assert time.time() - start < 15, "settings.ini edited by hand: not rebuilt within 15 s (LFE -> FL %g, expected %g)" % (lfe_gain(), want)
        time.sleep(0.02)
    took = time.time() - start
    G, _ = measure(inst)
    worst = max(abs(G[o][i] - R[o][i]) for o in range(g.NPOS) for i in range(inst.n_in))
    assert worst < 2e-5, "after the hand edit: max gain error %g" % worst
    assert int(inst.ctrl[1].value) == serial, "Applied moved to %r without a new serial" % inst.ctrl[1].value
    inst.free()
    print("hand edit: settings.ini alone (lfe_gain_db 0 -> -6) rebuilt by the file poll in %.1f s under serial %d, max gain error %.1e"
          % (took, serial, worst))


settings_poll_check()


# A design with compensation delays swapped in right after a design without
# history (the history has just restarted): it must not take over before the
# history reaches back as far as its delays, or its delayed speakers would
# play silence while the others already play. Every sample is compared with
# the expected mix (a search for runs of zeros would not see this: during the
# 20 ms crossfade the old design's signal hides a silent new one).
def history_wait_check():
    rr = random.Random(11)
    lay = g.STANDARD_LAYOUTS["7.1.4"]
    extra = ["virtual = none"]           # no virtual speakers: no history
    inst = Inst("master")
    inst.apply(configure(lay, mode="speakers", extra=extra))
    st = open(os.path.join(TMP, "spatial-audio", "master.status")).read()
    assert "no virtual speaker needed" in st, st
    fl, blk = g.IDX["FL"], 256
    x, y = [], []

    def play():
        inst.silence(blk)
        for k in range(blk):
            inst.ins[fl][k] = f32(rr.uniform(-0.1, 0.1))
        x.extend(inst.ins[fl][:blk])
        inst.run(blk)
        y.extend(inst.outs[fl][:blk])

    for _ in range(40):
        play()
    serial = configure(lay, mode="speakers", extra=extra, device=["distances = FL:1, FR:3"])
    inst.ctrl[0].value = float(serial)
    swapped_at = None
    start = time.time()
    while swapped_at is None or len(y) - swapped_at < 2048:
        assert time.time() - start < 10, "configuration never applied"
        before = len(y)
        play()
        if swapped_at is None and int(inst.ctrl[1].value) == serial:
            swapped_at = before
        time.sleep(0.0005)
    assert y[:swapped_at] == x[:swapped_at], "FL not 1:1 before the swap"
    delay, gain, fade = int(math.floor(2.0 / SOUND * RATE + 0.5)), f32(1.0 / 3.0), int(0.020 * RATE)
    assert delay == 280 and int(inst.ctrl[2].value) == delay
    worst = 0.0
    for t in range(swapped_at, len(y)):
        w = min((t - swapped_at) / fade, 1.0)
        worst = max(worst, abs(y[t] - ((1.0 - w) * x[t] + w * gain * x[t - delay])))
    assert worst < 1e-5, "a delayed speaker after a design without history: off by %g" % worst
    print("history wait: a design with distances after one without history crossfades in with its delayed "
          "speakers playing (FL %d samples late), max error %.1e" % (delay, worst))
    inst.free()


history_wait_check()


# A configuration the plugin rejects (speaker distances beyond what it can
# delay: 2.4 m typed as 2400). A running plugin keeps its design, and its
# status keeps the error for as long as the setting stands, also when the
# status is rewritten (the beds' headroom changed). A new instance (there is
# one every time playback resumes) has no previous design: it renders the
# device's own design without the distances and levels, with the error in its
# status. Any other rejected setting still ends in the built-in stereo
# fallback, with the error in the status too.
def rejected_check():
    lay = g.STANDARD_LAYOUTS["7.1.4"]
    extra = ["virtual = none"]                      # no virtual speakers: no HRTF tables needed
    bad = ["distances = FL:0.2, FR:2400"]
    path = os.path.join(TMP, "spatial-audio", "master.status")
    rr = random.Random(31)

    def status():
        return open(path).read()

    def field(key):
        return next((l.split("=", 1)[1] for l in status().splitlines() if l.startswith(key + "=")), None)

    def play(inst, chans, calls=8):
        peak = [0.0] * g.NPOS
        for _ in range(calls):
            inst.silence(1024)
            for i in chans:
                buf = inst.ins[i]
                for k in range(1024):
                    buf[k] = f32(rr.uniform(-0.1, 0.1))
            inst.run(1024)
            for o in range(g.NPOS):
                peak[o] = max(peak[o], max(abs(v) for v in inst.outs[o][:1024]))
        return peak

    def wait_for(cond, what, inst=None):
        start = time.time()
        while not cond():
            assert time.time() - start < 15, "%s:\n%s" % (what, status())
            if inst is not None:
                inst.silence(1024)
                inst.run(1024)
            time.sleep(0.02)

    fc, sl = g.IDX["FC"], g.IDX["SL"]
    # A running plugin: the previous design keeps playing, the error stays in the status.
    ok = configure(lay, mode="speakers", extra=extra, headroom=True)
    inst = Inst("master")
    inst.apply(ok)
    serial = configure(lay, mode="speakers", extra=extra, headroom=True, device=bad)
    inst.ctrl[0].value = float(serial)
    wait_for(lambda: field("serial") == str(serial) and field("error"), "no error reported", inst)
    assert int(inst.ctrl[1].value) == ok, "Applied %r, expected the previous serial %d" % (inst.ctrl[1].value, ok)
    held = open(path)                               # the status with the error, kept open: no new file gets its inode
    play(inst, range(g.NPOS))                       # every bed: the headroom changes, the status is rewritten
    wait_for(lambda: os.stat(path).st_ino != os.fstat(held.fileno()).st_ino, "the status was not rewritten", inst)
    held.close()
    assert field("serial") == str(serial) and field("error"), "a status rewrite lost the error:\n" + status()
    running_error = field("error")
    inst.free()

    # A new instance with the same files: the device's design, uncorrected, and the error.
    fresh = Inst("master")
    fresh.ctrl[0].value = float(serial)
    assert field("error"), "a new instance's status lacks the error:\n" + status()
    assert "FC" in (field("outputs") or "").split(",") and field("speaker_correction") is None, status()
    assert int(fresh.ctrl[2].value) == 0, "latency port %r for the uncorrected design" % fresh.ctrl[2].value
    peak = play(fresh, [fc, sl])
    assert peak[fc] > 0.01 and peak[sl] > 0.01, "a new instance with rejected distances must play the device's speakers"
    play(fresh, range(g.NPOS))
    wait_for(lambda: field("headroom_db") not in (None, "0.00"), "the status was not rewritten", fresh)
    assert field("error") and field("serial") == str(serial), "a status rewrite lost the error:\n" + status()
    fresh.free()

    # Another rejected setting (a latency beyond the history, with test filters): the stereo fallback, and the error.
    fir_path = os.path.join(TMP, "fir-rejected.txt")
    with open(fir_path, "w") as f:
        f.write("0 0 0.5 0.25\n")
    configure(lay, extra=["test_fir = %s" % fir_path, "latency_ms = 600"])
    other = Inst("master")
    other.ctrl[0].value = float(SERIAL[0])
    assert field("error") and "latency_ms" in field("error"), "the fallback's status lacks the error:\n" + status()
    assert field("outputs") == "FL,FR", status()
    assert play(other, [0])[0] > 0.01, "the stereo fallback does not play"
    other.free()
    print("rejected: a running plugin keeps its design and a new instance plays the device's design without the "
          "distances; the status keeps the error through rewrites (%s); another rejected setting plays the stereo "
          "fallback with its error" % running_error[:60])


rejected_check()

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


def wait_tables(inst, label):
    """Runs silence until the plugin renders its HRTF design (not the stand-in), then settles."""
    path = os.path.join(TMP, "spatial-audio", label + ".status")
    start = time.time()
    while "while the HRTF tables are built" in open(path).read():
        assert time.time() - start < 120, "HRTF design never built"
        inst.silence(1024); inst.run(1024); time.sleep(0.01)
    for _ in range(4):
        inst.silence(1024); inst.run(1024)


# Speaker distance and level with virtual speakers (crosstalk filters): the
# filters carry each speaker's delay as leading zeros and its gain, the direct
# sound is read later, and both stay aligned: a speaker's whole output is what
# it was without the correction, later and lower. Then a change of distances
# mid-signal: every sample is the crossfade of a run with the old settings and
# a run with the new ones (a dropout, a wrong delay or a late tail would show).
def ctc_distance_check():
    stereo = g.STANDARD_LAYOUTS["stereo"]
    d_fl = int(math.floor(1.0 / SOUND * RATE + 0.5))        # FL at 2 m, FR at 3 m
    g_fl, g_fr = 2.0 / 3.0, 10 ** (-2.0 / 20.0)
    n = 2048
    cases = (("master", [g.IDX["FL"], g.IDX["SL"], g.IDX["TFL"]], []),
             ("master", [g.IDX["FL"], g.IDX["SL"]], ["latency_ms = 10"]),        # the fixed-latency pipeline
             ("master_decoder", [0], []),
             ("master_objects", [0], []))
    for label, chans, extra in cases:
        inst = Inst(label)
        if label == "master_objects":           # a still object to the left
            for i, v in enumerate((-1.0, 0.0, 0.0, 0.5, 0.0, 0.0)):
                inst.ctrl[3 + i].value = v
            inst.ctrl[3 + 6].value += 1.0
        inst.apply(configure(stereo, mode="speakers", extra=extra))
        wait_tables(inst, label)
        lat0 = int(inst.ctrl[2].value)
        plain = [impulse_all(inst, ch, n, [256]) for ch in chans]
        inst.apply(configure(stereo, mode="speakers", extra=extra, device=["distances = FL:2, FR:3", "levels = FR:-2"]))
        wait_tables(inst, label)
        assert int(inst.ctrl[2].value) == lat0 + d_fl, "%s: latency port %r, expected %d" % (label, inst.ctrl[2].value, lat0 + d_fl)
        worst = 0.0
        for ch, p in zip(chans, plain):
            for blocks in ([256], [37, 1000, 1, 64]):
                r = impulse_all(inst, ch, n, blocks)
                peak = max(max(abs(v) for v in p[0]), max(abs(v) for v in p[1]))
                assert peak > 1e-3, "%s: no response to input %d" % (label, ch)
                for t in range(n):
                    fl = g_fl * p[0][t - d_fl] if t >= d_fl else 0.0
                    worst = max(worst, abs(r[0][t] - fl) / peak, abs(r[1][t] - g_fr * p[1][t]) / peak)
        assert worst < 1e-5, "%s: virtual speakers with distances off by %g of the peak" % (label, worst)
        print("%-15s distances with virtual speakers%s: FL %d samples later at %.4f, FR at %.4f, direct sound and "
              "crosstalk filters alike (max error %.1e of the peak); latency port %d"
              % (label, " and " + extra[0] if extra else "", d_fl, g_fl, g_fr, worst, lat0 + d_fl))
        inst.free()

    # The swap: old settings throughout, new settings throughout, and old then new.
    fl, sl, blk = g.IDX["FL"], g.IDX["SL"], 256
    total = int(1.5 * RATE) // blk * blk
    rr = random.Random(21)
    x = {i: [f32(rr.uniform(-0.1, 0.1)) for _ in range(total)] for i in (fl, sl)}
    old_set, new_set = ["distances = FL:2, FR:3"], ["distances = FL:3, FR:2"]

    def play(first, second=None):
        inst = Inst("master")
        inst.apply(configure(stereo, mode="speakers", device=first))
        wait_tables(inst, "master")
        y, serial, swapped_at = ([], []), None, None
        for c in range(total // blk):
            if second is not None and c == total // blk // 3:
                serial = configure(stereo, mode="speakers", device=second)
                inst.ctrl[0].value = float(serial)
            inst.silence(blk)
            for i in (fl, sl):
                buf, xi = inst.ins[i], x[i]
                for k in range(blk):
                    buf[k] = xi[c * blk + k]
            inst.run(blk)
            if serial is not None and swapped_at is None:
                if int(inst.ctrl[1].value) == serial:
                    swapped_at = c * blk
                else:
                    time.sleep(0.002)       # the worker builds the new design meanwhile
            for e in (0, 1):
                y[e].extend(inst.outs[e][:blk])
        inst.free()
        return y, swapped_at

    y_old, _ = play(old_set)
    y_new, _ = play(new_set)
    y_swap, swapped_at = play(old_set, new_set)
    assert swapped_at is not None and total - swapped_at > 4096, "the new distances were not applied in time (%r)" % swapped_at
    fade, worst = int(0.020 * RATE), 0.0
    for e in (0, 1):
        for t in range(total):
            w = min(max((t - swapped_at) / fade, 0.0), 1.0)
            worst = max(worst, abs(y_swap[e][t] - ((1.0 - w) * y_old[e][t] + w * y_new[e][t])))
    assert max(abs(v) for v in y_swap[0]) > 0.05
    assert worst < 2e-5, "distances changed mid-signal: off the crossfade of old and new by %g" % worst
    print("distances changed mid-signal (virtual speakers): every sample is the crossfade of the old and the new "
          "settings' runs, max error %.1e" % worst)


# A spread too large for the rate: with virtual speakers at 192 kHz the filters
# hold 28.7 m. The design fails with an error, the previous one keeps playing.
def limit_check():
    stereo = g.STANDARD_LAYOUTS["stereo"]
    rr = random.Random(23)
    ok = configure(stereo, mode="speakers")
    inst = Inst("master", 192000)
    inst.apply(ok)
    wait_tables(inst, "master")
    bad = configure(stereo, mode="speakers", device=["distances = FL:0.2, FR:30"])
    inst.ctrl[0].value = float(bad)
    path = os.path.join(TMP, "spatial-audio", "master.status")
    start, peak = time.time(), 0.0
    while True:
        st = open(path).read()
        if "serial=%d\n" % bad in st and "error=" in st:
            break
        assert time.time() - start < 30, "no error reported:\n" + st
        inst.silence(1024)
        inst.run(1024)
        time.sleep(0.005)
    for _ in range(8):
        inst.silence(1024)
        for k in range(1024):
            inst.ins[0][k] = f32(rr.uniform(-0.1, 0.1))
        inst.run(1024)
        peak = max(peak, max(abs(v) for v in inst.outs[0][:1024]))
    assert int(inst.ctrl[1].value) == ok, "Applied %r, expected the previous serial %d" % (inst.ctrl[1].value, ok)
    assert peak > 0.01, "the previous design stopped playing"
    err = next(l for l in st.splitlines() if l.startswith("error="))
    print("limit: FL 0.2 m / FR 30 m with virtual speakers at 192 kHz is refused (%s); the previous design keeps playing" % err)
    inst.free()

    # At 48 kHz the filters hold 127.4 m: a spread just inside builds, one just beyond is refused.
    def vm_peak_kb():
        return int(next(l for l in open("/proc/self/status") if l.startswith("VmPeak:")).split()[1])

    def refused(inst, serial):
        start = time.time()
        while True:
            st = open(path).read()
            if "serial=%d\n" % serial in st and "error=" in st:
                return next(l for l in st.splitlines() if l.startswith("error="))
            assert time.time() - start < 30, "no error reported:\n" + st
            inst.silence(1024)
            inst.run(1024)
            time.sleep(0.005)

    inst = Inst("master")
    inst.apply(configure(stereo, mode="speakers"))
    wait_tables(inst, "master")
    lat0 = int(inst.ctrl[2].value)
    inside = int(math.floor(127.0 / SOUND * RATE + 0.5))
    inst.apply(configure(stereo, mode="speakers", device=["distances = FL:0.2, FR:127.2"]))
    assert int(inst.ctrl[2].value) == lat0 + inside, "latency port %r, expected %d" % (inst.ctrl[2].value, lat0 + inside)
    held = int(inst.ctrl[1].value)
    bad = configure(stereo, mode="speakers", device=["distances = FL:0.2, FR:128"])
    inst.ctrl[0].value = float(bad)
    err = refused(inst, bad)
    assert int(inst.ctrl[1].value) == held
    # An absurd distance is refused before anything is allocated for it (as leading
    # zeros it would be 560 MB per filter; larger ones could not be allocated at all).
    before = vm_peak_kb()
    absurd = configure(stereo, mode="speakers", device=["distances = FL:0.2, FR:1e6"])
    inst.ctrl[0].value = float(absurd)
    err_absurd = refused(inst, absurd)
    grown = vm_peak_kb() - before
    assert grown < 1 << 20, "an absurd distance made the process reserve %.1f GB before it was refused" % (grown / 2.0 ** 20)
    assert int(inst.ctrl[1].value) == held
    print("limit: at 48 kHz FL 0.2 m / FR 127.2 m builds (%d samples), 128 m is refused (%s), 1e6 m is refused "
          "without reserving memory (%s)" % (inside, err, err_absurd))
    inst.free()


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
    ctc_distance_check()
    limit_check()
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


# Bass management (v3 item 8): a DC probe per input (master, master_decoder)
# or per object (master_objects, at the directions of objects_check). Once
# the crossovers have settled (LR4: the low-pass and the allpass pass DC at 1,
# the high-pass blocks it) every output's DC level is generate.py's bass_dc:
# small speakers 0, full-range speakers their gains, the bass speakers their
# own gain plus the bus. 7.1 with every speaker small (the bus to LFE), 5.1
# without LFE with SL/SR small (their bass to FL, FR, FC), stereo all small
# (the bass dropped).
def bass_check():
    dc = 0.1
    layouts = [
        ("7.1, every speaker small", g.STANDARD_LAYOUTS["7.1"], {n: 80.0 for n in ("FL", "FR", "FC", "RL", "RR", "SL", "SR")}),
        ("5.1 without LFE, SL/SR small", ["FL", "FR", "FC", "SL", "SR"], {"SL": 100.0, "SR": 100.0}),
        ("stereo, both small", g.STANDARD_LAYOUTS["stereo"], {"FL": 120.0, "FR": 120.0}),
    ]
    objects = [(-1.0, 0.0, 0.0, 90.0, 0.0), (0.5, 0.5, -0.5, -45.0, 35.26438968), (0.0, 0.0, 2.0, 180.0, 0.0)]
    for label in ("master", "master_decoder", "master_objects"):
        inst = Inst(label)
        status = os.path.join(TMP, "spatial-audio", "%s.status" % label)
        for what, lay, xo in layouts:
            inst.apply(configure(lay, device=["crossover = " + ", ".join("%s:%g" % kv for kv in xo.items())]))
            for _ in range(8):      # past the new stage's settle-in and its crossfade
                inst.silence(1024)
                inst.run(1024)
            line = [l for l in open(status).read().splitlines() if l.startswith("bass=")]
            assert line, "%s %s: no bass= line in the status" % (label, what)
            D = g.bass_dc(set(lay), {}, xo, "master" if label == "master" else "scene")
            if label == "master_objects":
                probes = []
                for k, (x, y, z, az, el) in enumerate(objects):
                    c = 3 + 7 * k
                    for i, v in enumerate((x, y, z, 0.5, 0.0, 0.0)):
                        inst.ctrl[c + i].value = v
                    inst.ctrl[c + 6].value += 1.0
                    Y = g.sh(az, el)
                    probes.append((k, [0.5 * sum(D[o][ch] * Y[ch] for ch in range(g.NCH)) for o in range(g.NPOS)]))
            else:
                probes = [(i, [D[o][i] for o in range(g.NPOS)]) for i in range(inst.n_in)]
            worst = 0.0
            for i, want in probes:
                for k in range(1024):
                    inst.ins[i][k] = dc
                for _ in range(16):
                    inst.run(1024)
                for o in range(g.NPOS):
                    worst = max(worst, abs(inst.outs[o][1023] / dc - want[o]))
                C.memset(inst.ins[i], 0, 4 * 1024)
                for _ in range(16):
                    inst.run(1024)
            assert worst < 1e-5, "%s %s: DC off the reference by %g" % (label, what, worst)
            print("bass %-15s %-30s %-44s DC max error %.1e" % (label, what, line[0][5:], worst))
        inst.free()


bass_check()


# Per-speaker EQ (v3 item 9): the EQ runs last before the headroom (off here)
# and the limiters, once per plugin, so the output with EQ is the curve run on
# the same plugin's output without it: ParametricEQ against Python's own RBJ
# cookbook filters (per channel, and one curve on every channel), GraphicEQ's
# magnitude against its curve (within 0.1 dB); master, master_decoder and
# master_objects on 7.1.
def eq_check():
    def curves(kind, files):
        base = os.path.join(TMP, "eq", "check")
        shutil.rmtree(base, ignore_errors=True)
        os.makedirs(os.path.join(base, kind))
        for name, text in files.items():
            with open(os.path.join(base, kind, name + ".txt"), "w") as f:
                f.write(text)

    def peaking(fc, gain, q, rate=RATE):
        w0 = 2 * math.pi * fc / rate
        a, alpha = 10 ** (gain / 40), math.sin(w0) / (2 * q)
        a0 = 1 + alpha / a
        return [(1 + alpha * a) / a0, -2 * math.cos(w0) / a0, (1 - alpha * a) / a0, -2 * math.cos(w0) / a0, (1 - alpha / a) / a0]

    def run_chain(chain, x):
        z = [[0.0, 0.0] for _ in chain]
        out = []
        for v in x:
            for c, s in zip(chain, z):
                y = c[0] * v + s[0]
                s[0] = c[1] * v - c[3] * y + s[1]
                s[1] = c[2] * v - c[4] * y
                v = y
            out.append(v)
        return out

    def wait_built(inst, label):
        path = os.path.join(TMP, "spatial-audio", label + ".status")
        start = time.time()
        while "being built" in open(path).read():
            assert time.time() - start < 120, "%s: the GraphicEQ never built" % label
            inst.silence(1024)
            inst.run(1024)
            time.sleep(0.01)
        for _ in range(8):      # past the EQ's fade-in
            inst.silence(1024)
            inst.run(1024)

    def response(inst, label, src):
        """Each output's response (16384 samples) to an impulse on input / object
        `src`, after 16 blocks of silence (past an EQ edit's settle-in and fade)."""
        inst.silence(4096)
        if label == "master_objects":
            c = 3 + 7 * src
            for i, v in enumerate((-1.0, 0.0, 0.0, 0.5, 0.0, 0.0)):
                inst.ctrl[c + i].value = v
            inst.ctrl[c + 6].value += 1.0
            for _ in range(4):
                inst.silence(1024)
                inst.run(1024)
        for _ in range(16):
            inst.silence(1024)
            inst.run(1024)
        out = [[] for _ in range(g.NPOS)]
        inst.ins[src][0] = 0.5
        for blk in range(16):
            inst.run(1024)
            for o in range(g.NPOS):
                out[o].extend(inst.outs[o][k] for k in range(1024))
            inst.ins[src][0] = 0.0
        return out

    lay = g.STANDARD_LAYOUTS["7.1"]
    fl_curve = "Filter 1: ON PK Fc 1000 Hz Gain 6 dB Q 1.0\nFilter 2: ON PK Fc 80 Hz Gain -4 dB Q 2.0\n"
    sl_curve = "Preamp: -3 dB\nFilter 1: ON PK Fc 300 Hz Gain 4 dB Q 0.7\n"
    chains = {"FL": [peaking(1000, 6, 1.0), peaking(80, -4, 2.0)], "SL": [peaking(300, 4, 0.7)]}
    graphic = [(20, 3.0), (150, 3.0), (400, -2.0), (3000, -2.0), (8000, 2.5), (20000, 2.5)]
    graphic_line = "GraphicEQ: " + "; ".join("%g %g" % p for p in graphic) + "\n"
    for label in ("master", "master_decoder", "master_objects"):
        src = g.IDX["FL"] if label == "master" else 0
        inst = Inst(label)
        inst.apply(configure(lay))
        plain = response(inst, label, src)
        worst = 0.0
        for what, kind, files, eq_lines in (
                ("ParametricEQ per channel", "parametric", {"FL": fl_curve, "SL": sl_curve}, ["eq = parametric"]),
                ("ParametricEQ on every channel", "parametric", {"all": sl_curve}, ["eq = parametric", "eq_all = on"])):
            curves(kind, files)
            inst.apply(configure(lay, device=eq_lines))
            out = response(inst, label, src)
            for o, name in enumerate(g.NAMES):
                chain = chains["SL"] if "all" in files else chains.get(name)
                want = run_chain(chain, plain[o]) if chain and name in lay else plain[o]
                worst = max(worst, max(abs(a - b) for a, b in zip(out[o], want)))
            assert worst < 1e-5, "%s %s: off the cookbook by %g" % (label, what, worst)
        curves("graphic", {"FL": graphic_line})
        inst.apply(configure(lay, device=["eq = graphic"]))
        wait_built(inst, label)
        out = response(inst, label, src)
        fl = g.IDX["FL"]
        dev = 0.0
        for f in (40.0, 120.0, 400.0, 1500.0, 5000.0, 12000.0):
            w = 2 * math.pi * f / RATE
            def mag(x):
                re = sum(v * math.cos(w * k) for k, v in enumerate(x))
                im = -sum(v * math.sin(w * k) for k, v in enumerate(x))
                return math.hypot(re, im)
            if mag(plain[fl]) > 1e-3:
                got = 20 * math.log10(mag(out[fl]) / mag(plain[fl]))
                lf = math.log(f)
                i = max(k for k in range(len(graphic) - 1) if graphic[k][0] <= f)
                (f0, g0), (f1, g1) = graphic[i], graphic[i + 1]
                want = g0 + (lf - math.log(f0)) / (math.log(f1) - math.log(f0)) * (g1 - g0)
                dev = max(dev, abs(got - want))
        assert dev < 0.1, "%s GraphicEQ: %g dB off the curve" % (label, dev)
        status = open(os.path.join(TMP, "spatial-audio", label + ".status")).read()
        assert "eq=graphic FL" in status, status
        print("eq   %-15s ParametricEQ off the cookbook by %.1e, GraphicEQ within %.3f dB of its curve" % (label, worst, dev))
        inst.free()
    shutil.rmtree(os.path.join(TMP, "eq"), ignore_errors=True)


eq_check()


# Samples that are not finite (NaN, inf) from an app: the plugins set such a
# sample to 0 where it enters (the input scans) and count it in the status;
# nothing downstream ever sees it (user, 2026-12-10). Two instances play the
# same noise, A with NaN, inf and -inf at a few samples where B has zeros:
# every output of A is finite and equal to B's (to within rounding: see
# `same`), through a design swap too (the new design's preparation reads the
# history while the old one plays).
def nonfinite_check():
    import array
    stereo = g.STANDARD_LAYOUTS["stereo"]
    bad = [float("nan"), float("inf"), float("-inf")]
    modes = ["passthrough"] + (["speakers", "headphones"] if os.path.exists(KEMAR) else [])

    def outputs(inst, n):
        return [bytes(memoryview(inst.outs[o]).cast("B")[:4 * n]) for o in range(g.NPOS)]

    def finite(outs):
        return all(math.isfinite(v) for o in outs for v in array.array("f", o))

    def same(oa, ob):
        """Equal to within 1e-6: far below what a NaN or a lost sample gives (not
        finite, or the signal's own size), and above the rounding of a crossfade
        between two identical designs, so the check does not depend on when each
        worker lands a design. (Until 2026-12-10 the worker built a configuration
        twice when its 1 s file poll read the active file before run() passed the
        serial on, and crossfaded the copy in up to a second later: seen here as a
        7.45e-9 difference; `tests/double_build.rs` now pins that it does not.)"""
        if oa == ob:
            return True
        return all(abs(x - y) <= 1e-6 for o in range(len(oa)) for x, y in zip(array.array("f", oa[o]), array.array("f", ob[o])))

    def play(a, b, chans, n, rr, hits):
        """One call of noise into both; `hits`: (input, sample, value) for A, zeros there for B."""
        for c in chans:
            x = array.array("f", (rr.uniform(-0.1, 0.1) for _ in range(n)))
            for inst in (a, b):
                C.memmove(inst.ins[c], x.buffer_info()[0], 4 * n)
        for c, k, v in hits:
            a.ins[c][k], b.ins[c][k] = v, 0.0
        a.run(n)
        b.run(n)
        return outputs(a, n), outputs(b, n)

    def place(inst):
        """master_objects: objects 1-8 around the listener, committed."""
        for k in range(8):
            ang = 2 * math.pi * k / 8
            for i, v in enumerate((math.sin(ang), 0.3 * (k % 3 - 1), -math.cos(ang), 0.5, 0.0, float(k % 2))):
                inst.ctrl[3 + 7 * k + i].value = v
            inst.ctrl[3 + 7 * k + 6].value += 1.0

    for label in ("master", "master_decoder", "master_objects"):
        chans = {"master": [g.IDX[p] for p in g.STANDARD_LAYOUTS["7.1"]], "master_decoder": list(range(g.NCH)), "master_objects": list(range(8))}[label]
        hit = [chans[0], chans[1]] if label == "master_objects" else [chans[0], chans[3]]
        for mode in modes:
            a, b = Inst(label), Inst(label)
            serial = configure(stereo, mode=mode)
            for inst in (a, b):
                if label == "master_objects":
                    place(inst)
                inst.apply(serial)
                if mode != "passthrough":
                    wait_tables(inst, label)
                if label == "master_objects":
                    # apply() ran as many calls as this instance's worker needed: let every
                    # object's ramp and distance glide (at least 50 ms) finish in both.
                    for _ in range(8):
                        inst.silence(1024)
                        inst.run(1024)
            rr, injected = random.Random(5), 0
            for call in range(3):
                hits = [(c, k, bad[i]) for c in hit for i, k in enumerate((0, 4000, 7000))] if call == 1 else []
                injected += len(hits)
                oa, ob = play(a, b, chans, 8192, rr, hits)
                assert finite(oa), "%s %s call %d: an output is not finite" % (label, mode, call)
                assert same(oa, ob), "%s %s call %d: NaN/inf inputs differ from zeros there" % (label, mode, call)
            swap = ""
            if mode == "passthrough" and os.path.exists(KEMAR):
                # A design swap (pass-through -> headphones) while A's inputs keep carrying
                # NaN and inf: each worker lands its design at its own time, so A is only
                # finite until both have applied and crossfaded, then identical to B again.
                serial = configure(stereo, mode="headphones")
                a.ctrl[0].value = b.ctrl[0].value = float(serial)
                applied, compared = {}, 0
                for call in range(400):
                    hits = [(c, k, bad[(call + j) % 3]) for j, c in enumerate(hit) for k in (100, 600)]
                    injected += len(hits)
                    oa, ob = play(a, b, chans, 1024, rr, hits)
                    assert finite(oa), "%s pass-through -> headphones call %d: an output is not finite" % (label, call)
                    for name, inst in (("a", a), ("b", b)):
                        if name not in applied and int(inst.ctrl[1].value) == serial:
                            applied[name] = call
                    if len(applied) == 2 and call >= max(applied.values()) + 2:
                        assert same(oa, ob), "%s after the swap, call %d: NaN/inf inputs differ from zeros there" % (label, call)
                        compared += 1
                        if compared == 10:
                            break
                    elif len(applied) < 2:
                        time.sleep(0.002)       # the workers build the headphones design meanwhile
                assert compared == 10, "%s: the swap to headphones never completed (%r)" % (label, applied)
                swap = "; through a swap to headphones (calls %d and %d) identical again from 2 calls after both" % (applied["a"], applied["b"])
            # The count: the status file is per plugin label, so B goes first; a new
            # serial makes A's worker rewrite the status.
            b.free()
            a.apply(configure(stereo, mode=mode))
            status = open(os.path.join(TMP, "spatial-audio", label + ".status")).read()
            assert "nonfinite_replaced=%d\n" % injected in status, "%s %s: no nonfinite_replaced=%d in\n%s" % (label, mode, injected, status)
            a.free()
            print("%-15s %-11s NaN/inf at 6 samples of a 8192-sample call: outputs finite and equal to zeros there%s; nonfinite_replaced=%d"
                  % (label, mode, swap, injected))

    # Master Objects' scene can overflow from finite values: two objects in one
    # direction at gain 3e38 sum to inf where their harmonics are large, and the
    # scene's own input pass sets those to 0 and counts them. The other scene
    # channels stay finite but huge and can still overflow in the decoder's
    # sum: finite values pass, by the design (a magnitude bound is not decided),
    # so the outputs are not checked here.
    inst = Inst("master_objects")
    inst.apply(configure(stereo))
    for k in range(2):
        for i, v in enumerate((-1.0, 0.0, 0.0, 3e38, 0.0, 0.0)):
            inst.ctrl[3 + 7 * k + i].value = v
        inst.ctrl[3 + 7 * k + 6].value += 1.0
    for _ in range(4):
        for k in range(2):
            for j in range(1024):
                inst.ins[k][j] = 1.0
        inst.run(1024)
    inst.apply(configure(stereo))
    status = open(os.path.join(TMP, "spatial-audio", "master_objects.status")).read()
    count = [int(l.split("=")[1]) for l in status.splitlines() if l.startswith("nonfinite_replaced=")]
    assert count and count[0] > 0, "master_objects: no count for an overflowing scene:\n%s" % status
    inst.free()
    print("master_objects  two objects at gain 3e38 in one direction: the scene's inf is set to 0 and counted (nonfinite_replaced=%d)" % count[0])


nonfinite_check()


# A Serial control that is not finite counts as unchanged (NaN never equals
# the last value, so every call woke the worker) and is counted. A newer
# active file waits meanwhile, with its predecessor's mtime so the worker's
# 1 s poll does not see it: a NaN that woke the worker would build it, and
# Applied would move to it (the same file built again would not move it).
def nan_serial_check():
    stereo = g.STANDARD_LAYOUTS["stereo"]
    inst = Inst("master")
    serial = configure(stereo)
    inst.apply(serial)
    st = os.stat(ACTIVE)
    newer = configure(stereo)
    os.utime(ACTIVE, ns=(st.st_atime_ns, st.st_mtime_ns))
    inst.ctrl[0].value = float("nan")
    calls, start = 0, time.time()
    while time.time() - start < 0.5:
        inst.silence(256)
        inst.run(256)
        calls += 1
        time.sleep(0.01)
    assert int(inst.ctrl[1].value) == serial, "a NaN Serial woke the worker: Applied moved to %r" % inst.ctrl[1].value
    path = os.path.join(TMP, "spatial-audio", "master.status")
    start = time.time()
    while "nonfinite_replaced=%d\n" % calls not in open(path).read():
        assert time.time() - start < 3, "no nonfinite_replaced=%d in\n%s" % (calls, open(path).read())
        time.sleep(0.05)
    inst.apply(newer)                                   # asked for, the newer file is built
    inst.free()
    print("Serial: NaN on %d calls over 0.5 s wakes nothing (a newer active file stays unbuilt until asked for) and is "
          "counted (nonfinite_replaced=%d)" % (calls, calls))


nan_serial_check()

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

    # Bass management: 7.1 with every speaker small at 80 Hz and the LFE sub
    # (a plugin without it ignores the setting: the same rows show its cost).
    print("\nbass management, 7.1 pass-through, us per 1024-sample block:")
    small = ["crossover = " + ", ".join("%s:80" % n for n in ("FL", "FR", "FC", "RL", "RR", "SL", "SR"))]
    for rate in (48000, 192000):
        for label, chans, what in (("master", [0, 1], "stereo stream"), ("master", seven, "7.1 stream"), ("master_decoder", range(g.NCH), "64 channels")):
            row = []
            for dev in ((), small):
                inst = Inst(label, rate)
                inst.apply(configure(g.STANDARD_LAYOUTS["7.1"], device=dev))
                for _ in range(16):     # past a new bass stage's settle-in and its crossfade
                    inst.silence(1024)
                    inst.run(1024)
                feed(inst, chans)
                row.append(bench(inst))
                inst.free()
            print("  %-15s %6d Hz  %-12s without %7.2f   with crossovers %7.2f" % (label, rate, what, row[0], row[1]))

    # Per-speaker EQ on every channel of 7.1 in pass-through: ParametricEQ (10
    # filters, as AutoEQ writes them), a GraphicEQ as AutoEQ writes one (its
    # 127-point grid, the response of a smooth fit: 2859 taps at 48 kHz, 11489
    # at 192 kHz) and a worst one (+-3 dB in half-octave steps from 20 Hz:
    # 15642 taps at 48 kHz, the engine's 18432 at 192 kHz); and the AutoEQ-like
    # GraphicEQ per ear in headphones mode (a plugin without EQ ignores the
    # curves: the same rows show its cost).
    def eq_curves(kind, files):
        base = os.path.join(TMP, "eq", "check")
        shutil.rmtree(base, ignore_errors=True)
        os.makedirs(os.path.join(base, kind))
        for name, text in files.items():
            with open(os.path.join(base, kind, name + ".txt"), "w") as f:
                f.write(text)

    def settled(inst, label):
        path = os.path.join(TMP, "spatial-audio", label + ".status")
        start = time.time()
        while any(w in open(path).read() for w in ("being built", "while the HRTF tables are built")):
            assert time.time() - start < 300, "%s: never built" % label
            inst.silence(1024)
            inst.run(1024)
            time.sleep(0.01)
        for _ in range(16):     # past an EQ's settle-in and fade-in
            inst.silence(1024)
            inst.run(1024)

    peq10 = "".join("Filter %d: ON PK Fc %d Hz Gain %d dB Q 1.4\n" % (k + 1, 40 * 2 ** k, 3 if k % 2 else -3) for k in range(10))

    def fit_db(f):
        # A 105 Hz shelf +6 dB, a 3 kHz dip, peaks at 6 and 9 kHz (analog magnitudes).
        db = 10 * math.log10((10 ** (6 / 10) + (f / 105) ** 2) / (1 + (f / 105) ** 2))
        for fc, gain, q in ((3000, -3, 2), (6000, 4, 4), (9000, -5, 3)):
            a, x = 10 ** (gain / 40), f / fc
            db += 10 * math.log10(((1 - x * x) ** 2 + (x * a / q) ** 2) / ((1 - x * x) ** 2 + (x / (a * q)) ** 2))
        return db
    def autoeq_like(offset):
        return "GraphicEQ: " + "; ".join("%d %.1f" % (round(20 * 1.0563 ** k), fit_db(20 * 1.0563 ** k) + offset) for k in range(127)) + "\n"
    geq = autoeq_like(0.0)
    geq_worst = "GraphicEQ: " + "; ".join("%.4g %.2f" % (20 * 2 ** (k / 2), 3 * math.sin(k)) for k in range(21)) + "\n"
    print("\nper-speaker EQ on every channel, 7.1 pass-through, us per 1024-sample block:")
    for rate in (48000, 192000):
        for label, chans, what in (("master", seven, "7.1 stream"), ("master_decoder", range(g.NCH), "64 channels")):
            row = []
            for kind, text in ((None, None), ("parametric", peq10), ("graphic", geq), ("graphic", geq_worst)):
                if kind:
                    eq_curves(kind, {n: text for n in g.STANDARD_LAYOUTS["7.1"]})
                inst = Inst(label, rate)
                inst.apply(configure(g.STANDARD_LAYOUTS["7.1"], device=["eq = %s" % kind] if kind else ()))
                settled(inst, label)
                feed(inst, chans)
                row.append(bench(inst))
                inst.free()
            print("  %-15s %6d Hz  %-12s without %7.2f   ParametricEQ x10 %7.2f   GraphicEQ %7.2f   worst GraphicEQ %7.2f" % ((label, rate, what) + tuple(row)))
    if os.path.exists(KEMAR):
        print("\nper-speaker EQ per ear, headphones (KEMAR, stereo device, every input busy), us per 1024-sample block:")
        eq_curves("graphic", {"FL": geq, "FR": autoeq_like(0.5)})
        for rate in (48000, 192000):
            for label, n_in in (("master", g.NPOS), ("master_decoder", g.NCH)):
                row = []
                for dev in ((), ["eq = graphic"]):
                    inst = Inst(label, rate)
                    inst.apply(configure(g.STANDARD_LAYOUTS["stereo"], mode="headphones", device=dev))
                    settled(inst, label)
                    feed(inst, range(n_in))
                    row.append(bench(inst))
                    inst.free()
                print("  %-15s %6d Hz  without %7.2f   GraphicEQ per ear %7.2f" % (label, rate, row[0], row[1]))

    # The GraphicEQ runs per chunk, its engine's block following the call:
    # its cost by call size (us per 1024 samples), against the same Master
    # without it.
    def bench_calls(inst, n, total=1 << 21):
        for _ in range(200):
            inst.run(n)
        reps = max(500, total // n)
        t0 = time.perf_counter()
        for _ in range(reps):
            inst.run(n)
        return (time.perf_counter() - t0) / reps * 1e6 * 1024 / n

    print("\nper-speaker GraphicEQ on every channel, 7.1 pass-through, by call size, us per 1024 samples:")
    for rate in (48000, 192000):
        for name, text in (("GraphicEQ", geq), ("worst GraphicEQ", geq_worst)):
            eq_curves("graphic", {n: text for n in g.STANDARD_LAYOUTS["7.1"]})
            for n in (64, 256, 1024):
                row = []
                for dev in ((), ["eq = graphic"]):
                    inst = Inst("master", rate)
                    inst.apply(configure(g.STANDARD_LAYOUTS["7.1"], device=dev))
                    settled(inst, "master")
                    feed(inst, seven)
                    row.append(bench_calls(inst, n))
                    inst.free()
                print("  master %6d Hz  %-16s calls of %4d: without %7.2f   with %7.2f" % (rate, name, n, row[0], row[1]))
    shutil.rmtree(os.path.join(TMP, "eq"), ignore_errors=True)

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
                % (mode, ", virtual speakers wherever the pair cannot cover a position" if mode == "speakers" else ""))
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

    # Speaker distances: the gain path grouped by delay. Speakers mode on 7.1
    # without virtual speakers (virtual = none), 64 busy inputs, with no distance,
    # with one delay for all speakers (only the subwoofer farther: today's
    # delayed path) and with 2, 4 and 7 distinct delays among the 7 speakers.
    seven_spk = ["FL", "FR", "FC", "SL", "SR", "RL", "RR"]
    groupings = (
        ("no distances", {}),
        ("1 delay", dict({n: 2.0 for n in seven_spk}, LFE=3.0)),
        ("2 delays", dict({n: 2.0 for n in seven_spk[:3]}, **{n: 3.0 for n in seven_spk[3:]})),
        ("4 delays", {"FL": 1.5, "FR": 1.5, "FC": 2.0, "SL": 2.5, "SR": 2.5, "RL": 3.0, "RR": 3.0}),
        ("7 delays", {n: 1.5 + 0.25 * k for k, n in enumerate(seven_spk)}),
    )
    print("\nspeaker distances, gain path by delay groups (7.1, no virtual speakers, 64 busy inputs), "
          "us per call and share of the call:")
    for label in ("master_decoder", "master_objects"):
        for rate, n in ((48000, 1024), (192000, 128)):
            row = []
            for what, dist in groupings:
                inst = Inst(label, rate)
                inst.apply(configure(g.STANDARD_LAYOUTS["7.1"], mode="speakers", extra=["virtual = none"],
                                     device=device_lines(dist, {})))
                st = open(os.path.join(TMP, "spatial-audio", label + ".status")).read()
                assert "no virtual speaker needed" in st, st
                if label == "master_objects":
                    for k in range(64):
                        c = 3 + 7 * k
                        vals = (math.sin(k) * 20.0, math.cos(k * 0.7) * 5.0, -math.cos(k) * 30.0, 0.5, 60000.0, 1.0)
                        for i, v in enumerate(vals):
                            inst.ctrl[c + i].value = v
                        inst.ctrl[c + 6].value += 1.0
                feed(inst, range(64))
                us = bench_n(inst, n, max(400, 400000 // n)) * n / 1024
                row.append("%s %.1f us (%.2f%%)" % (what, us, 100.0 * us * 1e-6 / (n / rate)))
                inst.free()
            print("  %-15s %6d Hz, n=%-4d  %s" % (label, rate, n, "   ".join(row)))

    # Preparing a new design: calls of 128 samples at 192 kHz, paced at real
    # time, from the serial bump until Applied shows it (stereo with virtual
    # speakers). Filters with leading zeros read older windows, so their
    # preparation fills more lane slots: more calls, no more work per call.
    if os.path.exists(KEMAR):
        print("\nfrom a serial bump to Applied, 128-sample calls at 192 kHz paced at real time (stereo, virtual speakers); "
              "least of 4, each to a design already built once:")
        stereo, rate, n = g.STANDARD_LAYOUTS["stereo"], 192000, 128
        inst = Inst("master", rate)
        inst.apply(configure(stereo, mode="speakers"))
        path = os.path.join(TMP, "spatial-audio", "master.status")
        while "while the HRTF tables are built" in open(path).read():
            inst.run(1024); time.sleep(0.01)
        feed(inst, range(g.NPOS))

        def switch(device):
            serial = configure(stereo, mode="speakers", device=device)
            inst.ctrl[0].value = float(serial)
            calls, t_next = 0, time.perf_counter()
            while int(inst.ctrl[1].value) != serial:
                assert calls < 200000, "never applied"
                inst.run(n)
                calls += 1
                t_next += n / rate
                while time.perf_counter() < t_next:
                    pass
            for _ in range(400):        # the crossfade and a pause before the next switch
                inst.run(n)
            return calls

        for what, device in (("no distances", []), ("1 m spread (FL 2 m, FR 3 m)", ["distances = FL:2, FR:3"]),
                             ("5 m spread (FL 1 m, FR 6 m)", ["distances = FL:1, FR:6"])):
            other = ["levels = FL:-1"]                      # a different design to switch away to
            counts = []
            for _ in range(5):
                switch(other)
                counts.append(switch(device))
            print("  %-28s %4d calls = %.1f ms" % (what, min(counts[1:]), min(counts[1:]) * n * 1000.0 / rate))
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
