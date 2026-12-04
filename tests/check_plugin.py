"""Check the v2 plugins through their C ABI against generate.py's reference maths.

The plugin is pointed at private config files (SPATIAL_AUDIO_CONFIG /
SPATIAL_AUDIO_SETTINGS), so the user's real settings are never touched. For
standard and random layouts (with angle overrides and LFE gain), every input
is fed on its own and the plugin's effective gain matrix is measured and
compared with generate.py's bed_matrix (master) or scene_matrix
(master_decoder). Also checked: matched channels bit-exact, the limiter
(never above its threshold, one gain for all outputs), the crossfade shape
when the configuration changes, and the Applied/latency ports. --bench adds
the time per 1024-sample run() call; pin it to a P-core with taskset
(P-cores are CPUs 0-7 on this machine).

usage: python3 -I tests/check_plugin.py <plugin .so> [--bench]
"""
import ctypes as C
import math
import os
import random
import struct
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
assert set(descs) == {"master", "master_decoder"}, descs.keys()

AIN, AOUT, CIN, COUT = 0x9, 0xA, 0x5, 0x6
OUTS = [("Out %s" % n, AOUT) for n in g.NAMES]
CTRL = [("Serial", CIN), ("Applied", COUT), ("latency", COUT)]


def ports_of(d):
    d = d.contents
    return [(d.PortNames[k].decode(), d.PortDescriptors[k]) for k in range(d.PortCount)]


assert ports_of(descs["master"]) == [("In %s" % n, AIN) for n in g.NAMES] + OUTS + CTRL
assert ports_of(descs["master_decoder"]) == [("ACN %d" % c, AIN) for c in range(g.NCH)] + OUTS + CTRL
print("descriptors: labels, port names and kinds OK")


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


SERIAL = [0]


def configure(positions, angles=None, lfe_gain_db=0.0, mode="auto"):
    """Write both config files with a fresh serial; returns the serial."""
    SERIAL[0] += 1
    with open(ACTIVE + ".tmp", "w") as f:
        f.write("[spatial-audio-active]\nserial=%d\ndevice=check\npositions=%s\ntype=speakers\n"
                % (SERIAL[0], ",".join(positions)))
    os.replace(ACTIVE + ".tmp", ACTIVE)
    lines = ["[global]", "mode = %s" % mode, "lfe_gain_db = %r" % lfe_gain_db]
    if angles:
        lines.append("angles = " + ", ".join("%s:%r:%r" % (n, a, e) for n, (a, e) in angles.items()))
    with open(SETTINGS + ".tmp", "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(SETTINGS + ".tmp", SETTINGS)
    return SERIAL[0]


MAXN = 8192


class Inst:
    def __init__(self, label):
        self.d = descs[label]
        self.h = self.d.contents.instantiate(self.d, RATE)
        assert self.h
        self.n_in = g.NPOS if label == "master" else g.NCH
        self.ins = [(C.c_float * MAXN)() for _ in range(self.n_in)]
        self.outs = [(C.c_float * MAXN)() for _ in range(g.NPOS)]
        self.ctrl = [C.c_float(0.0) for _ in range(3)]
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
            assert time.time() - start < 10, "serial %d never applied" % serial
            self.run(1024)
            time.sleep(0.002)
        self.run(1024)      # the 20 ms crossfade (960 samples) is over after one more block

    def free(self):
        self.d.contents.cleanup(self.h)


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


def compare(label, inst, positions, angles, lfe_db, what):
    serial = configure(positions, angles, lfe_db)
    inst.apply(serial)
    assert inst.ctrl[2].value == 0.0, "latency port should be 0 for gain designs"
    G, exact = measure(inst)
    dev = set(positions)
    if label == "master":
        R = g.bed_matrix(dev, angles or {}, lfe_db)
    else:
        R = g.scene_matrix(dev, angles or {})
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

print("\nall checks passed")
