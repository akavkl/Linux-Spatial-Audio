"""Check the plugins through their C ABI against generate.py's matrices.

Loads the .so, checks its descriptors, then runs `master` (against decoder x
encoder for every layout) and `master_decoder` on random input with silent
channels, odd block lengths and out-of-range Layout values. Every output
sample must be written, silence must give exact zeros, and the error must stay
below 2e-5. --bench adds the time per 1024-sample run() call; pin it to a core
type with taskset (P-cores are CPUs 0-7 on this machine).

usage: python3 -I tests/check_plugin.py [plugin .so] [--bench]
  default .so: ~/.local/lib/ladspa/master-ambisonics.so (the installed one)
"""
import ctypes as C
import os
import random
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import generate as g  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
SO, BENCH = (args[0] if args else g.PLUGIN_SO), "--bench" in sys.argv
print("plugin: %s" % SO)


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
    ("activate", C.c_void_p),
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


def ports_of(d):
    d = d.contents
    return [(d.PortNames[k].decode(), d.PortDescriptors[k]) for k in range(d.PortCount)]


AIN, AOUT, CIN = 0x9, 0xA, 0x5
OUTS = [("Out %s" % s, AOUT) for s in g.DEC_OUT] + [("Layout", CIN)]
assert ports_of(descs["master"]) == [("In %s" % n, AIN) for n, _, _ in g.POSITIONS] + OUTS
assert ports_of(descs["master_decoder"]) == [("ACN %d" % c, AIN) for c in range(g.NCH)] + OUTS
for lab in descs:
    d = descs[lab].contents
    h = d.PortRangeHints[d.PortCount - 1]
    assert (h.lo, h.hi) == (0.0, 3.0)
print("descriptors: labels, port names, kinds and Layout range OK")


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


decoders = {name: g.allrad(lay) for name, lay in g.LAYOUTS.items()}
ENC = [[f32(x) for x in row] for row in g.encoder_matrix()]
DEC = {name: [[f32(x) for x in row] for row in g.decoder_matrix(decoders, name)] for name in g.LAYOUTS}
FULL = {name: [[sum(DEC[name][s][c] * ENC[c][i] for c in range(g.NCH)) for i in range(len(g.POSITIONS))]
                for s in range(len(g.DEC_OUT))] for name in g.LAYOUTS}
LAYOUT_OF = {v: k for k, v in g.LAYOUT_INDEX.items()}
MAXN = 8192


class Inst:
    def __init__(self, label, n_in):
        self.d = descs[label]
        self.h = self.d.contents.instantiate(self.d, 48000)
        self.ins = [(C.c_float * MAXN)() for _ in range(n_in)]
        self.outs = [(C.c_float * MAXN)() for _ in g.DEC_OUT]
        self.ctrl = C.c_float(0.0)
        cp = self.d.contents.connect_port
        for k, b in enumerate(self.ins + self.outs):
            cp(self.h, k, b)
        cp(self.h, n_in + len(g.DEC_OUT), C.cast(C.pointer(self.ctrl), C.POINTER(C.c_float)))

    def run(self, n):
        self.d.contents.run(self.h, n)


def fill(inst, n, active, rng, neg_zero=False):
    for i, buf in enumerate(inst.ins):
        if i in active:
            for k in range(n):
                buf[k] = f32(rng.uniform(-1, 1))
        else:
            for k in range(n):
                buf[k] = -0.0 if neg_zero else 0.0
    for buf in inst.outs:
        for k in range(n):
            buf[k] = float("nan")


def check(inst, M, n, what):
    worst = 0.0
    for o, row in enumerate(M):
        out = inst.outs[o]
        terms = [(inst.ins[i], gi) for i, gi in enumerate(row) if gi != 0.0]
        for k in range(n):
            ref = sum(gi * b[k] for b, gi in terms)
            v = out[k]
            assert v == v, "%s: output %d sample %d not written" % (what, o, k)
            if all(b[k] == 0 for b, _ in terms):
                assert v == 0.0, "%s: output %d sample %d should be 0, is %r" % (what, o, k, v)
            worst = max(worst, abs(v - ref))
    assert worst < 2e-5, "%s: max error %g" % (what, worst)
    return worst


rng = random.Random(1)
ALL35 = set(range(len(g.POSITIONS)))
SEVEN1 = {0, 1, 2, 3, 4, 5, 9, 10}
master = Inst("master", len(g.POSITIONS))
cases = [("all 35 positions", ALL35, 1024), ("stereo FL+FR", {0, 1}, 1024), ("7.1 positions", SEVEN1, 1000),
         ("silent (+0.0)", set(), 512), ("silent (-0.0)", set(), 512, True), ("all again", ALL35, 63),
         ("single sample", ALL35, 1), ("odd positions", {i for i in ALL35 if i % 2}, 130),
         ("height only", {11, 12, 13, 14, 15, 16, 17}, 256)]
for name in g.LAYOUTS:
    master.ctrl.value = float(g.LAYOUT_INDEX[name])
    for case in cases:
        what, act, n = case[:3]
        fill(master, n, act, rng, neg_zero=len(case) > 3)
        master.run(n)
        err = check(master, FULL[name], n, "master %s %s" % (name, what))
        print("master   %-8s %-17s n=%-5d max error %.2e" % (name, what, n, err))
for value, expect in ((3.4, "stereo"), (-1.0, "7.1"), (99.0, "stereo"), (float("nan"), "7.1"), (1.0, "5.1")):
    master.ctrl.value = value
    fill(master, 256, ALL35, rng)
    master.run(256)
    check(master, FULL[expect], 256, "master Layout=%r" % value)
    print("master   Layout=%-6r -> %-8s OK" % (value, expect))

dec = Inst("master_decoder", g.NCH)
for name in g.LAYOUTS:
    for act, n, what in ((set(range(g.NCH)), 1024, "all 64 active"), (set(range(9)), 700, "orders 0-2 only")):
        dec.ctrl.value = float(g.LAYOUT_INDEX[name])
        fill(dec, n, act, rng)
        dec.run(n)
        err = check(dec, DEC[name], n, "decoder %s %s" % (name, what))
        print("decoder  %-8s %-17s n=%-5d max error %.2e" % (name, what, n, err))
dec.ctrl.value = 2.0
fill(dec, 512, set(), rng)
dec.run(512)
check(dec, DEC["5.1-side"], 512, "decoder silent")
print("decoder  silent input -> exact zeros OK")

if BENCH:
    def bench(inst, n=1024, reps=20000):
        for _ in range(300):
            inst.run(n)
        t = time.perf_counter()
        for _ in range(reps):
            inst.run(n)
        return (time.perf_counter() - t) / reps * 1e6

    print("\nbenchmark, us per 1024-sample block:")
    for lay in ("7.1", "stereo"):
        master.ctrl.value = float(g.LAYOUT_INDEX[lay])
        for what, act in (("stereo stream", {0, 1}), ("7.1 stream", SEVEN1), ("all 35 positions", ALL35)):
            fill(master, 1024, act, rng)
            print("  master  %-7s %-17s %7.2f" % (lay, what, bench(master)))
    dec.ctrl.value = 0.0
    fill(dec, 1024, set(range(g.NCH)), rng)
    print("  decoder 7.1     64 channels       %7.2f" % bench(dec))

print("\nall checks passed")
