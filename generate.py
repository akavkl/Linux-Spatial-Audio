#!/usr/bin/env python3
"""Linux Spatial Audio: build and configure the PipeWire Master (v2).

v2 renders for whatever output the Master plays into (see docs/plan-v2.md):
headphones, speakers with HRTF virtual speakers, or pass-through, for any
layout. The Rust LADSPA plugin in matrix-plugin/ (its renderer in core/, the
lsa-core crate) computes its decoders at runtime from the device's channels;
this script provides

  - the reference maths the plugin is tested against (pure Python):
    spherical harmonics (ACN/SN3D, 7th order), the speaker hull with
    imaginary speakers, VBAP, the AllRAD decoder for the Ambisonics scene and
    the 1:1 + VBAP router for channel beds;
  - core/src/positions.rs (the 35 PipeWire positions and their
    directions), which the plugin compiles in;
  - building and installing the plugin (~/.local/lib/ladspa/master-ambisonics.so,
    replaced atomically), the PipeWire config (three filter-chain modules:
    the Master, Master Ambisonics and Master Objects; 60-spatial-audio.conf), the WirePlumber script (from
    wireplumber/spatial-audio.lua), and the Rust programs of control/: the
    spatial-audio command and the spatial-audio-gui GUI (~/.local/bin), with
    the GUI's menu entry (~/.local/share/applications/spatial-audio.desktop),
    and a drop-in for PipeWire's user service
    (~/.config/systemd/user/pipewire.service.d/60-spatial-audio.conf,
    MemorySwapMax=0: the plugins run in the daemon, and memory read back
    from swap inside the audio callback stalls it); v1's script and config
    are removed.

Directions are PipeWire's own (spa/param/audio/raw.h), azimuth positive to the
left, except TSL/TSR: raw.h lists elevation 0 for these "top side" speakers;
they are placed at elevation 30 (ITU-R BS.2051 U+090/U-090).

Run: python3 generate.py [--from STAGE | --only STAGE | --check | --build]
                         [--clean] [--intrinsics]

It works in stages, in this order:
  check         self-test the reference maths
  plugin        build the plugin (first positions.rs is written)
  control       build the command and the GUI (first positions.rs is written)
  install       copy the built files and write the configuration files into the
                home directory. It finds out by itself which install it is:
                with anything of Linux Spatial Audio's there (an installed file
                or ~/.config/spatial-audio) a dirty one, which keeps the
                configuration; with nothing there a clean one
  restart       reload systemd's user units and restart PipeWire,
                pipewire-pulse and WirePlumber, so that the plugin and the
                sinks load (this cuts the sound for a moment)

  (no option)   every stage
  --from STAGE  that stage and the ones after it
  --only STAGE  that stage alone
                An install without the stages that build takes what they built
                last (kept in target/generate of matrix-plugin/ and control/;
                what cargo builds by other means is not taken) and says when
                that was. With one of those files missing, or built from other
                positions than this script has now, nothing is done
  --check       the check stage: write and build nothing
  --build       the stages up to control (nothing installed, deleted or
                restarted)
  --clean       force a clean install: at the end of the install stage, delete
                ~/.config/spatial-audio (settings.ini, the EQ curves, the
                GUI's preferences; no copy is kept). This project's own
                PipeWire, WirePlumber and systemd files are written new by
                every install; other PipeWire and WirePlumber configuration,
                WirePlumber's state, the caches and the backups stay
  --intrinsics  build the hand-written AVX2/FMA kernel (runtime CPU check,
                portable fallback) instead of the default portable kernel
                auto-vectorized for this CPU (-C target-cpu=native)
"""
import argparse
import fcntl
import math
import os
import shutil
import subprocess
import sys
import time

N = 7                      # Ambisonics order
NCH = (N + 1) ** 2         # 64

HOME = os.path.expanduser("~")
PROJECT = os.path.dirname(os.path.abspath(__file__))
GENERATOR = os.path.join(PROJECT, "generate.py")
# The renderer (lsa-core), which the plugin and the Android port use by path.
CORE = os.path.join(PROJECT, "core")
CRATE = os.path.join(PROJECT, "matrix-plugin")
POSITIONS_RS = os.path.join(CORE, "src", "positions.rs")
BUILT_SO = os.path.join(CRATE, "target", "release", "libmaster_ambisonics.so")
PLUGIN_SO = os.path.join(HOME, ".local/lib/ladspa/master-ambisonics.so")
PW_CONF = os.path.join(HOME, ".config/pipewire/pipewire.conf.d/60-spatial-audio.conf")
WP_SCRIPT = os.path.join(HOME, ".local/share/wireplumber/scripts/spatial-audio.lua")
WP_CONF = os.path.join(HOME, ".config/wireplumber/wireplumber.conf.d/60-spatial-audio.conf")
LUA_TEMPLATE = os.path.join(PROJECT, "wireplumber", "spatial-audio.lua")
# The command and the GUI (Rust, control/); nothing at runtime is Python.
CONTROL = os.path.join(PROJECT, "control")
BUILT_CLI = os.path.join(CONTROL, "target", "release", "spatial-audio")
BUILT_GUI = os.path.join(CONTROL, "target", "release", "spatial-audio-gui")
CLI_DEST = os.path.join(HOME, ".local/bin/spatial-audio")
GUI_DEST = os.path.join(HOME, ".local/bin/spatial-audio-gui")
DESKTOP_DEST = os.path.join(HOME, ".local/share/applications/spatial-audio.desktop")
PW_SERVICE_DROPIN = os.path.join(HOME, ".config/systemd/user/pipewire.service.d/60-spatial-audio.conf")
# The user's configuration: settings.ini, the EQ curves (eq/), the GUI's
# preferences (gui.ini). Kept by a dirty install, deleted by --clean.
SETTINGS_DIR = os.path.join(HOME, ".config/spatial-audio")
# Everything an install writes outside the project.
INSTALLED_FILES = [PLUGIN_SO, PW_CONF, WP_SCRIPT, WP_CONF, CLI_DEST, GUI_DEST, DESKTOP_DEST, PW_SERVICE_DROPIN]
SERVICES = ["pipewire.service", "pipewire-pulse.service", "wireplumber.service"]
# What a run does, in order (the docstring says what each one is).
STAGES = ["check", "plugin", "control", "install", "restart"]
# What each build stage built last, for the install: copies, because
# target/release holds whatever cargo built last (its release tests build the
# command and the GUI there without this CPU's tuning). The positions.rs a
# build was made from is kept beside it.
LAST = {
    "plugin": [os.path.join(CRATE, "target", "generate", "libmaster_ambisonics.so")],
    "control": [os.path.join(CONTROL, "target", "generate", f) for f in ("spatial-audio", "spatial-audio-gui")],
}
# v1's files, removed on install so only one script and one config are active.
V1_FILES = [
    os.path.join(HOME, ".config/pipewire/pipewire.conf.d/60-master-ambisonics.conf"),
    os.path.join(HOME, ".local/share/wireplumber/scripts/master-ambisonics.lua"),
    os.path.join(HOME, ".config/wireplumber/wireplumber.conf.d/60-master-ambisonics.conf"),
]

# Gains this small are rounding noise; in 32-bit float they do not change the
# output, so they are stored as exact zeros and the plugin skips them.
ZERO = 1e-12

# Every named position PipeWire has (enum spa_audio_channel), in enum order:
# (name, azimuth deg, elevation deg)
POSITIONS = [
    ("FL", 30, 0), ("FR", -30, 0), ("FC", 0, 0), ("LFE", 0, -30),
    ("SL", 90, 0), ("SR", -90, 0), ("FLC", 22.5, 0), ("FRC", -22.5, 0),
    ("RC", 180, 0), ("RL", 110, 0), ("RR", -110, 0), ("TC", 0, 90),
    ("TFL", 30, 30), ("TFC", 0, 30), ("TFR", -30, 30), ("TRL", 110, 30),
    ("TRC", 180, 30), ("TRR", -110, 30), ("RLC", 135, 0), ("RRC", -135, 0),
    ("FLW", 60, 0), ("FRW", -60, 0), ("LFE2", 0, -30), ("FLH", 22.5, 30),
    ("FCH", 0, 30), ("FRH", -22.5, 30), ("TFLC", 45, 30), ("TFRC", -45, 30),
    ("TSL", 90, 30), ("TSR", -90, 30), ("LLFE", 45, -30), ("RLFE", -45, -30),
    ("BC", 0, -30), ("BLC", 45, -30), ("BRC", -45, -30),
]
NAMES = [n for n, _, _ in POSITIONS]
IDX = {n: i for i, n in enumerate(NAMES)}
POS = {n: (a, e) for n, a, e in POSITIONS}
NPOS = len(POSITIONS)
# Low-frequency channels: never part of the scene or of speaker panning.
LFE_POSITIONS = ("LFE", "LFE2", "LLFE", "RLFE")

# Standard layouts, used by the self-test printout and the tests.
STANDARD_LAYOUTS = {
    "7.1": ["FL", "FR", "FC", "LFE", "RL", "RR", "SL", "SR"],
    "5.1": ["FL", "FR", "FC", "LFE", "RL", "RR"],
    "5.1-side": ["FL", "FR", "FC", "LFE", "SL", "SR"],
    "stereo": ["FL", "FR"],
    "7.1.4": ["FL", "FR", "FC", "LFE", "RL", "RR", "SL", "SR", "TFL", "TFR", "TRL", "TRR"],
}

# Imaginary speakers: added in every horizontal gap wider than this, and at a
# pole unless a real speaker is within POLE_REACH of it.
MAX_GAP = 120.0
POLE_REACH = 20.0
RING_EL = 60.0             # speakers with |el| below this count for horizontal gaps

# ---------------------------------------------------------------- maths
def unit(az, el):
    a, e = math.radians(az), math.radians(el)
    return (math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e))


def dot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def cross(u, v):
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])


def sub(u, v):
    return (u[0] - v[0], u[1] - v[1], u[2] - v[2])


def legendre_assoc(nmax, x):
    """P[n][m] for 0<=m<=n<=nmax, without Condon-Shortley phase."""
    P = [[0.0] * (nmax + 1) for _ in range(nmax + 1)]
    s = math.sqrt(max(0.0, 1.0 - x * x))
    pmm = 1.0
    for m in range(nmax + 1):
        if m > 0:
            pmm *= (2 * m - 1) * s
        P[m][m] = pmm
        if m + 1 <= nmax:
            P[m + 1][m] = x * (2 * m + 1) * pmm
        for n in range(m + 2, nmax + 1):
            P[n][m] = ((2 * n - 1) * x * P[n - 1][m] - (n + m - 1) * P[n - 2][m]) / (n - m)
    return P


def sh(az, el, order=N):
    """Real spherical harmonics, ACN order, SN3D normalisation (AmbiX)."""
    a, e = math.radians(az), math.radians(el)
    P = legendre_assoc(order, math.sin(e))
    y = [0.0] * ((order + 1) ** 2)
    for n in range(order + 1):
        for m in range(-n, n + 1):
            am = abs(m)
            norm = math.sqrt((2.0 if am else 1.0) * math.factorial(n - am) / math.factorial(n + am))
            trig = math.cos(am * a) if m >= 0 else math.sin(am * a)
            y[n * n + n + m] = norm * P[n][am] * trig
    return y


def legendre_p(n, x):
    p0, p1 = 1.0, x
    if n == 0:
        return p0
    for k in range(2, n + 1):
        p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
    return p1


def gauss_legendre(k):
    """Nodes and weights on [-1, 1] (Newton iteration)."""
    xs, ws = [], []
    for i in range(1, k + 1):
        x = math.cos(math.pi * (i - 0.25) / (k + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for j in range(2, k + 1):
                p0, p1 = p1, ((2 * j - 1) * x * p1 - (j - 1) * p0) / j
            dp = k * (x * p1 - p0) / (x * x - 1.0)
            dx = p1 / dp
            x -= dx
            if abs(dx) < 1e-15:
                break
        xs.append(x)
        ws.append(2.0 / ((1.0 - x * x) * dp * dp))
    return xs, ws


def sphere_grid(degree):
    """Product Gauss grid, exact for spherical polynomials up to `degree`."""
    k = degree // 2 + 1
    nl = degree + 1
    xs, ws = gauss_legendre(k)
    pts = []
    for x, w in zip(xs, ws):
        el = math.degrees(math.asin(x))
        for j in range(nl):
            az = -180.0 + 360.0 * j / nl
            pts.append((az, el, w * 2.0 * math.pi / nl))
    return pts


def max_re_weights(order):
    re = math.cos(2.4068 / (order + 1.5098))   # Zotter & Frank approximation
    return [legendre_p(n, re) for n in range(order + 1)]


def solve3(m, b):
    """Solve 3x3 m * x = b (m given as 3 column vectors)."""
    c0, c1, c2 = m
    det = dot(c0, cross(c1, c2))
    x0 = dot(b, cross(c1, c2)) / det
    x1 = dot(c0, cross(b, c2)) / det
    x2 = dot(c0, cross(c1, b)) / det
    return x0, x1, x2


MASK64 = (1 << 64) - 1
NONE = -1


def shuffle(v):
    """Deterministic xorshift64 shuffle, the same sequence as geometry.rs."""
    x = 0x9E3779B97F4A7C15
    for i in range(len(v) - 1, 0, -1):
        x ^= (x << 13) & MASK64
        x ^= x >> 7
        x ^= (x << 17) & MASK64
        j = x % (i + 1)
        v[i], v[j] = v[j], v[i]


def sphere_hull(v):
    """Convex hull of distinct points on the unit sphere: faces wound
    counter-clockwise seen from outside, and adj[f][k], the face across edge
    (f[k], f[k+1]). Incremental with conflict lists in a fixed shuffled order
    (expected O(n log n)); step for step the same as geometry.rs's
    `sphere_hull`, so both pick the same triangles for cocircular points."""
    EPS = 1e-10
    n = len(v)
    assert n >= 4, "a hull needs 4 points"

    def first_max(f):
        best, bv = 0, f(0)
        for i in range(1, n):
            x = f(i)
            if x > bv:
                best, bv = i, x
        return best

    i0 = 0
    i1 = first_max(lambda i: dot(sub(v[i], v[i0]), sub(v[i], v[i0])))

    def line(i):
        c = cross(sub(v[i1], v[i0]), sub(v[i], v[i0]))
        return dot(c, c)
    i2 = first_max(line)
    n0 = cross(sub(v[i1], v[i0]), sub(v[i2], v[i0]))
    i3 = first_max(lambda i: abs(dot(n0, sub(v[i], v[i0]))))
    assert abs(dot(n0, sub(v[i3], v[i0]))) > EPS, "points are coplanar"

    def above(f, q):
        a, b, c = v[f[0]], v[f[1]], v[f[2]]
        return dot(cross(sub(b, a), sub(c, a)), sub(v[q], a)) > EPS

    centre = [(v[i0][k] + v[i1][k] + v[i2][k] + v[i3][k]) / 4.0 for k in range(3)]
    faces = []
    for f in ([i0, i1, i2], [i0, i1, i3], [i0, i2, i3], [i1, i2, i3]):
        a, b, c = v[f[0]], v[f[1]], v[f[2]]
        out = dot(cross(sub(b, a), sub(c, a)), sub(a, centre)) > 0.0
        faces.append(f if out else [f[0], f[2], f[1]])
    adj = [[NONE] * 3 for _ in range(4)]
    for f in range(4):
        for k in range(3):
            a, b = faces[f][k], faces[f][(k + 1) % 3]
            adj[f][k] = next(g for g in range(4)
                             if any(faces[g][j] == b and faces[g][(j + 1) % 3] == a for j in range(3)))
    alive = [True] * 4
    outside = [[] for _ in range(4)]
    conflict = [NONE] * n
    order = [i for i in range(n) if i not in (i0, i1, i2, i3)]
    shuffle(order)
    for q in order:
        for f in range(4):
            if above(faces[f], q):
                conflict[q] = f
                outside[f].append(q)
                break

    mark = [False] * 4
    start_of, end_of = [NONE] * n, [NONE] * n
    for q in order:
        f0 = conflict[q]
        if f0 == NONE:
            continue
        visible, stack = [], [f0]
        mark[f0] = True
        while stack:
            f = stack.pop()
            visible.append(f)
            for k in range(3):
                g = adj[f][k]
                if not mark[g] and above(faces[g], q):
                    mark[g] = True
                    stack.append(g)
        fresh = []
        for f in visible:
            for k in range(3):
                g = adj[f][k]
                if mark[g]:
                    continue
                a, b = faces[f][k], faces[f][(k + 1) % 3]
                nf = len(faces)
                faces.append([a, b, q])
                adj.append([g, NONE, NONE])
                alive.append(True)
                outside.append([])
                mark.append(False)
                j = next(j for j in range(3) if faces[g][j] == b and faces[g][(j + 1) % 3] == a)
                adj[g][j] = nf
                start_of[a] = nf
                end_of[b] = nf
                fresh.append(nf)
        for nf in fresh:
            a, b, _ = faces[nf]
            adj[nf][1] = start_of[b]
            adj[nf][2] = end_of[a]
        for f in visible:
            alive[f] = False
            mark[f] = False
            moved, outside[f] = outside[f], []
            for p in moved:
                if p == q:
                    continue
                conflict[p] = NONE
                for nf in fresh:
                    if above(faces[nf], p):
                        conflict[p] = nf
                        outside[nf].append(p)
                        break
    index = [NONE] * len(faces)
    tris = []
    for f, face in enumerate(faces):
        if alive[f]:
            index[f] = len(tris)
            tris.append(tuple(face))
    adj = [[index[g] for g in adj[f]] for f in range(len(faces)) if alive[f]]
    return tris, adj


def flip_degenerate(v, real, tris, adj):
    """Where 4 points of two neighbouring faces lie on one circle, flip their
    quad to the preferred diagonal: joining two real points beats touching an
    imaginary one; then the shorter; then the one whose midpoint is nearer
    the horizon. Same loop order as geometry.rs."""
    EPS = 1e-9

    def key(i, j):
        m = (v[i][0] + v[j][0], v[i][1] + v[j][1], v[i][2] + v[j][2])
        l = math.sqrt(dot(m, m))
        return (1 if (real[i] and real[j]) else 0, dot(v[i], v[j]), -abs(m[2] / l))

    def better(a, b, c, d):
        ka, kc = key(a, b), key(c, d)
        if ka[0] != kc[0]:
            return kc[0] > ka[0]
        if abs(ka[1] - kc[1]) > EPS:
            return kc[1] > ka[1]
        return kc[2] > ka[2] + EPS

    changed, rounds = True, 0
    while changed and rounds < 4 * len(tris):
        changed = False
        rounds += 1
        for f in range(len(tris)):
            for k in range(3):
                a, b, c = tris[f][k], tris[f][(k + 1) % 3], tris[f][(k + 2) % 3]
                g = adj[f][k]
                j = next(j for j in range(3) if tris[g][j] == b and tris[g][(j + 1) % 3] == a)
                d = tris[g][(j + 2) % 3]
                nrm = cross(sub(v[b], v[a]), sub(v[c], v[a]))
                if abs(dot(nrm, sub(v[d], v[a]))) > EPS * math.sqrt(dot(nrm, nrm)) or not better(a, b, c, d):
                    continue
                fb, fc = adj[f][(k + 1) % 3], adj[f][(k + 2) % 3]
                ga, gd = adj[g][(j + 1) % 3], adj[g][(j + 2) % 3]
                tris[f] = (a, d, c)
                adj[f] = [ga, g, fc]
                tris[g] = (d, b, c)
                adj[g] = [gd, fb, f]
                for h, frm, to in ((ga, g, f), (fb, f, g)):
                    adj[h] = [to if x == frm else x for x in adj[h]]
                changed = True
                break


def group_directions(vecs):
    """Indices sharing each direction (unit vectors equal to 1e-9), in order
    of first appearance (as geometry.rs's group_directions)."""
    q = lambda x: math.floor(x * 1e9 + 0.5)
    idx = sorted(range(len(vecs)), key=lambda i: (q(vecs[i][0]), q(vecs[i][1]), q(vecs[i][2]), i))
    groups = []
    for n, i in enumerate(idx):
        if n > 0 and [q(x) for x in vecs[idx[n - 1]]] == [q(x) for x in vecs[i]]:
            groups[-1].append(i)
        else:
            groups.append([i])
    groups.sort(key=lambda g: g[0])
    return groups


class Mesh:
    """A hull of directions with adjacency, unit inward edge-plane normals
    and the faces around each vertex (as geometry.rs's Mesh)."""

    def __init__(self, vecs, real):
        self.vecs = vecs
        self.tris, self.adj = sphere_hull(vecs)
        flip_degenerate(vecs, real, self.tris, self.adj)
        self.edge_n = []
        for t in self.tris:
            ns = []
            for k in range(3):
                c = cross(vecs[t[k]], vecs[t[(k + 1) % 3]])
                l = math.sqrt(dot(c, c))
                ns.append((c[0] / l, c[1] / l, c[2] / l))
            self.edge_n.append(ns)
        self.around = [[] for _ in vecs]
        for f, t in enumerate(self.tris):
            for i in t:
                self.around[i].append(f)

    def locate(self, u, hint=0):
        """Walk from face `hint` to the face whose cone holds u; returns it
        and u's barycentric coordinates."""
        f = min(hint, len(self.tris) - 1)
        for _ in range(len(self.tris)):
            s = [dot(e, u) for e in self.edge_n[f]]
            k = 0 if (s[0] <= s[1] and s[0] <= s[2]) else (1 if s[1] <= s[2] else 2)
            if s[k] >= -1e-12:
                break
            f = self.adj[f][k]
        t = self.tris[f]
        return f, solve3([self.vecs[t[0]], self.vecs[t[1]], self.vecs[t[2]]], u)


def wrap180(a):
    """Azimuth into [-180, 180)."""
    return (a + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------- layouts
def speaker_set(device_positions, angles):
    """The device's real speakers (not LFE) as (name, (az, el)), in enum order.
    A device without any (only MONO / AUX channels) gets FL/FR, which
    PipeWire's channel mixer folds onto its channels."""
    real = [p for p in NAMES if p in device_positions and p not in LFE_POSITIONS]
    if not real:
        real = ["FL", "FR"]
    return [(p, tuple(angles.get(p, POS[p]))) for p in real]


def imaginary_speakers(real_dirs):
    """Directions (az, el) that close the hull where the layout has no speakers."""
    imag = []
    ring = sorted(az % 360.0 for az, el in real_dirs if abs(el) < RING_EL)
    uniq = []
    for a in ring:
        if not uniq or a - uniq[-1] > 1e-9:
            uniq.append(a)
    if not uniq:
        uniq = [0.0]
        imag.append((0.0, 0.0))
    for i, a in enumerate(uniq):
        b = uniq[i + 1] if i + 1 < len(uniq) else uniq[0] + 360.0
        gap = b - a
        if gap > MAX_GAP + 1e-9:
            k = math.ceil(gap / MAX_GAP - 1e-9) - 1
            for j in range(1, k + 1):
                imag.append((wrap180(a + gap * j / (k + 1)), 0.0))
    if not any(el > 90.0 - POLE_REACH for _, el in real_dirs):
        imag.append((0.0, 90.0))
    if not any(el < -90.0 + POLE_REACH for _, el in real_dirs):
        imag.append((0.0, -90.0))
    return imag


FLAT_EL = 15.0             # "near the horizon" for handing on a horizontal imaginary speaker


class Hull:
    """Real + imaginary speakers, their convex hull, and VBAP with each
    imaginary speaker's share handed on, equal-power, to its real hull
    neighbours: a pole to all of them, a horizontal one only to those near the
    horizon (if it has any), so a back source doesn't leak into height
    speakers. Every pan is renormalised to unit power, since handed-on shares
    can add up on a speaker that is already playing."""

    def __init__(self, real_dirs, extra_imag=()):
        self.n_real = len(real_dirs)
        self.imag = imaginary_speakers(real_dirs)
        for e in extra_imag:              # virtual speakers without a pair (M5)
            u = unit(*e)
            if not any(dot(u, unit(*d)) > 1.0 - 1e-12 for d in list(real_dirs) + self.imag):
                self.imag.append(tuple(e))
        self.members = group_directions([unit(*d) for d in real_dirs])
        nu = len(self.members)
        vecs = [unit(*real_dirs[m[0]]) for m in self.members] + [unit(*d) for d in self.imag]
        self.mesh = Mesh(vecs, [i < nu for i in range(len(vecs))])
        self.redist = {}
        for k, im in enumerate(self.imag):
            ii = nu + k
            nb = sorted({r for f in self.mesh.around[ii] for v in self.mesh.tris[f] if v < nu
                         for r in self.members[v]})
            if abs(im[1]) < RING_EL:
                flat = [r for r in nb if abs(real_dirs[r][1]) <= FLAT_EL]
                if flat:
                    nb = flat
            self.redist[ii] = [(r, 1.0 / math.sqrt(len(nb))) for r in nb]
        # An extra imaginary point among other imaginary ones has no real
        # neighbour, so its share would vanish (whole directions silent): it
        # takes the gains the hull without the extra points gives its direction
        # (as the plugin's geometry.rs does).
        if extra_imag and any(not self.redist[nu + k] for k in range(len(self.imag))):
            base = type(self)(real_dirs)
            for k, im in enumerate(self.imag):
                if not self.redist[nu + k]:
                    self.redist[nu + k] = [(r, g) for r, g in enumerate(base.pan(*im)) if g != 0.0]

    def pan(self, az, el):
        """VBAP gains for the real speakers, unit power."""
        f, g = self.mesh.locate(unit(az, el), 0)
        g = [max(0.0, x) for x in g]
        nrm = math.sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2])
        out = [0.0] * self.n_real
        for si, gs in zip(self.mesh.tris[f], g):
            gs = gs / nrm
            if gs == 0.0:
                continue
            if si < len(self.members):
                m = self.members[si]
                share = gs / math.sqrt(len(m))
                for r in m:
                    out[r] += share
            else:
                for r, tg in self.redist[si]:
                    out[r] += gs * tg
        p = math.sqrt(sum(x * x for x in out))
        return [x / p for x in out] if p > 0.0 else out


def allrad_decoder(real_dirs, extra_imag=()):
    """AllRAD (max-rE) decoder: rows = real speakers, cols = 64 ACN channels,
    energy-normalised so the mean output energy over the sphere is 1."""
    hull = Hull(real_dirs, extra_imag)
    grid = sphere_grid(2 * N + 7)          # degree 21, as recommended for AllRAD
    a = max_re_weights(N)
    D = [[0.0] * NCH for _ in real_dirs]
    for az, el, w in grid:
        g = hull.pan(az, el)
        y = sh(az, el)
        row = [w / (4 * math.pi) * (2 * n + 1) * a[n] * y[n * n + n + m]
               for n in range(N + 1) for m in range(-n, n + 1)]
        for r, gs in enumerate(g):
            if gs == 0.0:
                continue
            Dr = D[r]
            for c in range(NCH):
                Dr[c] += gs * row[c]
    e_sum, w_sum = 0.0, 0.0
    for az, el, w in grid:
        y = sh(az, el)
        o = [sum(r[c] * y[c] for c in range(NCH)) for r in D]
        e_sum += w * sum(x * x for x in o)
        w_sum += w
    scale = 1.0 / math.sqrt(e_sum / w_sum)
    return [[x * scale for x in r] for r in D]


def clean(x):
    return x if abs(x) > ZERO else 0.0


# ---------------------------------------------------------------- speakers mode (M5)
ELEVATED_REACH = 60.0
PAIR_TOL = 0.5


def _in_wide_gap(ring, az):
    if not ring:
        return True
    r = sorted(a % 360.0 for a in ring)
    a = az % 360.0
    for k in range(len(r)):
        lo, hi = r[k], (r[k + 1] if k + 1 < len(r) else r[0] + 360.0)
        x = a + 360.0 if a < lo else a
        if lo <= x <= hi:
            return hi - lo > MAX_GAP
    return False


def virtual_speakers(device_positions, angles, virtual="auto"):
    """Speakers mode: (virtual position names in enum order, their (left, right)
    real pair, targets dropped for want of a pair). As virt.rs. The targets are
    the Master's own positions: there is no target layout (user, 2026-12-07)."""
    real = [n for n, _ in speaker_set(device_positions, angles)]
    d = lambda p: tuple(angles.get(p, POS[p]))
    names = list(NAMES)
    if virtual.strip() == "auto":
        ring = [d(r)[0] for r in real if abs(d(r)[1]) < RING_EL]
        virt = []
        for t in names:
            if t in LFE_POSITIONS or t in device_positions or t in real:
                continue
            az, el = d(t)
            if abs(el) <= FLAT_EL:
                if _in_wide_gap(ring, az):
                    virt.append(t)
            elif not any(abs(d(r)[1]) > FLAT_EL and math.copysign(1, d(r)[1]) == math.copysign(1, el)
                         and math.degrees(math.acos(max(-1.0, min(1.0, dot(unit(*d(r)), unit(az, el))))))
                         <= ELEVATED_REACH for r in real):
                virt.append(t)
    elif virtual.strip() in ("none", ""):
        virt = []
    else:
        virt = [t for t in (x.strip() for x in virtual.split(",")) if t
                and t not in LFE_POSITIONS and t not in device_positions and t not in real]
    virt = sorted(set(virt), key=lambda n: IDX[n])
    pairs = [(a, b) for a in real for b in real
             if d(a)[0] > PAIR_TOL and abs(wrap180(d(a)[0] + d(b)[0])) <= PAIR_TOL and abs(d(a)[1] - d(b)[1]) <= PAIR_TOL]
    if any(abs(d(a)[1]) <= FLAT_EL for a, _ in pairs):
        pairs = [p for p in pairs if abs(d(p[0])[1]) <= FLAT_EL]
    front = rear = None
    for p in pairs:                      # first minimum, last maximum (as Rust's min_by / max_by)
        if front is None or abs(d(p[0])[0]) < abs(d(front[0])[0]):
            front = p
        if rear is None or abs(d(p[0])[0]) >= abs(d(rear[0])[0]):
            rear = p
    kept, out_pairs, dropped = [], [], []
    for v in virt:
        p = front if abs(wrap180(d(v)[0])) <= 90.0 else rear
        if p is None:
            dropped.append(v)
        else:
            kept.append(v)
            out_pairs.append(p)
    return kept, out_pairs, dropped


def scene_matrix(device_positions, angles, v=None):
    """Master Ambisonics: gains [35 outputs][64 ACN]; LFE outputs stay silent.
    With v = virtual_speakers(...): AllRAD over real + virtual speakers, and
    returns (G, gains [V][64] to the virtual feeds)."""
    real = speaker_set(device_positions, angles)
    virt, _, dropped = v if v else ([], [], [])
    dirs = [d for _, d in real] + [tuple(angles.get(p, POS[p])) for p in virt]
    D = allrad_decoder(dirs, [tuple(angles.get(p, POS[p])) for p in dropped])
    G = [[0.0] * NCH for _ in range(NPOS)]
    for (name, _), row in zip(real, D):
        G[IDX[name]] = [clean(x) for x in row]
    if v is None:
        return G
    return G, [[clean(x) for x in row] for row in D[len(real):]]


def bed_matrix(device_positions, angles, lfe_gain_db=0.0, v=None):
    """Master (channel beds), speakers / pass-through: gains [35 outputs][35 inputs].
    A channel the device has goes 1:1 to it; any other is panned with VBAP over
    the device's speakers; LFE-type channels go to an LFE output, else to the
    front pair at -6 dB each (else equally to all speakers)."""
    real = speaker_set(device_positions, angles)
    names = [n for n, _ in real]
    virt, _, dropped = v if v else ([], [], [])
    hull = Hull([d for _, d in real] + [tuple(angles.get(p, POS[p])) for p in virt],
                [tuple(angles.get(p, POS[p])) for p in dropped])
    GV = [[0.0] * NPOS for _ in virt]
    lfe_outs = [p for p in NAMES if p in device_positions and p in LFE_POSITIONS]
    lfe_g = 10.0 ** (lfe_gain_db / 20.0)
    G = [[0.0] * NPOS for _ in range(NPOS)]
    for i, p in enumerate(NAMES):
        if p in LFE_POSITIONS:
            if p in lfe_outs:
                G[IDX[p]][i] = lfe_g
            elif lfe_outs:
                G[IDX["LFE" if "LFE" in lfe_outs else lfe_outs[0]]][i] = lfe_g
            elif "FL" in names and "FR" in names:
                G[IDX["FL"]][i] = G[IDX["FR"]][i] = 0.5 * lfe_g
            else:
                for n in names:
                    G[IDX[n]][i] = lfe_g / len(names)
        elif p in names:
            G[IDX[p]][i] = 1.0
        elif p in virt:
            GV[virt.index(p)][i] = 1.0
        else:
            gs = hull.pan(*POS[p])
            for n, g in zip(names, gs):
                G[IDX[n]][i] = clean(g)
            for k in range(len(virt)):
                GV[k][i] = clean(gs[len(names) + k])
    return G if v is None else (G, GV)


def bass_dc(device_positions, angles, crossovers, label, lfe_gain_db=0.0):
    """Bass management (v3 item 8, approach A) in pass-through, at DC, where
    the crossovers' low-pass and allpass are 1 and their high-pass 0: gains
    [35 outputs][n_in] of the beds (label "master") or the scene. Small
    speakers (`crossovers`: {name: Hz}) play nothing; each input's summed gain
    onto them (its bus) goes to the bass speakers (the device's LFE-type
    channels, else its full-range speakers), split equally; without a sub,
    LFE-type inputs go to the full-range speakers, split equally; with no
    speaker left for the bass it is dropped. The plugin's `design::bass_plan`."""
    G = bed_matrix(device_positions, angles, lfe_gain_db) if label == "master" else scene_matrix(device_positions, angles)
    real = [n for n, _ in speaker_set(device_positions, angles)]
    small = [n for n in real if n in crossovers]
    if not small:
        return G
    subs = [p for p in NAMES if p in device_positions and p in LFE_POSITIONS]
    fulls = [n for n in real if n not in crossovers]
    if label == "master" and not subs and fulls:
        lfe_g = 10.0 ** (lfe_gain_db / 20.0)
        for i, p in enumerate(NAMES):
            if p in LFE_POSITIONS:
                for row in G:
                    row[i] = 0.0
                for n in fulls:
                    G[IDX[n]][i] = lfe_g / len(fulls)
    targets = subs or fulls
    D = [row[:] for row in G]
    for i in range(len(G[0])):
        bus = sum(G[IDX[s]][i] for s in small)
        for s in small:
            D[IDX[s]][i] = 0.0
        for t in targets:
            D[IDX[t]][i] += bus / len(targets)
    return D


# ---------------------------------------------------------------- checks
def self_test():
    # Addition theorem for SN3D: sum_m Y_nm(a) Y_nm(b) = P_n(cos gamma)
    a, b = (37.0, 12.0), (-81.0, -44.0)
    ya, yb = sh(*a), sh(*b)
    cg = dot(unit(*a), unit(*b))
    for n in range(N + 1):
        s = sum(ya[n * n + n + m] * yb[n * n + n + m] for m in range(-n, n + 1))
        assert abs(s - legendre_p(n, cg)) < 1e-9, (n, s, legendre_p(n, cg))
    print("self-test: SN3D addition theorem OK (orders 0-%d)" % N)
    for name, lay in STANDARD_LAYOUTS.items():
        real = speaker_set(lay, {})
        hull = Hull([d for _, d in real])
        G = bed_matrix(lay, {})
        out = [IDX[n] for n, _ in real] + [IDX[p] for p in lay if p in LFE_POSITIONS]
        print("\n%s: imaginary speakers %s" % (name, ", ".join("(%g, %g)" % d for d in hull.imag)))
        print("  bed     " + " ".join("%6s" % NAMES[o] for o in out))
        for src in ["FL", "FC", "LFE", "SL", "RL", "RC", "TFL", "TC", "BC", "FLW"]:
            col = [G[o][IDX[src]] for o in out]
            print("  %-6s " % src + " ".join("%6.3f" % x for x in col) +
                  "   power %.3f" % sum(x * x for x in col))


# ---------------------------------------------------------------- plugin
def rs_float(x):
    s = repr(float(x))
    return s if ("." in s or "e" in s or "inf" in s) else s + ".0"


def positions_rs():
    return "\n".join([
        "// Generated by %s; edit that instead." % GENERATOR,
        "",
        "/// The PipeWire channel positions the plugin knows, in enum order.",
        "pub const N_POS: usize = %d;" % NPOS,
        "pub const NAMES: [&str; N_POS] = [%s];" % ", ".join('"%s"' % n for n in NAMES),
        "/// Direction of each position in degrees: azimuth positive to the left.",
        "pub const AZ: [f64; N_POS] = [%s];" % ", ".join(rs_float(a) for _, a, _ in POSITIONS),
        "pub const EL: [f64; N_POS] = [%s];" % ", ".join(rs_float(e) for _, _, e in POSITIONS),
        "/// Low-frequency channels: never in the scene or in speaker panning.",
        "pub const IS_LFE: [bool; N_POS] = [%s];" % ", ".join(
            "true" if n in LFE_POSITIONS else "false" for n in NAMES),
        "",
        "/// Imaginary speakers: one per horizontal gap step wider than MAX_GAP, and at a",
        "/// pole unless a real speaker is within POLE_REACH of it (degrees).",
        "pub const MAX_GAP: f64 = %s;" % rs_float(MAX_GAP),
        "pub const POLE_REACH: f64 = %s;" % rs_float(POLE_REACH),
        "pub const RING_EL: f64 = %s;" % rs_float(RING_EL),
        "/// A horizontal imaginary speaker hands on only to real neighbours this close to the horizon.",
        "pub const FLAT_EL: f64 = %s;" % rs_float(FLAT_EL),
        "/// Gains this small are stored as exact zeros.",
        "pub const ZERO: f64 = %s;" % rs_float(ZERO),
        "",
    ])


def write(path, text):
    """Through a temporary file renamed over `path`: an interrupted run leaves
    the old file or the new one, never part of one (a cut-off drop-in)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)
    print("wrote %s (%d bytes)" % (path, len(text)))


def holds(path, text):
    """Whether the file at `path` is there and holds `text`."""
    try:
        with open(path) as f:
            return f.read() == text
    except (OSError, UnicodeDecodeError):
        return False


def write_source(path, text):
    """`write`, unless the file already holds `text`: cargo builds everything
    that depends on a source file again when it is written."""
    if not holds(path, text):
        write(path, text)


def build_plugin(intrinsics, target_dir=None):
    """Build the crate (release); returns the built .so path."""
    env = dict(os.environ)
    cmd = ["cargo", "build", "--release", "--manifest-path", os.path.join(CRATE, "Cargo.toml")]
    # Named, so that a CARGO_TARGET_DIR does not move it from BUILT_SO.
    cmd += ["--target-dir", target_dir or os.path.join(CRATE, "target")]
    if intrinsics:
        cmd += ["--features", "intrinsics"]
    else:
        env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " -C target-cpu=native").strip()
    subprocess.run(cmd, env=env, check=True)
    return os.path.join(target_dir, "release", "libmaster_ambisonics.so") if target_dir else BUILT_SO


def build_control():
    """Build the command and the GUI (release, tuned for this CPU)."""
    env = dict(os.environ)
    env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " -C target-cpu=native").strip()
    subprocess.run(["cargo", "build", "--release", "--manifest-path", os.path.join(CONTROL, "Cargo.toml"),
                    "--target-dir", os.path.join(CONTROL, "target")], env=env, check=True)
    return BUILT_CLI, BUILT_GUI


def desktop_entry():
    """The GUI's menu entry (StartupWMClass = the GUI's app id)."""
    return "\n".join([
        "[Desktop Entry]",
        "Type=Application",
        "Name=Linux Spatial Audio",
        "Comment=Modes, overrides and speaker calibration for the PipeWire Master",
        "Exec=%s" % GUI_DEST,
        "Icon=audio-speakers",
        "Categories=AudioVideo;Audio;Settings;",
        "StartupWMClass=spatial-audio",
    ]) + "\n"


def install_plugin(built):
    os.makedirs(os.path.dirname(PLUGIN_SO), exist_ok=True)
    tmp = PLUGIN_SO + ".tmp"
    shutil.copyfile(built, tmp)
    os.replace(tmp, PLUGIN_SO)      # atomic: a running PipeWire keeps its mapped copy
    print("installed %s" % PLUGIN_SO)


# ---------------------------------------------------------------- config
def module(description, node, inputs, outputs, capture, playback):
    return "\n".join([
        "    { name = libpipewire-module-filter-chain",
        "      args = {",
        '        node.description = "%s"' % description,
        '        media.name = "%s"' % description,
        "        filter.graph = {",
        "          nodes = [",
        "            " + node,
        "          ]",
        "          inputs = [ %s ]" % " ".join(inputs),
        "          outputs = [ %s ]" % " ".join(outputs),
        "        }",
        "        capture.props = {",
        "\n".join("          " + x for x in capture),
        "        }",
        "        playback.props = {",
        "\n".join("          " + x for x in playback),
        "        }",
        "      }",
        "      # If the plugin cannot load, PipeWire starts without the Master.",
        "      flags = [ nofail ]",
        "    }",
    ])


def plugin_node(label, name):
    return '{ type = ladspa plugin = "%s" label = %s name = %s control = { "Serial" = 0 } }' % (
        PLUGIN_SO, label, name)


# Every plugin has 35 outputs; the playback stream carries all of them and is
# linked by name to whatever channels the device has.
OUT_PLAYBACK = ["audio.channels = %d" % NPOS, "audio.position = [ %s ]" % " ".join(NAMES)]


def master_module():
    """The Master: one smart-filter node, channel beds -> the device's speakers."""
    return module(
        description="Master (position based)",
        node=plugin_node("master", "master"),
        inputs=['"master:In %s"' % n for n in NAMES],
        outputs=['"master:Out %s"' % n for n in NAMES],
        capture=[
            'node.name = "master_position"',
            'node.description = "Master (position based)"',
            "media.class = Audio/Sink",
            "audio.channels = %d" % NPOS,
            "audio.position = [ %s ]" % " ".join(NAMES),
            "filter.smart = true",
            'filter.smart.name = "master"',
        ],
        playback=['node.name = "master_position.output"', "node.passive = true"] + OUT_PLAYBACK)


def ambisonics_module():
    """Master Ambisonics: an ordinary sink for apps that send Ambisonics; the
    WirePlumber script sends its output to the device the Master plays into."""
    return module(
        description="Master Ambisonics (7th order, ACN/SN3D)",
        node=plugin_node("master_decoder", "dec"),
        inputs=['"dec:ACN %d"' % c for c in range(NCH)],
        outputs=['"dec:Out %s"' % n for n in NAMES],
        capture=[
            'node.name = "master_ambisonics"',
            'node.description = "Master Ambisonics (7th order, ACN/SN3D)"',
            "media.class = Audio/Sink",
            "audio.channels = %d" % NCH,
            "audio.position = [ %s ]" % " ".join("AUX%d" % i for i in range(NCH)),
        ],
        playback=['node.name = "master_ambisonics.output"', "node.passive = true"] + OUT_PLAYBACK)


OBJECTS = 64


def objects_module():
    """Master Objects: 64 positioned mono objects (controls X/Y/Z/Gain/Ramp/
    Distance/Commit per object), encoded into the scene and rendered like
    Master Ambisonics; the WirePlumber script routes its output the same way."""
    return module(
        description="Master Objects (64 positioned objects)",
        node=plugin_node("master_objects", "obj"),
        inputs=['"obj:Object %d"' % k for k in range(1, OBJECTS + 1)],
        outputs=['"obj:Out %s"' % n for n in NAMES],
        capture=[
            'node.name = "master_objects"',
            'node.description = "Master Objects (64 positioned objects)"',
            "media.class = Audio/Sink",
            "audio.channels = %d" % OBJECTS,
            "audio.position = [ %s ]" % " ".join("AUX%d" % i for i in range(OBJECTS)),
        ],
        playback=['node.name = "master_objects.output"', "node.passive = true"] + OUT_PLAYBACK)


def pipewire_conf():
    return "\n".join([
        "# Linux Spatial Audio: the Master (channel beds), Master Ambisonics and",
        "# Master Objects, one plugin node each; they render for whatever device the",
        "# Master plays into.",
        "# Generated by %s; edit that instead." % GENERATOR,
        "context.modules = [",
        master_module(),
        ambisonics_module(),
        objects_module(),
        "]",
        "",
    ])


WP_CONF_TEXT = """# Load the Linux Spatial Audio script (installed by
# %s)
wireplumber.components = [
  {
    name = spatial-audio.lua, type = script/lua
    provides = custom.spatial-audio.script
  }
  # Required, and it only wants the script (as WirePlumber's own hardware.audio
  # wants its monitors): a script that cannot load is logged and skipped, and
  # WirePlumber runs without it, as PipeWire runs without a plugin that cannot
  # load (nofail). A required script would stop WirePlumber, and all audio.
  {
    type = virtual, provides = custom.spatial-audio
    wants = [ custom.spatial-audio.script ]
  }
]

wireplumber.profiles = {
  main = {
    custom.spatial-audio = required
  }
}
""" % GENERATOR


PW_SERVICE_DROPIN_TEXT = """# PipeWire's memory never goes to swap (written by
# %s): the Master's plugins run in the daemon,
# and a page read back from swap inside the audio callback stalls it.
[Service]
MemorySwapMax=0
""" % GENERATOR


def install_file(src, dst, mode=None):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    shutil.copyfile(src, tmp)
    if mode is not None:
        os.chmod(tmp, mode)
    os.replace(tmp, dst)
    print("installed %s" % dst)


def earlier_install():
    """What is there of an earlier install (any version's files, or the
    configuration one left): the first path found, or None."""
    return next((p for p in INSTALLED_FILES + [SETTINGS_DIR] + V1_FILES if os.path.lexists(p)), None)


def delete_settings():
    """The user's configuration (a clean install). Under the lock its writers
    (the command, the GUI) hold, so none is writing while it goes. A link is
    deleted, not what it points at."""
    if os.path.islink(SETTINGS_DIR):
        os.remove(SETTINGS_DIR)
    elif os.path.isdir(SETTINGS_DIR):
        lock = os.open(SETTINGS_DIR, os.O_RDONLY)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            shutil.rmtree(SETTINGS_DIR)
        finally:
            os.close(lock)
    else:
        return
    print("deleted %s" % SETTINGS_DIR)


def restart_services():
    """PipeWire loads the plugin and makes the sinks when it starts; the
    reload reads its service drop-in."""
    commands = [["systemctl", "--user", "daemon-reload"], ["systemctl", "--user", "restart"] + SERVICES]
    try:
        for cmd in commands:
            subprocess.run(cmd, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        sys.exit("not restarted (%s); to apply: %s" % (e, " && ".join(" ".join(c) for c in commands)))
    print("restarted %s" % ", ".join(SERVICES))


def parse_args():
    """The stages to run, and the options."""
    p = argparse.ArgumentParser(
        usage="python3 generate.py [--from STAGE | --only STAGE | --check | --build] [--clean] [--intrinsics]",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    # The docstring explains them.
    for option in ("--from", "--only"):
        p.add_argument(option, dest=option[2:] + "_stage", choices=STAGES, help=argparse.SUPPRESS)
    for option in ("--check", "--build", "--clean", "--intrinsics"):
        p.add_argument(option, action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    chosen = [o for o, on in (("--from", args.from_stage), ("--only", args.only_stage)) if on]
    chosen += [o for o, on in (("--check", args.check), ("--build", args.build)) if on and chosen]
    if len(chosen) > 1:
        p.error("%s do not go together" % " and ".join(chosen))
    if args.only_stage:
        stages = [args.only_stage]
    elif args.from_stage:
        stages = STAGES[STAGES.index(args.from_stage):]
    elif args.check:
        stages = ["check"]
    elif args.build:
        stages = ["check", "plugin", "control"]
    else:
        stages = STAGES
    if args.clean and "install" not in stages and not args.build:
        p.error("--clean needs the install stage")
    if args.intrinsics and "plugin" not in stages:
        p.error("--intrinsics needs the plugin stage")
    return stages, args


def last_positions(stage):
    return os.path.join(os.path.dirname(LAST[stage][0]), "positions.rs")


def keep(stage, built):
    """Copy what a build stage built to `LAST` (with the time it was built)."""
    os.makedirs(os.path.dirname(LAST[stage][0]), exist_ok=True)
    for src, dst in zip(built, LAST[stage], strict=True):
        tmp = dst + ".tmp"
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    write_source(last_positions(stage), positions_rs())


def built_before(stages):
    """The built files an install in `stages` takes from an earlier run; ends
    the run if one is missing, or was built from other positions than the
    configuration this run writes (PipeWire drops a sink whose plugin lacks a
    port the configuration names)."""
    if "install" not in stages:
        return []
    files = []
    for stage in LAST:
        if stage in stages:
            continue
        first = "first run python3 generate.py --only %s" % stage
        for path in LAST[stage]:
            if not os.path.isfile(path):
                sys.exit("not built yet: %s; %s" % (path, first))
        if not holds(last_positions(stage), positions_rs()):
            sys.exit("built from other positions than generate.py has now: %s; %s" % (" ".join(LAST[stage]), first))
        files += LAST[stage]
    return files


def install(clean):
    (built,), (built_cli, built_gui) = LAST["plugin"], LAST["control"]
    found = earlier_install()
    if clean:
        print("clean install (--clean): the configuration is reset")
    elif found:
        print("dirty install: the configuration is kept (found %s)" % found)
    else:
        print("clean install: nothing of an earlier one found")
    install_plugin(built)
    write(PW_CONF, pipewire_conf())
    install_file(LUA_TEMPLATE, WP_SCRIPT)
    write(WP_CONF, WP_CONF_TEXT)
    install_file(built_cli, CLI_DEST, 0o755)
    install_file(built_gui, GUI_DEST, 0o755)
    write(DESKTOP_DEST, desktop_entry())
    write(PW_SERVICE_DROPIN, PW_SERVICE_DROPIN_TEXT)
    for old in V1_FILES:
        if os.path.exists(old):
            os.remove(old)
            print("removed v1 file %s" % old)
    # Last: an interrupted run leaves a whole install, old or new.
    if clean:
        delete_settings()


def main():
    stages, args = parse_args()
    earlier = built_before(stages)
    if "check" in stages:
        self_test()
    # Both builds compile positions.rs.
    if "plugin" in stages or "control" in stages:
        write_source(POSITIONS_RS, positions_rs())
    if "plugin" in stages:
        built = build_plugin(args.intrinsics)
        keep("plugin", [built])
        print("built %s" % built)
    if "control" in stages:
        built = build_control()
        keep("control", built)
        print("built %s and %s" % built)
    # Build first: if it fails, the running configuration is left untouched.
    if "install" in stages:
        for path in earlier:
            print("using the last build, built %s: %s" % (
                time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(path))), path))
        install(args.clean)
        if "restart" not in stages:
            print("not restarted: it loads at PipeWire's next start (python3 generate.py --only restart)")
    if "restart" in stages:
        restart_services()


if __name__ == "__main__":
    main()
