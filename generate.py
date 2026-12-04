#!/usr/bin/env python3
"""Linux Spatial Audio: build and configure the PipeWire Master (v2 in progress).

v2 renders for whatever output the Master plays into (see docs/plan-v2.md):
headphones, speakers with HRTF virtual speakers, or pass-through, for any
layout. The Rust LADSPA plugin in matrix-plugin/ computes its decoders at
runtime from the device's channels; this script provides

  - the reference maths the plugin is tested against (pure Python):
    spherical harmonics (ACN/SN3D, 7th order), the speaker hull with
    imaginary speakers, VBAP, the AllRAD decoder for the Ambisonics scene and
    the 1:1 + VBAP router for channel beds;
  - matrix-plugin/src/positions.rs (the 35 PipeWire positions and their
    directions), which the plugin compiles in;
  - building and installing the plugin (~/.local/lib/ladspa/master-ambisonics.so,
    replaced atomically), the PipeWire config (two filter-chain modules,
    60-spatial-audio.conf), the WirePlumber script (from
    wireplumber/spatial-audio.lua) and the spatial-audio command
    (~/.local/bin); v1's script and config are removed.

Directions are PipeWire's own (spa/param/audio/raw.h), azimuth positive to the
left, except TSL/TSR: raw.h lists elevation 0 for these "top side" speakers;
they are placed at elevation 30 (ITU-R BS.2051 U+090/U-090).

Run: python3 generate.py [--check] [--build] [--intrinsics]
  (no option)   build and install everything; restart PipeWire to apply
  --check       self-test the reference maths only; write and build nothing
  --build       write positions.rs and build the plugin (no install)
  --intrinsics  the hand-written AVX2/FMA kernel (runtime CPU check, portable
                fallback) instead of the default portable kernel
                auto-vectorized for this CPU (-C target-cpu=native)
"""
import math
import os
import shutil
import subprocess
import sys

N = 7                      # Ambisonics order
NCH = (N + 1) ** 2         # 64

HOME = os.path.expanduser("~")
PROJECT = os.path.dirname(os.path.abspath(__file__))
GENERATOR = os.path.join(PROJECT, "generate.py")
CRATE = os.path.join(PROJECT, "matrix-plugin")
POSITIONS_RS = os.path.join(CRATE, "src", "positions.rs")
BUILT_SO = os.path.join(CRATE, "target", "release", "libmaster_ambisonics.so")
PLUGIN_SO = os.path.join(HOME, ".local/lib/ladspa/master-ambisonics.so")
PW_CONF = os.path.join(HOME, ".config/pipewire/pipewire.conf.d/60-spatial-audio.conf")
WP_SCRIPT = os.path.join(HOME, ".local/share/wireplumber/scripts/spatial-audio.lua")
WP_CONF = os.path.join(HOME, ".config/wireplumber/wireplumber.conf.d/60-spatial-audio.conf")
LUA_TEMPLATE = os.path.join(PROJECT, "wireplumber", "spatial-audio.lua")
CLI_SRC = os.path.join(PROJECT, "bin", "spatial-audio")
CLI_DEST = os.path.join(HOME, ".local/bin/spatial-audio")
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


def hull_triangles(vecs):
    """Faces of the convex hull of points on the unit sphere (brute force)."""
    n = len(vecs)
    tris = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                nrm = cross(sub(vecs[j], vecs[i]), sub(vecs[k], vecs[i]))
                if dot(nrm, nrm) < 1e-12:
                    continue
                side = [dot(nrm, sub(vecs[m], vecs[i])) for m in range(n) if m not in (i, j, k)]
                if all(s <= 1e-9 for s in side) or all(s >= -1e-9 for s in side):
                    tris.append((i, j, k))
    return tris


def vbap(p, vecs, tris):
    best = None
    for t in tris:
        g = solve3([vecs[t[0]], vecs[t[1]], vecs[t[2]]], p)
        if min(g) >= -1e-7:
            best = (t, g)
            break
    if best is None:
        raise RuntimeError("VBAP: no triangle for %r" % (p,))
    t, g = best
    g = [max(0.0, x) for x in g]
    nrm = math.sqrt(sum(x * x for x in g))
    out = [0.0] * len(vecs)
    for idx, x in zip(t, g):
        out[idx] = x / nrm
    return out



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

    def __init__(self, real_dirs):
        self.n_real = len(real_dirs)
        self.imag = imaginary_speakers(real_dirs)
        dirs = list(real_dirs) + self.imag
        self.vecs = [unit(*d) for d in dirs]
        self.tris = hull_triangles(self.vecs)
        self.redist = {}
        for ii in range(self.n_real, len(dirs)):
            nb = sorted({v for t in self.tris if ii in t for v in t if v < self.n_real})
            if abs(dirs[ii][1]) < RING_EL:
                flat = [r for r in nb if abs(real_dirs[r][1]) <= FLAT_EL]
                if flat:
                    nb = flat
            self.redist[ii] = [(r, 1.0 / math.sqrt(len(nb))) for r in nb]

    def pan(self, az, el):
        """VBAP gains for the real speakers, unit power."""
        g = vbap(unit(az, el), self.vecs, self.tris)
        out = [0.0] * self.n_real
        for si, gs in enumerate(g):
            if gs == 0.0:
                continue
            if si < self.n_real:
                out[si] += gs
            else:
                for r, tg in self.redist[si]:
                    out[r] += gs * tg
        p = math.sqrt(sum(x * x for x in out))
        return [x / p for x in out] if p > 0.0 else out


def allrad_decoder(real_dirs):
    """AllRAD (max-rE) decoder: rows = real speakers, cols = 64 ACN channels,
    energy-normalised so the mean output energy over the sphere is 1."""
    hull = Hull(real_dirs)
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


def scene_matrix(device_positions, angles):
    """Master Ambisonics: gains [35 outputs][64 ACN]; LFE outputs stay silent."""
    real = speaker_set(device_positions, angles)
    D = allrad_decoder([d for _, d in real])
    G = [[0.0] * NCH for _ in range(NPOS)]
    for (name, _), row in zip(real, D):
        G[IDX[name]] = [clean(x) for x in row]
    return G


def bed_matrix(device_positions, angles, lfe_gain_db=0.0):
    """Master (channel beds), speakers / pass-through: gains [35 outputs][35 inputs].
    A channel the device has goes 1:1 to it; any other is panned with VBAP over
    the device's speakers; LFE-type channels go to an LFE output, else to the
    front pair at -6 dB each (else equally to all speakers)."""
    real = speaker_set(device_positions, angles)
    names = [n for n, _ in real]
    hull = Hull([d for _, d in real])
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
        else:
            for n, g in zip(names, hull.pan(*POS[p])):
                G[IDX[n]][i] = clean(g)
    return G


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
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    print("wrote %s (%d bytes)" % (path, len(text)))


def build_plugin(intrinsics, target_dir=None):
    """Build the crate (release); returns the built .so path."""
    env = dict(os.environ)
    cmd = ["cargo", "build", "--release", "--manifest-path", os.path.join(CRATE, "Cargo.toml")]
    if target_dir:
        cmd += ["--target-dir", target_dir]
    if intrinsics:
        cmd += ["--features", "intrinsics"]
    else:
        env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " -C target-cpu=native").strip()
    subprocess.run(cmd, env=env, check=True)
    return os.path.join(target_dir, "release", "libmaster_ambisonics.so") if target_dir else BUILT_SO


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


def pipewire_conf():
    return "\n".join([
        "# Linux Spatial Audio: the Master (channel beds) and Master Ambisonics, one",
        "# plugin node each; they render for whatever device the Master plays into.",
        "# Generated by %s; edit that instead." % GENERATOR,
        "context.modules = [",
        master_module(),
        ambisonics_module(),
        "]",
        "",
    ])


WP_CONF_TEXT = """# Load the Linux Spatial Audio script (installed by
# %s)
wireplumber.components = [
  {
    name = spatial-audio.lua, type = script/lua
    provides = custom.spatial-audio
  }
]

wireplumber.profiles = {
  main = {
    custom.spatial-audio = required
  }
}
""" % GENERATOR


def install_file(src, dst, mode=None):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    shutil.copyfile(src, tmp)
    if mode is not None:
        os.chmod(tmp, mode)
    os.replace(tmp, dst)
    print("installed %s" % dst)


def main():
    self_test()
    if "--check" in sys.argv:
        return
    write(POSITIONS_RS, positions_rs())
    built = build_plugin("--intrinsics" in sys.argv)
    print("built %s" % built)
    if "--build" in sys.argv:
        return
    # Build first: if it fails, the running configuration is left untouched.
    install_plugin(built)
    write(PW_CONF, pipewire_conf())
    install_file(LUA_TEMPLATE, WP_SCRIPT)
    write(WP_CONF, WP_CONF_TEXT)
    install_file(CLI_SRC, CLI_DEST, 0o755)
    for old in V1_FILES:
        if os.path.exists(old):
            os.remove(old)
            print("removed v1 file %s" % old)
    print("restart to apply: systemctl --user restart pipewire.service pipewire-pulse.service wireplumber.service")


if __name__ == "__main__":
    main()
