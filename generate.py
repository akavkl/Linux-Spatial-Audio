#!/usr/bin/env python3
"""Generate a position-based master for PipeWire: 7th-order Ambisonics (64 ch).

Signal flow (follows the output device the Master plays into):

  apps (any channel layout) -> "Master" sink (35 named positions; a WirePlumber
  smart filter in front of the default output device)
      -> every position is encoded at its direction into 7th-order Ambisonics
         (ACN order, SN3D normalisation = AmbiX, 64 channels) and decoded with
         AllRAD (max-rE) to the speakers: 7.1, 5.1 (rear or side surrounds) or
         stereo. Both stages run in one node, tile by tile, so the Ambisonics
         bus stays inside it.
  apps that render their own scene/objects into Ambisonics
      -> "Master Ambisonics" sink (64 ch, AUX0..AUX63 = ACN 0..63)
      -> the same AllRAD decoder -> the same device.

The WirePlumber script master-ambisonics.lua follows the Master's output links
to its device, sets both decoders to that device's speaker layout and sends
Master Ambisonics' output to it.

Directions are PipeWire's own (spa/param/audio/raw.h), azimuth positive to the
left, except TSL/TSR: raw.h lists elevation 0 for these "top side" speakers;
they are placed at elevation 30 (ITU-R BS.2051 U+090/U-090).

Each sink runs one node: the LADSPA plugins master and master_decoder in
matrix-plugin/ (Rust), with the gain matrices compiled in from
matrix-plugin/src/coeffs.rs, which this script writes. The plugin is installed
to ~/.local/lib/ladspa/master-ambisonics.so and loaded from there.

Run: python3 generate.py [--check] [--intrinsics]
  --check       compute and self-test only; write and build nothing
  --intrinsics  build the hand-written AVX2/FMA kernel (runtime CPU check,
                portable fallback) instead of the default: the portable kernel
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
COEFFS_RS = os.path.join(CRATE, "src", "coeffs.rs")
BUILT_SO = os.path.join(CRATE, "target", "release", "libmaster_ambisonics.so")
PLUGIN_SO = os.path.join(HOME, ".local/lib/ladspa/master-ambisonics.so")
PW_CONF = os.path.join(HOME, ".config/pipewire/pipewire.conf.d/60-master-ambisonics.conf")
WP_SCRIPT = os.path.join(HOME, ".local/share/wireplumber/scripts/master-ambisonics.lua")
WP_CONF = os.path.join(HOME, ".config/wireplumber/wireplumber.conf.d/60-master-ambisonics.conf")

# Gains this small are rounding noise from the matrix computation; in 32-bit
# float they do not change the output, so they are stored as exact zeros and
# the plugin skips them.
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
POS = {n: (a, e) for n, a, e in POSITIONS}

# Decoder outputs (fixed ports); a layout uses a subset, the rest stay silent.
DEC_OUT = ["FL", "FR", "FC", "LFE", "RL", "RR", "SL", "SR"]
LAYOUTS = {
    "7.1": ["FL", "FR", "FC", "LFE", "RL", "RR", "SL", "SR"],
    "5.1": ["FL", "FR", "FC", "LFE", "RL", "RR"],
    "5.1-side": ["FL", "FR", "FC", "LFE", "SL", "SR"],
    "stereo": ["FL", "FR"],
}
LAYOUT_INDEX = {name: i for i, name in enumerate(LAYOUTS)}   # the plugin's Layout control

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


def allrad(layout):
    """Decoder matrix: rows = len(layout) speakers, cols = 64 ACN channels."""
    real = [(s, POS[s]) for s in layout]
    # Imaginary speakers close the hull where the layout has no speakers;
    # their signal is handed on to real speakers (equal power), so nothing is lost.
    imag = [("top", (0, 90)), ("bottom", (0, -90))]
    if len(layout) == 2:
        imag += [("left", (90, 0)), ("right", (-90, 0))]
    if not any(abs(POS[s][0]) > 90 for s in layout):
        imag += [("back", (180, 0))]
    spk = real + imag
    vecs = [unit(*d) for _, d in spk]
    tris = hull_triangles(vecs)

    ring = [i for i, (s, _) in enumerate(real) if s != "LFE"]
    left = [i for i in ring if real[i][1][0] > 0]
    right = [i for i in ring if real[i][1][0] < 0]
    redistribute = {}
    for ii, (name, (az, el)) in enumerate(imag, start=len(real)):
        if abs(el) == 90:
            dst = ring                                   # top/bottom: all speakers
        elif az == 180:                                  # back: rearmost left + right
            dst = [max(left, key=lambda i: real[i][1][0]),
                   min(right, key=lambda i: real[i][1][0])]
        else:                                            # left/right: same side
            dst = left if az > 0 else right
        redistribute[ii] = [(i, 1.0 / math.sqrt(len(dst))) for i in dst]

    grid = sphere_grid(2 * N + 7)          # degree 21, as recommended for AllRAD
    a = max_re_weights(N)
    D = [[0.0] * NCH for _ in real]
    for az, el, w in grid:
        g = vbap(unit(az, el), vecs, tris)
        y = sh(az, el)
        # beam toward this virtual speaker, max-rE weighted, quadrature weight w
        row = [w / (4 * math.pi) * (2 * n + 1) * a[n] * y[n * n + n + m]
               for n in range(N + 1) for m in range(-n, n + 1)]
        for si, gs in enumerate(g):
            if gs == 0.0:
                continue
            targets = [(si, 1.0)] if si < len(real) else redistribute[si]
            for ti, tg in targets:
                f = gs * tg
                Dt = D[ti]
                for c in range(NCH):
                    Dt[c] += f * row[c]
    # Energy normalisation: mean output energy over the sphere = 1.
    test = sphere_grid(2 * N + 7)
    e_sum, w_sum = 0.0, 0.0
    for az, el, w in test:
        y = sh(az, el)
        o = [sum(r[c] * y[c] for c in range(NCH)) for r in D]
        e_sum += w * sum(x * x for x in o)
        w_sum += w
    scale = 1.0 / math.sqrt(e_sum / w_sum)
    return [[x * scale for x in r] for r in D]



# ---------------------------------------------------------------- checks
def self_test(decoders):
    # Addition theorem for SN3D: sum_m Y_nm(a) Y_nm(b) = P_n(cos gamma)
    a, b = (37.0, 12.0), (-81.0, -44.0)
    ya, yb = sh(*a), sh(*b)
    cg = dot(unit(*a), unit(*b))
    for n in range(N + 1):
        s = sum(ya[n * n + n + m] * yb[n * n + n + m] for m in range(-n, n + 1))
        assert abs(s - legendre_p(n, cg)) < 1e-9, (n, s, legendre_p(n, cg))
    print("self-test: SN3D addition theorem OK (orders 0-%d)" % N)
    for name, D in decoders.items():
        lay = LAYOUTS[name]
        print("\n%s decoder: output gain for a source at each input position" % name)
        print("        " + " ".join("%6s" % s for s in lay))
        for src in ["FL", "FR", "FC", "LFE", "SL", "RL", "RC", "TFL", "TC", "BC", "FLW", "TSL"]:
            y = sh(*POS[src])
            o = [sum(r[c] * y[c] for c in range(NCH)) for r in D]
            print("  %-5s " % src + " ".join("%6.3f" % x for x in o) +
                  "   energy %.3f" % sum(x * x for x in o))



# ---------------------------------------------------------------- matrices
def encoder_matrix():
    """Rows = NCH ACN channels, cols = POSITIONS."""
    Y = [sh(az, el) for _, az, el in POSITIONS]
    return [[y[c] if abs(y[c]) > ZERO else 0.0 for y in Y] for c in range(NCH)]


def decoder_matrix(decoders, name):
    """Rows = DEC_OUT (speakers not in the layout are all zero), cols = NCH."""
    D, lay = decoders[name], LAYOUTS[name]
    return [[x if abs(x) > ZERO else 0.0 for x in D[lay.index(spk)]] if spk in lay
            else [0.0] * NCH for spk in DEC_OUT]


# ---------------------------------------------------------------- plugin
def rs_float(x):
    if x == 0.0:
        return "0.0"
    s = "%.9g" % x
    return s if ("." in s or "e" in s) else s + ".0"


def rs_floats(values, indent="    ", per_line=8):
    vals = [rs_float(x) for x in values]
    return "\n".join(indent + ", ".join(vals[i:i + per_line]) + ","
                     for i in range(0, len(vals), per_line))


def rs_strs(names):
    return ", ".join('"%s"' % s for s in names)


def rust_coeffs(decoders):
    enc = [g for row in encoder_matrix() for g in row]
    dec = [g for name in LAYOUTS for row in decoder_matrix(decoders, name) for g in row]
    return "\n".join([
        "// Generated by %s; edit that instead." % GENERATOR,
        "",
        "pub const NCH: usize = %d;" % NCH,
        "pub const ENC_INPUTS: [&str; %d] = [%s];" % (len(POSITIONS), rs_strs(n for n, _, _ in POSITIONS)),
        "pub const DEC_OUTPUTS: [&str; %d] = [%s];" % (len(DEC_OUT), rs_strs(DEC_OUT)),
        "pub const LAYOUTS: [&str; %d] = [%s];" % (len(LAYOUTS), rs_strs(LAYOUTS)),
        "",
        "/// Encoder gains, row-major [ACN channel][position].",
        "pub static ENC_GAIN: [f32; %d] = [" % len(enc),
        rs_floats(enc),
        "];",
        "",
        "/// Decoder gains, row-major [layout][output][ACN channel].",
        "pub static DEC_GAIN: [f32; %d] = [" % len(dec),
        rs_floats(dec),
        "];",
        "",
    ])


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    print("wrote %s (%d bytes)" % (path, len(text)))


def build_plugin(intrinsics):
    """Build the crate and install the .so; returns the installed path."""
    env = dict(os.environ)
    cmd = ["cargo", "build", "--release", "--manifest-path", os.path.join(CRATE, "Cargo.toml")]
    if intrinsics:
        cmd += ["--features", "intrinsics"]
    else:
        env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " -C target-cpu=native").strip()
    subprocess.run(cmd, env=env, check=True)
    os.makedirs(os.path.dirname(PLUGIN_SO), exist_ok=True)
    tmp = PLUGIN_SO + ".tmp"
    shutil.copyfile(BUILT_SO, tmp)
    os.replace(tmp, PLUGIN_SO)      # atomic: a running PipeWire keeps its mapped copy
    print("installed %s (%s kernel)" % (PLUGIN_SO, "AVX2/FMA intrinsics" if intrinsics else "native auto-vectorized"))
    return PLUGIN_SO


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


def master_module():
    """The Master: one smart-filter node, positions -> Ambisonics -> speakers."""
    return module(
        description="Master (position based, 7th-order Ambisonics)",
        node='{ type = ladspa plugin = "%s" label = master name = master control = { "Layout" = %d } }'
             % (PLUGIN_SO, LAYOUT_INDEX["7.1"]),
        inputs=['"master:In %s"' % n for n, _, _ in POSITIONS],
        outputs=['"master:Out %s"' % s for s in DEC_OUT],
        capture=[
            'node.name = "master_position"',
            'node.description = "Master (position based)"',
            "media.class = Audio/Sink",
            "audio.channels = %d" % len(POSITIONS),
            "audio.position = [ %s ]" % " ".join(n for n, _, _ in POSITIONS),
            "filter.smart = true",
            'filter.smart.name = "master"',
        ],
        playback=[
            'node.name = "master_position.output"',
            "node.passive = true",
            "audio.channels = %d" % len(DEC_OUT),
            "audio.position = [ %s ]" % " ".join(DEC_OUT),
        ])


def ambisonics_module():
    """Master Ambisonics: an ordinary sink for apps that send Ambisonics; the
    WirePlumber script sends its output to the device the Master plays into."""
    return module(
        description="Master Ambisonics (7th order, ACN/SN3D) decoder",
        node='{ type = ladspa plugin = "%s" label = master_decoder name = dec control = { "Layout" = %d } }'
             % (PLUGIN_SO, LAYOUT_INDEX["7.1"]),
        inputs=['"dec:ACN %d"' % c for c in range(NCH)],
        outputs=['"dec:Out %s"' % s for s in DEC_OUT],
        capture=[
            'node.name = "master_ambisonics"',
            'node.description = "Master Ambisonics (7th order, ACN/SN3D)"',
            "media.class = Audio/Sink",
            "audio.channels = %d" % NCH,
            "audio.position = [ %s ]" % " ".join("AUX%d" % i for i in range(NCH)),
        ],
        playback=[
            'node.name = "master_ambisonics.output"',
            "node.passive = true",
            "audio.channels = %d" % len(DEC_OUT),
            "audio.position = [ %s ]" % " ".join(DEC_OUT),
        ])


def lua_script():
    lines = [
        "-- Generated by %s" % GENERATOR,
        "-- Follows the device the Master plays into: sets the speaker layout",
        "-- (7.1, 5.1, 5.1-side or stereo) of the Master and of Master Ambisonics",
        "-- from that device, and sends Master Ambisonics' output to it.",
        "",
        "local log = Log.open_topic (\"s-master-ambisonics\")",
        "local LAYOUT_INDEX = { %s }" % ", ".join('["%s"] = %d' % kv for kv in LAYOUT_INDEX.items()),
    ]
    lines.append(r'''
local MASTER_OUT = "master_position.output"
local AMBI_OUT = "master_ambisonics.output"
-- filter sink node -> the Layout control of its plugin
local LAYOUT_CONTROLS = {
  ["master_position"] = "master:Layout",
  ["master_ambisonics"] = "dec:Layout",
}

local function has (set, pos) return set[pos] == true end

local function pick_layout (node)
  local pos_str = node.properties ["audio.position"] or ""
  local set, count = {}, 0
  for p in pos_str:gmatch ("[%w]+") do set[p] = true; count = count + 1 end
  if count == 0 then
    count = tonumber (node.properties ["audio.channels"] or "2") or 2
  end
  if count >= 8 or (has (set, "SL") and has (set, "RL")) then return "7.1" end
  if count >= 6 or has (set, "RL") or has (set, "SL") then
    if has (set, "SL") and not has (set, "RL") then return "5.1-side" end
    return "5.1"
  end
  return "stereo"
end

local function layout_pod (control, index)
  return Pod.Object {
    "Spa:Pod:Object:Param:Props", "Props",
    params = Pod.Struct { control, Pod.Float (index) },
  }
end

local nodes_om = ObjectManager { Interest { type = "node" } }
local links_om = ObjectManager { Interest { type = "link" } }
local meta_om = ObjectManager {
  Interest { type = "metadata", Constraint { "metadata.name", "=", "default" } },
}

local applied = {}   -- bound-id of a filter sink -> layout index last set on it
local routed = nil   -- "<Master Ambisonics output id>:<device serial>" last set

local function node_by_name (name)
  return nodes_om:lookup { Constraint { "node.name", "=", name } }
end

-- The device the Master's output is linked to.
local function master_device ()
  local out = node_by_name (MASTER_OUT)
  if not out then return nil end
  local link = links_om:lookup {
    Constraint { "link.output.node", "=", out ["bound-id"], type = "pw-global" },
  }
  if not link then return nil end
  return nodes_om:lookup {
    Constraint { "bound-id", "=", tonumber (link.properties ["link.input.node"]), type = "gobject" },
  }
end

local function apply ()
  local dev = master_device ()
  if not dev then return end
  local layout = pick_layout (dev)
  local index = LAYOUT_INDEX [layout]
  for name, control in pairs (LAYOUT_CONTROLS) do
    local node = node_by_name (name)
    if node and applied [node ["bound-id"]] ~= index then
      node:set_param ("Props", layout_pod (control, index))
      applied [node ["bound-id"]] = index
      log:info (string.format ("%s: layout %s for %s", name, layout,
          tostring (dev.properties ["node.name"])))
    end
  end
  local ambi = node_by_name (AMBI_OUT)
  local meta = meta_om:lookup ()
  local serial = dev.properties ["object.serial"]
  if ambi and meta and serial then
    local key = tostring (ambi ["bound-id"]) .. ":" .. serial
    if key ~= routed then
      meta:set (ambi ["bound-id"], "target.object", "Spa:Id", serial)
      routed = key
      log:info (string.format ("%s -> %s", AMBI_OUT, tostring (dev.properties ["node.name"])))
    end
  end
end

nodes_om:connect ("object-added", function () apply () end)
links_om:connect ("object-added", function () apply () end)
links_om:connect ("object-removed", function () apply () end)
meta_om:connect ("object-added", function () apply () end)
nodes_om:activate ()
links_om:activate ()
meta_om:activate ()
''')
    return "\n".join(lines)


WP_CONF_TEXT = """# Load the Master layout and routing script (generated by
# %s)
wireplumber.components = [
  {
    name = master-ambisonics.lua, type = script/lua
    provides = custom.master-ambisonics
  }
]

wireplumber.profiles = {
  main = {
    custom.master-ambisonics = required
  }
}
""" % GENERATOR


def main():
    decoders = {name: allrad(lay) for name, lay in LAYOUTS.items()}
    self_test(decoders)
    if "--check" in sys.argv:
        return
    # Build first: if it fails, the running configuration is left untouched.
    write(COEFFS_RS, rust_coeffs(decoders))
    build_plugin("--intrinsics" in sys.argv)
    conf = "\n".join([
        "# Position-based master: 35 named positions -> 7th-order Ambisonics (64 ch)",
        "# -> decoded to the output device (7.1 / 5.1 / stereo), in one node.",
        "# Generated by %s; edit that instead." % GENERATOR,
        "context.modules = [",
        master_module(),
        ambisonics_module(),
        "]",
        "",
    ])
    for path, text in ((PW_CONF, conf), (WP_SCRIPT, lua_script()), (WP_CONF, WP_CONF_TEXT)):
        write(path, text)


if __name__ == "__main__":
    main()
