"""Live check of a running plugin sink: record the input of the Master, Master
Ambisonics or Master Objects and its device's output at the same time, and
compare the output with a prediction.

Needs something playing into the sink checked and nothing into the other two:
the device plays the sum of all three. While the check records, each of the
other two is recorded as one summed channel; if either carries a signal, the
check is discarded (exit status 2). The device is the one the Master plays into
(from the links of master_position.output); Master Ambisonics' and Master
Objects' outputs must be routed to it. The rate is the device's while it runs,
and the recorders run at it, so nothing is resampled. Before recording, the
device's name and channel positions in the WirePlumber script's state file
(which the live and the offline plugin read) must be the device's own, else
FAIL (exit status 1); its type (headphones or speakers) is printed.

The prediction:
  - the Master in pass-through mode: generate.py's bed_matrix (1:1 for
    channels the device has, VBAP for the rest), with the device's angle and
    LFE settings read as the plugin's config.rs reads them;
  - otherwise (the Master in headphones or speakers mode, or with the beds'
    headroom engaged, bass management or per-speaker EQ on, Master
    Ambisonics, Master Objects): the recorded input run offline through the installed
    plugin's matching label, with the live settings and device facts (its own
    status files go to a temporary folder; its Serial control at the active
    file's serial; started again once a GraphicEQ it had to build is built, so
    it plays every filter from its first sample), for Master Objects with the
    live object controls (each object's X, Y, Z, Gain, Ramp and Distance).

It prints the level of each input channel, then per speaker the measured and
predicted level and the residual (float rounding gives about -120 dB or lower;
a wrong gain, layout, delay or channel shows up as a residual near 0 dB), then
the same against the prediction for the mirror image of the input, a control
that the check can see a left/right swap (the Master: positions swapped;
Master Ambisonics: the channels with m < 0 negated; Master Objects: X
negated). Last a verdict: PASS (exit status 0) when every speaker's residual
is below -100 dB and the mirrored control differs by more than -20 dB at some
speaker, else FAIL (exit status 1).

usage: python3 -I tests/check_recording.py [--sink master|ambisonics|objects] [seconds]
       (default: master, 6 seconds of recording after the links are made)
"""
import array
import ctypes as C
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import generate as g  # noqa: E402

NAMES = [n for n, _, _ in g.POSITIONS]
AUX = ["AUX%d" % c for c in range(g.NCH)]
# sink -> (capture node, LADSPA label, its input channels, its status file)
SINKS = {
    "master": ("master_position", b"master", NAMES, "master.status"),
    "ambisonics": ("master_ambisonics", b"master_decoder", AUX, "master_decoder.status"),
    "objects": ("master_objects", b"master_objects", AUX[:g.OBJECTS], "master_objects.status"),
}
args = sys.argv[1:]
SINK = "master"
if "--sink" in args:
    k = args.index("--sink")
    SINK = args[k + 1] if k + 1 < len(args) else ""
    del args[k:k + 2]
if SINK not in SINKS or len(args) > 1:
    sys.exit("usage: python3 -I tests/check_recording.py [--sink master|ambisonics|objects] [seconds]")
NODE, LABEL, INPUTS, STATUS_NAME = SINKS[SINK]
SECONDS = float(args[0]) if args else 6.0
# Bars of the verdict: float rounding stays far below RESIDUAL_BAR; a mirrored
# prediction must miss by more than CONTROL_BAR somewhere.
RESIDUAL_BAR, CONTROL_BAR = -100.0, -20.0


# ---------------------------------------------------------------- live graph
dump = json.loads(subprocess.run(["pw-dump"], capture_output=True, text=True, check=True).stdout)
info = {o["id"]: o.get("info") or {} for o in dump}
props = {i: x.get("props") or {} for i, x in info.items()}
by_name = {p.get("node.name"): i for i, p in props.items() if p.get("node.name")}
links = [(o["info"]["output-node-id"], o["info"]["input-node-id"]) for o in dump
         if o.get("type") == "PipeWire:Interface:Link"]


def linked_to(name):
    """The node that node `name`'s output is linked to, or None."""
    src = by_name.get(name)
    return next((b for a, b in links if a == src), None)


dev_id = linked_to("master_position.output")
if dev_id is None:
    sys.exit("master_position.output is not linked to a device")
if linked_to(NODE + ".output") != dev_id:
    sys.exit("%s.output does not play into the Master's device" % NODE)
dev = props[dev_id]
dev_pos = [p for p in dev.get("audio.position", "").replace(",", " ").replace("[", " ").replace("]", " ").split()
           if p in g.IDX]
fmt = (info[dev_id].get("params") or {}).get("Format") or []
if not fmt or not fmt[0].get("rate"):
    sys.exit("%s is not running: play something into %s and rerun" % (dev.get("node.name"), NODE))
RATE = int(fmt[0]["rate"])

# The device's settings, read as the plugin's config.rs reads them: [global]
# first, then the device's own section on top (angles combine per position).
HOME = os.path.expanduser("~")
SETTINGS = os.environ.get("SPATIAL_AUDIO_SETTINGS", os.path.join(HOME, ".config/spatial-audio/settings.ini"))
ACTIVE = os.environ.get("SPATIAL_AUDIO_CONFIG", os.path.join(HOME, ".local/state/wireplumber/spatial-audio-active"))
LFE_GAIN_DB_RANGE, ELEVATION_RANGE = (-40.0, 20.0), (-90.0, 90.0)     # config.rs


def read_kv(path):
    """key=value lines of a keyfile, ignoring sections and comments."""
    out = {}
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith(("#", ";", "[")) and "=" in line:
                    k, v = line.split("=", 1)
                    out[k.strip()] = v.strip()
    except FileNotFoundError:
        pass
    return out


def read_settings(path=SETTINGS):
    """{section: {key: value}} of settings.ini."""
    sections, cur = {}, None
    try:
        with open(path) as f:
            for line in f:
                s = line.strip()
                if s.startswith("[") and s.endswith("]"):
                    cur = s[1:-1].strip()
                    sections.setdefault(cur, {})
                elif cur is not None and s and not s.startswith(("#", ";")) and "=" in s:
                    k, v = s.split("=", 1)
                    sections[cur][k.strip()] = v.strip()
    except FileNotFoundError:
        pass
    return sections


def number(v, lo, hi):
    """config.rs's number(): None for a value that cannot be read or is not
    finite (ignored there, with a warning), else the value clamped into
    [lo, hi]. Rust's float parsing refuses '_' and digits other than ASCII,
    which Python's accepts."""
    v = v.strip()
    try:
        x = float(v) if "_" not in v and v.isascii() else None
    except ValueError:
        return None
    return None if x is None or not math.isfinite(x) else min(max(x, lo), hi)


def wrap_azimuth(az):
    """config.rs's wrap_azimuth(): the same direction in (-180, 180] (Rust's
    rem_euclid is fmod plus 360 below zero)."""
    r = math.fmod(az, 360.0)
    w = r + 360.0 if r < 0.0 else r
    return w - 360.0 if w > 180.0 else w


_settings = read_settings()
_sections = [_settings.get("global", {}), _settings.get('device "%s"' % dev["node.name"], {})]
angles = {}
for sec in _sections:
    for item in (sec.get("angles") or "").split(","):
        if not item.strip():
            continue
        parts = [x.strip() for x in item.split(":")]
        name = parts[0].upper()
        az = number(parts[1], -math.inf, math.inf) if len(parts) > 1 else None
        if name not in g.POS or az is None:
            continue                      # config.rs: refused, with a warning
        # No elevation: the standard one; one that cannot be read is ignored,
        # so the one already there stays ([global]'s, or the standard one).
        el = number(parts[2], *ELEVATION_RANGE) if len(parts) > 2 else g.POS[name][1]
        angles[name] = (wrap_azimuth(az), angles.get(name, g.POS[name])[1] if el is None else el)
lfe_db = 0.0
for sec in _sections:
    if "lfe_gain_db" in sec:
        x = number(sec["lfe_gain_db"], *LFE_GAIN_DB_RANGE)
        if x is not None:                 # config.rs: ignored when it cannot be read
            lfe_db = x
print("%s plays into %s (%s) at %d Hz" % (NODE, dev["node.name"], " ".join(dev_pos), RATE))
if SINK == "master":
    print("angles %s, lfe_gain_db %g" % (angles or "standard", lfe_db))

# The device's facts in the WirePlumber script's state file, which the live and
# the offline plugin both read: a wrong device or layout there would render
# identically in both, so they are checked against the graph's device here.
facts = read_kv(ACTIVE)
fact_pos = [p for p in facts.get("positions", "").split(",") if p]
graph_pos = "".join(c if c.isalnum() else " " for c in dev.get("audio.position", "")).split()   # as the script reads it
print("state file: %s (%s) %s, serial %s" % (facts.get("device", "-"), ",".join(fact_pos), facts.get("type", "-"),
                                             facts.get("serial", "-")))
if facts.get("device") != dev["node.name"] or fact_pos != graph_pos:
    print("FAIL: the state file (%s) names %s (%s), but the Master plays into %s (%s)"
          % (ACTIVE, facts.get("device", "no device"), ",".join(fact_pos), dev["node.name"], ",".join(graph_pos)))
    sys.exit(1)


# ---------------------------------------------------------------- record
# The recorders link themselves to the exact monitor ports (node.autoconnect =
# false): with --target, WirePlumber puts the Master in front of a recorder
# aimed at the default device, so it would record the Master's input instead.
# They record from before the links are made until SECONDS after.
def record(name, positions, path):
    return subprocess.Popen(
        ["pw-record", "-a", "--format", "f32", "--rate", str(RATE),
         "--channels", str(len(positions)), "--channel-map", ",".join(positions),
         "-P", "{ stream.capture.sink = true node.autoconnect = false node.name = %s }" % name, path])


def input_ports(name):
    out = subprocess.run(["pw-link", "-i"], capture_output=True, text=True).stdout
    return sum(1 for line in out.splitlines() if line.startswith(name + ":input_"))


def link(src, dst):
    for _ in range(5):
        if subprocess.run(["pw-link", src, dst], capture_output=True).returncode == 0:
            return
        time.sleep(0.1)
    sys.exit("could not link %s -> %s" % (src, dst))


tmp = tempfile.mkdtemp(prefix="sink-check-")
pid = os.getpid()
rec_in, rec_out = "check_in.%d" % pid, "check_out.%d" % pid
in_path, out_path = os.path.join(tmp, "sink_in.raw"), os.path.join(tmp, "device_out.raw")
# The other two sinks, each summed into one channel (every monitor port into one input).
quiet = [(n, ins, "check_quiet_%s.%d" % (n, pid), os.path.join(tmp, n + ".raw"))
         for k, (n, _, ins, _) in SINKS.items() if k != SINK]
t_start = time.monotonic()
procs = [record(rec_in, INPUTS, in_path), record(rec_out, dev_pos, out_path)]
procs += [record(rec, ["MONO"], path) for _, _, rec, path in quiet]
want = [(rec_in, len(INPUTS)), (rec_out, len(dev_pos))] + [(rec, 1) for _, _, rec, _ in quiet]
for _ in range(50):
    if all(input_ports(r) == n for r, n in want):
        break
    time.sleep(0.1)
time.sleep(0.3)
for c in INPUTS:
    link("%s:monitor_%s" % (NODE, c), "%s:input_%s" % (rec_in, c))
for p in dev_pos:
    link("%s:monitor_%s" % (dev["node.name"], p), "%s:input_%s" % (rec_out, p))
for n, ins, rec, _ in quiet:
    for c in ins:
        link("%s:monitor_%s" % (n, c), "%s:input_MONO" % rec)
linked = int((time.monotonic() - t_start + 0.2) * RATE)    # samples before every link exists, at most
time.sleep(SECONDS)
for p in procs:
    p.terminate()
for p in procs:
    p.wait()


def load(path, nch):
    a = array.array("f")
    with open(path, "rb") as f:
        a.frombytes(f.read())
    os.remove(path)
    n = len(a) // nch
    return [a[c::nch][:n] for c in range(nch)], n


# ---------------------------------------------------------------- analyse
def db(x):
    return 10 * math.log10(x) if x > 0 else float("-inf")


def power(x, a=0, b=None):
    b = len(x) if b is None else b
    return sum(v * v for v in x[a:b]) / max(1, b - a)


for n, _, _, path in quiet:
    (q,), nq = load(path, 1)
    pq = power(q, min(linked, nq))
    if pq > 1e-18:                        # above -180 dBFS: something plays into it
        shutil.rmtree(tmp, ignore_errors=True)
        print("%s carried %.1f dBFS while the check recorded: the device plays the sum of the three sinks,"
              " so the check is discarded; stop what plays into %s and rerun" % (n, db(pq), n))
        sys.exit(2)
xin, n_in = load(in_path, len(INPUTS))
yout, n_out = load(out_path, len(dev_pos))
os.rmdir(tmp)
print("recorded %.2f s of %s input, %.2f s of device output; %s silent"
      % (n_in / RATE, NODE, n_out / RATE, " and ".join(n for n, _, _, _ in quiet)))

print("\n%s input, level per channel (dBFS RMS):" % NODE)
active = []
for i, name in enumerate(INPUTS):
    p = power(xin[i], linked)
    if p > 1e-12:                       # above -120 dBFS
        active.append(i)
        print("  %-5s %7.1f" % (name, db(p)))
print("  other %d channels silent" % (len(INPUTS) - len(active)))
if not active:
    sys.exit("the input of %s is silent: play something into it and rerun" % NODE)

MIRROR = {}
for i, name in enumerate(NAMES):                          # left/right mirror image of each position,
    az, el = g.POS[name]                                  # of the same kind (LLFE/RLFE share BLC/BRC's directions)
    lfe = name in g.LFE_POSITIONS
    MIRROR[i] = i if az in (0, 180) else next(j for j, m in enumerate(NAMES)
                                              if g.POS[m] == (-az, el) and (m in g.LFE_POSITIONS) == lfe)
assert all(MIRROR[MIRROR[i]] == i for i in MIRROR)


def predict_beds(mirror=False):
    """The bed router x the recorded input (the Master in pass-through mode).
    mirror: x the input's mirror image, where each recorded channel plays on
    its mirror position."""
    R = g.bed_matrix(set(dev_pos), angles, lfe_db)
    M = [R[g.IDX[s]] for s in dev_pos]                   # device channels x 35 inputs
    feeds = [(MIRROR[i] if mirror else i, xin[i]) for i in active]   # (input, recorded signal it carries)
    out = []
    for s in range(len(dev_pos)):
        y = [0.0] * n_in
        for i, src in feeds:
            gsi = M[s][i]
            if gsi:
                for k in range(n_in):
                    y[k] += gsi * src[k]
        out.append(y)
    return out


# Sign flip of a float32 array at C speed: XOR 0x80 on each little-endian
# float's top byte (sign and exponent).
FLIP = bytes(range(128, 256)) + bytes(range(128))
assert sys.byteorder == "little"


def negated(x):
    b = bytearray(x.tobytes())
    b[3::4] = b[3::4].translate(FLIP)
    return array.array("f", b)


def mirrored_input():
    """The recorded input's left/right mirror image, per channel."""
    if SINK == "master":
        return [xin[MIRROR[i]] for i in range(len(INPUTS))]
    if SINK == "ambisonics":                              # ACN: the channels with m < 0 change sign
        out = []
        for c in range(len(INPUTS)):
            order = math.isqrt(c)
            out.append(negated(xin[c]) if c - order * order - order < 0 else xin[c])
        return out
    return xin                                            # objects: X is negated instead


OBJ_CONTROLS = ["X", "Y", "Z", "Gain", "Ramp", "Distance", "Commit"]


def live_object_controls():
    """[X, Y, Z, Gain, Ramp, Distance] of each of Master Objects' objects, read
    from its node's Props (the plugin's own defaults where one is missing)."""
    vals = {}
    for p in (info[by_name["master_objects"]].get("params") or {}).get("Props") or []:
        lst = p.get("params") or []
        for k in range(0, len(lst) - 1, 2):
            if isinstance(lst[k], str) and lst[k].startswith("obj:"):
                vals[lst[k][4:]] = lst[k + 1]
    return [[float(vals.get("%s %d" % (c, k + 1), 1.0 if c == "Gain" else 0.0)) for c in OBJ_CONTROLS[:6]]
            for k in range(g.OBJECTS)]


st_path = os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/tmp"), "spatial-audio", STATUS_NAME)
live_status = read_kv(st_path)
live_mode = live_status.get("mode", "")
# The beds' headroom (a fold of more inputs than the device has) and bass
# management (crossovers, the bus) are not in the bed router: with either the
# prediction runs through the plugin instead.
live_headroom = float(live_status.get("headroom_db", "0") or 0)
live_bass = live_status.get("bass", "")
live_eq = live_status.get("eq", "")
PLUGIN = os.path.expanduser("~/.local/lib/ladspa/master-ambisonics.so")
objects = live_object_controls() if SINK == "objects" else []
if objects:
    placed = [(k + 1, o) for k, o in enumerate(objects) if k in active]
    print("objects with a signal: " + ", ".join("%d at (%g, %g, %g) gain %g ramp %g distance %g" % ((k,) + tuple(o))
                                               for k, o in placed))


def render_offline(mirror=False):
    """The recorded input through the installed plugin's label, offline, at
    the live rate with the live settings and device facts."""
    work = tempfile.mkdtemp(prefix="sink-offline-")
    os.environ["SPATIAL_AUDIO_CONFIG"] = ACTIVE
    os.environ["SPATIAL_AUDIO_SETTINGS"] = SETTINGS
    os.environ["XDG_RUNTIME_DIR"] = work          # keep the live status files untouched
    lib = C.CDLL(PLUGIN)

    class Desc(C.Structure):
        pass

    Desc._fields_ = [("UniqueID", C.c_ulong), ("Label", C.c_char_p), ("Properties", C.c_int),
                     ("Name", C.c_char_p), ("Maker", C.c_char_p), ("Copyright", C.c_char_p),
                     ("PortCount", C.c_ulong), ("PortDescriptors", C.c_void_p), ("PortNames", C.c_void_p),
                     ("PortRangeHints", C.c_void_p), ("ImplementationData", C.c_void_p),
                     ("instantiate", C.CFUNCTYPE(C.c_void_p, C.POINTER(Desc), C.c_ulong)),
                     ("connect_port", C.CFUNCTYPE(None, C.c_void_p, C.c_ulong, C.POINTER(C.c_float))),
                     ("activate", C.CFUNCTYPE(None, C.c_void_p)),
                     ("run", C.CFUNCTYPE(None, C.c_void_p, C.c_ulong)),
                     ("run_adding", C.c_void_p), ("set_run_adding_gain", C.c_void_p),
                     ("deactivate", C.c_void_p),
                     ("cleanup", C.CFUNCTYPE(None, C.c_void_p))]
    lib.ladspa_descriptor.restype = C.POINTER(Desc)
    d = next(lib.ladspa_descriptor(i) for i in range(8) if lib.ladspa_descriptor(i).contents.Label == LABEL)
    blk = 1024
    ins = [(C.c_float * blk)() for _ in INPUTS]
    outs = [(C.c_float * blk)() for _ in NAMES]
    ctrl = (C.c_float * (3 + len(OBJ_CONTROLS) * len(objects)))()
    status = os.path.join(work, "spatial-audio", STATUS_NAME)

    def start():
        """A new instance, run on silence until it renders its own design (out
        of the HRTF stand-in, no GraphicEQ being built); returns it and
        whether its GraphicEQ was being built when it started. Its Serial
        control holds the active file's serial, as the live plugin's does: at
        0 its worker builds the same design once more, and the switch to that
        copy differs from it by rounding for about 75 ms (about 1900 samples
        at 48 kHz), wherever the render has got to by then."""
        h = d.contents.instantiate(d, RATE)
        for k, b in enumerate(ins + outs):
            d.contents.connect_port(h, k, b)
        for k in range(len(ctrl)):
            d.contents.connect_port(h, len(ins) + len(outs) + k, C.cast(C.addressof(ctrl) + 4 * k, C.POINTER(C.c_float)))
        ctrl[0] = float(read_kv(ACTIVE).get("serial", "0") or 0)
        for k, o in enumerate(objects):
            for c, v in enumerate(o):
                ctrl[3 + 7 * k + c] = -v if (mirror and c == 0) else v
        d.contents.activate(h)
        pending_eq, t0 = False, time.time()
        while True:
            text = open(status).read() if os.path.exists(status) else ""
            pending_eq |= "being built" in text
            if "rendering=" in text and "while the HRTF tables are built" not in text and "being built" not in text:
                return h, pending_eq
            assert time.time() - t0 < 120, "offline plugin never left its stand-in or built its GraphicEQ"
            d.contents.run(h, blk)
            time.sleep(0.01)

    h, pending_eq = start()
    if pending_eq:
        # Its GraphicEQ was in neither cache: the instance played that channel
        # flat until its worker built the FIR, then fades it in, at a point of
        # the render that depends on timing (a false FAIL when that falls in
        # the comparison). A new instance finds the FIR in this process's
        # memory and plays it from its first sample, as the live one does.
        d.contents.cleanup(h)
        h, pending_eq = start()
        assert not pending_eq, "offline plugin's GraphicEQ was not kept in memory"
    for _ in range(4):
        d.contents.run(h, blk)
    for k in range(len(objects)):                        # Commit: the values apply from the next block
        ctrl[3 + 7 * k + 6] += 1.0
    print("offline%s: %s" % (" (mirrored)" if mirror else "",
                             next(l for l in open(status).read().splitlines() if l.startswith("rendering="))[10:]))
    arrays = mirrored_input() if mirror else xin         # alive until the end: src points into them
    src = [x.buffer_info()[0] for x in arrays]
    out = [array.array("f", bytes(4 * n_in)) for _ in dev_pos]
    dst = [x.buffer_info()[0] for x in out]
    port = [outs[g.IDX[spk]] for spk in dev_pos]
    for k0 in range(0, n_in - blk + 1, blk):
        for b, a in zip(ins, src):
            C.memmove(b, a + 4 * k0, 4 * blk)
        d.contents.run(h, blk)
        for a, b in zip(dst, port):
            C.memmove(a + 4 * k0, b, 4 * blk)
    d.contents.cleanup(h)
    del arrays
    shutil.rmtree(work, ignore_errors=True)
    return out


if SINK == "master" and live_mode not in ("headphones", "speakers") and live_headroom == 0.0 and not live_bass and not live_eq:
    print("\nlive mode: %s -> prediction = bed router x Master input" % (live_mode or "pass-through"))
    predict = predict_beds
else:
    print("\nlive mode: %s -> prediction = %s input through the installed plugin, offline" % (live_mode, NODE))
    predict = render_offline
pred = predict()

# Where the prediction can match: after every link exists and, for the
# offline plugin, which starts from silence, after its headroom (2 s hold,
# 0.5 s glide) has caught up with the live one.
steady = linked + (int(2.6 * RATE) if predict is render_offline else int(0.25 * RATE))
# Align the recordings (they start up to ~0.5 s apart): coarse on block
# energy within +-1 s, then sample-exact. The coarse step correlates the
# prediction's steady blocks, mean removed (steady noise has a flat energy,
# whose mean and slow trends would decide the match), with the recording's.
# Blocks grow with the rate, so the search costs the same at every rate.
B = 64 * max(1, RATE // 48000)
SEG = 16384 * 48000 // max(RATE, 48000)


def env(x):
    return [sum(v * v for v in x[k:k + B]) for k in range(0, len(x) - B, B)]


ref = max(range(len(dev_pos)), key=lambda s: power(pred[s], steady))   # the loudest speaker
ep, em = env(pred[ref]), env(yout[ref])
reach = RATE // B
k0, k1 = max(steady // B + 1, reach), min(len(ep), len(em) - reach)
if k1 - k0 < 100:
    sys.exit("too little recording to align (%d blocks): record longer" % (k1 - k0))
mean = sum(ep[k0:k1]) / (k1 - k0)
cp = [e - mean for e in ep[k0:k1]]
best = max(range(-reach, reach + 1), key=lambda L: sum(c * m for c, m in zip(cp, em[k0 + L:k1 + L])))
seg = range(steady, steady + SEG)
lag = max(range(best * B - 2 * B, best * B + 2 * B + 1),
          key=lambda L: sum(pred[ref][k] * yout[ref][k + L] for k in seg))
print("\ndevice recording offset vs input recording: %d samples" % lag)
a, b = max(steady, steady - lag), min(n_in, n_out - lag) - int(0.25 * RATE)
if b - a < RATE // 2:
    sys.exit("too little recording to compare (%d samples): record longer" % (b - a))


def compare(pr, label):
    """Per speaker: measured, predicted, residual vs signal (dB); the worst residual."""
    print("\n%s" % label)
    print("  speaker  measured dBFS  predicted dBFS  residual vs signal")
    worst = float("-inf")
    for s, spk in enumerate(dev_pos):
        pm = power(yout[s][a + lag:b + lag])
        pp = power(pr[s], a, b)
        res = sum((yout[s][k + lag] - pr[s][k]) ** 2 for k in range(a, b)) / (b - a)
        rel = db(res) - db(max(pm, pp)) if res > 0 else float("-inf")
        worst = max(worst, rel)
        print("  %-7s %13.1f %15.1f %14.1f dB" % (spk, db(pm), db(pp), rel))
    return worst


what = "offline plugin" if predict is render_offline else "bed router x Master input"
worst = compare(pred, "device output vs prediction (%s):" % what)
control = compare(predict(mirror=True), "control: prediction for the mirrored input:")
ok = worst < RESIDUAL_BAR and control > CONTROL_BAR
print("\n%s: worst residual %.1f dB (bar %.0f), mirrored control %.1f dB (bar %.0f)"
      % ("PASS" if ok else "FAIL", worst, RESIDUAL_BAR, control, CONTROL_BAR))
sys.exit(0 if ok else 1)
