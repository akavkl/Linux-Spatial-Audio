"""Live check of the running Master: record its input and its device's output
at the same time and compare the output with the bed router x input.

Needs something playing into the Master. It finds the device the Master plays
into (from the links of master_position.output), reads that device's angle and
LFE settings as the plugin's config.rs does, predicts the output with
generate.py's bed_matrix (1:1 for channels the device has, VBAP for the rest),
records both for a few seconds, and prints:
  - the level of each of the 35 positions at the Master's input,
  - per speaker: measured vs predicted level and the residual. Float rounding
    gives about -120 dB or lower; a wrong gain, layout or channel shows up as a
    residual near 0 dB,
  - the same with left and right swapped in the prediction, as a control that
    the test can see a swap.

When the live plugin renders headphones or speakers mode (status file mode),
there is no Python reference for its filters: the prediction is the recorded
Master input run offline through the installed plugin with the live settings
and device facts (its own status files go to a temporary folder).

usage: python3 -I tests/check_recording.py [seconds]   (default 6)
"""
import array
import ctypes as C
import json
import math
import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import generate as g  # noqa: E402

SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
RATE = 48000
NAMES = [n for n, _, _ in g.POSITIONS]


# ---------------------------------------------------------------- live graph
dump = json.loads(subprocess.run(["pw-dump"], capture_output=True, text=True, check=True).stdout)
props = {o["id"]: (o.get("info") or {}).get("props") or {} for o in dump}
by_name = {p.get("node.name"): i for i, p in props.items() if p.get("node.name")}
out_id = by_name["master_position.output"]
dev_id = next(o["info"]["input-node-id"] for o in dump
              if o.get("type") == "PipeWire:Interface:Link" and o["info"]["output-node-id"] == out_id)
dev = props[dev_id]
dev_pos = [p for p in dev.get("audio.position", "").replace(",", " ").replace("[", " ").replace("]", " ").split()
           if p in g.IDX]

# The device's settings, read as the plugin's config.rs reads them: [global]
# first, then the device's own section on top (angles combine per position).
HOME = os.path.expanduser("~")
SETTINGS = os.environ.get("SPATIAL_AUDIO_SETTINGS", os.path.join(HOME, ".config/spatial-audio/settings.ini"))
ACTIVE = os.environ.get("SPATIAL_AUDIO_CONFIG", os.path.join(HOME, ".local/state/wireplumber/spatial-audio-active"))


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


_settings = read_settings()
_sections = [_settings.get("global", {}), _settings.get('device "%s"' % dev["node.name"], {})]
angles = {}
for sec in _sections:
    for item in (sec.get("angles") or "").split(","):
        parts = [x.strip() for x in item.split(":")]
        name = parts[0].upper()
        if len(parts) < 2 or name not in g.POS:
            continue
        try:
            az = float(parts[1])
        except ValueError:
            continue                      # config.rs: warned and ignored
        try:
            el = float(parts[2])
        except (IndexError, ValueError):
            el = g.POS[name][1]           # config.rs: the standard elevation
        angles[name] = (az, el)
lfe_db = 0.0
for sec in _sections:
    if "lfe_gain_db" in sec:
        try:
            lfe_db = float(sec["lfe_gain_db"])
        except ValueError:
            lfe_db = 0.0                  # config.rs: unreadable reads as 0
R = g.bed_matrix(set(dev_pos), angles, lfe_db)
print("Master plays into %s (%s), angles %s, lfe_gain_db %g" % (dev["node.name"], " ".join(dev_pos), angles or "standard", lfe_db))


# ---------------------------------------------------------------- record
# The recorders link themselves to the exact monitor ports (node.autoconnect =
# false): with --target, WirePlumber puts the Master in front of a recorder
# aimed at the default device, so it would record the Master's input instead.
def record(name, positions, path):
    return subprocess.Popen(
        ["timeout", str(SECONDS), "pw-record", "-a", "--format", "f32", "--rate", str(RATE),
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


tmp = tempfile.mkdtemp(prefix="master-check-")
in_path, out_path = os.path.join(tmp, "master_in.raw"), os.path.join(tmp, "device_out.raw")
rec_in, rec_out = "master_check_in.%d" % os.getpid(), "master_check_out.%d" % os.getpid()
procs = [record(rec_in, NAMES, in_path), record(rec_out, dev_pos, out_path)]
for _ in range(50):
    if input_ports(rec_in) == len(NAMES) and input_ports(rec_out) == len(dev_pos):
        break
    time.sleep(0.1)
time.sleep(0.3)
for p in NAMES:
    link("master_position:monitor_" + p, "%s:input_%s" % (rec_in, p))
for p in dev_pos:
    link("%s:monitor_%s" % (dev["node.name"], p), "%s:input_%s" % (rec_out, p))
for p in procs:
    p.wait()


def load(path, nch):
    a = array.array("f")
    with open(path, "rb") as f:
        a.frombytes(f.read())
    os.remove(path)
    n = len(a) // nch
    return [a[c::nch][:n] for c in range(nch)], n


xin, n_in = load(in_path, len(NAMES))
yout, n_out = load(out_path, len(dev_pos))
os.rmdir(tmp)
print("recorded %.2f s of Master input, %.2f s of device output" % (n_in / RATE, n_out / RATE))


# ---------------------------------------------------------------- analyse
def db(x):
    return 10 * math.log10(x) if x > 0 else float("-inf")


def power(x, a=0, b=None):
    b = len(x) if b is None else b
    return sum(v * v for v in x[a:b]) / max(1, b - a)


print("\nMaster input, level per position (dBFS RMS):")
active = []
for i, name in enumerate(NAMES):
    p = power(xin[i])
    if p > 1e-12:                       # above -120 dBFS
        active.append(i)
        print("  %-5s %7.1f" % (name, db(p)))
print("  other %d positions silent" % (len(NAMES) - len(active)))
if not active:
    sys.exit("the Master's input is silent: play something into the Master and rerun")

M = [R[g.IDX[s]] for s in dev_pos]                       # device channels x 35 inputs

MIRROR = {}
for i, name in enumerate(NAMES):                          # left/right mirror image of each position
    az, el = g.POS[name]
    MIRROR[i] = i if az in (0, 180) else next(j for j, m in enumerate(NAMES) if g.POS[m] == (-az, el))


def predict(swap=False):
    out = []
    for s in range(len(dev_pos)):
        y = [0.0] * n_in
        for i in active:
            src = xin[MIRROR[i]] if swap else xin[i]
            gsi = M[s][i]
            if gsi:
                for k in range(n_in):
                    y[k] += gsi * src[k]
        out.append(y)
    return out


STATUS = read_status = None
st_path = os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/tmp"), "spatial-audio", "master.status")
live_mode = read_kv(st_path).get("mode", "")
PLUGIN = os.path.expanduser("~/.local/lib/ladspa/master-ambisonics.so")


def render_offline(swap=False):
    """The recorded Master input through the installed plugin (live settings)."""
    work = tempfile.mkdtemp(prefix="master-offline-")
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
    d = next(lib.ladspa_descriptor(i) for i in range(8) if lib.ladspa_descriptor(i).contents.Label == b"master")
    h = d.contents.instantiate(d, RATE)
    blk = 1024
    ins = [(C.c_float * blk)() for _ in NAMES]
    outs = [(C.c_float * blk)() for _ in NAMES]
    ctrl = [C.c_float(0.0) for _ in range(3)]
    for k, b in enumerate(ins + outs):
        d.contents.connect_port(h, k, b)
    for k, c in enumerate(ctrl):
        d.contents.connect_port(h, 2 * len(NAMES) + k, C.cast(C.pointer(c), C.POINTER(C.c_float)))
    d.contents.activate(h)
    status = os.path.join(work, "spatial-audio", "master.status")
    start = time.time()
    while "while the HRTF tables are built" in open(status).read() or "rendering=" not in open(status).read():
        assert time.time() - start < 60, "offline plugin never left its stand-in"
        d.contents.run(h, blk)
        time.sleep(0.01)
    for _ in range(4):
        d.contents.run(h, blk)
    print("offline: %s" % next(l for l in open(status).read().splitlines() if l.startswith("rendering="))[10:])
    out = [[] for _ in dev_pos]
    for k0 in range(0, n_in - blk + 1, blk):
        for i, b in enumerate(ins):
            src = xin[MIRROR[i]] if swap else xin[i]
            for k in range(blk):
                b[k] = src[k0 + k]
        d.contents.run(h, blk)
        for s, spk in enumerate(dev_pos):
            out[s].extend(outs[g.IDX[spk]][:blk])
    d.contents.cleanup(h)
    for s in out:
        s.extend([0.0] * (n_in - len(s)))
    return out


if live_mode in ("headphones", "speakers"):
    print("\nlive mode: %s -> prediction = Master input through the installed plugin, offline" % live_mode)
    predict = render_offline
pred = predict()

# Align the recordings (they start up to ~0.5 s apart): coarse on 64-sample
# block energy within +-1 s, then sample-exact.
B = 64


def env(x):
    return [sum(v * v for v in x[k:k + B]) for k in range(0, len(x) - B, B)]


ep, em = env(pred[0]), env(yout[0])
best = max(range(-750, 751), key=lambda L: sum(ep[k] * em[k + L] for k in range(200, min(len(ep), len(em)) - 200)
                                                 if 0 <= k + L < len(em)))
seg = range(RATE, RATE + 16384)
lag = max(range(best * B - 2 * B, best * B + 2 * B + 1),
          key=lambda L: sum(pred[0][k] * yout[0][k + L] for k in seg))
print("\ndevice recording offset vs Master recording: %d samples" % lag)
# The offline plugin starts from silence: its beds headroom (2 s hold, 0.5 s
# glide) only matches the live one after 2.5 s.
start = int(2.6 * RATE) if predict is render_offline else 12000
a, b = max(start, start - lag), min(n_in, n_out - lag) - 12000


def compare(pr, label):
    print("\n%s" % label)
    print("  speaker  measured dBFS  predicted dBFS  residual vs signal")
    for s, spk in enumerate(dev_pos):
        pm = power(yout[s][a + lag:b + lag])
        pp = power(pr[s], a, b)
        res = sum((yout[s][k + lag] - pr[s][k]) ** 2 for k in range(a, b)) / (b - a)
        print("  %-7s %13.1f %15.1f %14.1f dB" % (spk, db(pm), db(pp), db(res) - db(pm)))


compare(pred, "device output vs prediction (%s):" % ("offline plugin" if predict is render_offline else "bed router x Master input"))
compare(predict(swap=True), "control: prediction with left and right swapped:")
