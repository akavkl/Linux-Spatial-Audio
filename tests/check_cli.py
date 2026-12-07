"""Check the parts of the spatial-audio command that need no PipeWire: the
`distance` / `level` item parsing and merging, their ranges, the refusal of
--global, reading a device's own list, and the plugin errors `settle()`
reports. The command is loaded with private settings files, so the user's
real ones are never touched.

usage: python3 -I tests/check_cli.py
"""
import contextlib
import importlib.machinery
import io
import math
import os
import tempfile
import types

TMP = tempfile.mkdtemp(prefix="spatial-audio-cli-")
os.environ["SPATIAL_AUDIO_SETTINGS"] = os.path.join(TMP, "settings.ini")
os.environ["SPATIAL_AUDIO_CONFIG"] = os.path.join(TMP, "active")
os.environ["XDG_RUNTIME_DIR"] = TMP

_loader = importlib.machinery.SourceFileLoader(
    "spatial_audio_cli", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin", "spatial-audio"))
m = types.ModuleType(_loader.name)
_loader.exec_module(m)
assert m.SETTINGS.startswith(TMP)


def expect_exit(f):
    try:
        f()
    except SystemExit as e:
        assert e.code not in (0, None), "exit without an error"
        return
    raise AssertionError("expected the command to exit with an error")


DIST = (0.2, math.inf)
assert m.merge_items("FL:2, FR:3", [("SL", 1.8)], *DIST) == ("FL:2, FR:3, SL:1.8", [])
assert m.merge_items("FL:2, FR:3", [("FR", 2.5)], *DIST) == ("FL:2, FR:2.5", [])
assert m.merge_items("FL:x, bogus, FR:0.1, SL:2", [("FL", 2)], *DIST) == ("FL:2, SL:2", ["FL:x", "bogus", "FR:0.1"])
assert m.parse_items(["fl:2,FR:3.5"], "distance", *DIST) == [("FL", 2.0), ("FR", 3.5)]
for bad in (["FL:0.1"], ["FL:x"], ["FL"], ["FL:inf"], ["FL:nan"], ["XX:2"]):
    expect_exit(lambda: m.parse_items(bad, "distance", *DIST))
for bad in (["FL:1"], ["FL:-21"], ["FL:nan"]):
    expect_exit(lambda: m.parse_items(bad, "level", -20, 0))
expect_exit(lambda: m.cmd_distance(["FL:2", "--global"]))
expect_exit(lambda: m.cmd_level(["FL:-2", "--global"]))
assert not os.path.exists(m.SETTINGS)                      # refused before anything was written
with open(m.SETTINGS, "w") as f:
    f.write('[global]\ndistances = FC:9\n\n[device "dev"]\ndistances = FL:2\n')
assert m.device_items("dev", "distances") == "FL:2"
assert m.device_items("other", "distances") == ""        # not the [global] value
assert m.plugin_errors([("master", {"serial": "5", "error": "filter too long"}),
                        ("master_decoder", {"serial": "5"})]) == ["master: filter too long"]

# The commands themselves, without PipeWire (nothing to poke here).
m.apply_change = lambda: None
with open(m.SETTINGS, "w") as f:
    f.write('[global]\ndistances = FC:9\n\n[device "dev"]\ndistances = FL:2, FR:abc\n')
out = io.StringIO()
with contextlib.redirect_stdout(out):
    m.cmd_distance(["SL:1.8", "--device", "dev"])
assert m.device_items("dev", "distances") == "FL:2, SL:1.8", m.device_items("dev", "distances")
assert "dropped unreadable item FR:abc" in out.getvalue(), out.getvalue()
with contextlib.redirect_stdout(io.StringIO()):
    m.cmd_level(["sl:-3", "--device", "dev"])
    m.cmd_distance(["FL:2.5", "--device", "dev"])
assert (m.device_items("dev", "levels"), m.device_items("dev", "distances")) == ("SL:-3", "FL:2.5, SL:1.8")
out = io.StringIO()
with contextlib.redirect_stdout(out):
    m.cmd_distance(["--device", "dev"])
    m.cmd_distance(["standard", "--device", "dev"])
    m.cmd_distance(["--device", "dev"])
assert out.getvalue().splitlines() == ["dev: distance FL:2.5, SL:1.8", "dev: distance standard", "dev: distance standard"], out.getvalue()
assert m.read_settings()["global"]["distances"] == "FC:9" and m.device_items("dev", "levels") == "SL:-3"
# A device without a list of its own starts from nothing, not from a [global] value.
with contextlib.redirect_stdout(io.StringIO()):
    m.cmd_distance(["SL:1.8", "--device", "other"])
assert m.device_items("other", "distances") == "SL:1.8", m.device_items("other", "distances")
expect_exit(lambda: m.cmd_distance(["FL:0.1", "--device", "dev"]))
assert m.device_items("dev", "distances") == ""          # a refused value writes nothing

# settle(), with the live parts stubbed: a running plugin that rejected the
# change makes the command print its error and exit with status 1, after the
# usual re-activation; without errors it returns; when nothing is playing it
# says that nothing has checked the setting yet.
os.makedirs(m.STATUS_DIR, exist_ok=True)
with open(m.ACTIVE, "w") as f:
    f.write("[spatial-audio-active]\nserial=6\ndevice=dev\n")


def write_status(label, text):
    with open(os.path.join(m.STATUS_DIR, label + ".status"), "w") as f:
        f.write(text)


def settle():
    """(exit code or None, stdout, stderr) of settle(5)."""
    out, err = io.StringIO(), io.StringIO()
    code = None
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            m.settle(5, timeout=2.0)
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


reactivated = []
m.running_plugins = lambda: ["master", "master_decoder"]
m.poke_reactivate = lambda: reactivated.append(1)
write_status("master", "plugin=master\nserial=6\nerror=filter too long\n")
write_status("master_decoder", "plugin=master_decoder\nserial=6\nlatency_samples=188\nreported_latency=48\n")
code, out, err = settle()
assert code == 1 and reactivated == [1] and "error: master: filter too long" in err, (code, reactivated, out, err)
write_status("master", "plugin=master\nserial=6\nlatency_samples=48\nreported_latency=48\n")
write_status("master_decoder", "plugin=master_decoder\nserial=6\nlatency_samples=48\nreported_latency=48\n")
code, out, err = settle()
assert code is None and reactivated == [1] and err == "", (code, reactivated, out, err)
m.running_plugins = lambda: []
code, out, err = settle()
assert code is None and "nothing is playing" in out, (code, out, err)
print("cli: merge, parse, ranges, non-finite values, --global refused, device-only lists, plugin errors, "
      "distance and level commands, settle (error exit, re-activation, nothing playing)")
