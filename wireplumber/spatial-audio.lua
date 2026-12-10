-- Linux Spatial Audio: WirePlumber side of the PipeWire Master (v2).
-- Installed by generate.py from wireplumber/spatial-audio.lua in the project.
--
-- Follows the device the Master plays into (the sink master_position.output
-- links to) and tells the plugins about it:
--   * writes the device's facts (node name, channel positions, headphones or
--     speakers), PipeWire's clock.allowed-rates (the rates the plugins
--     prebuild headphone filters for) and clock.min-quantum / clock.rate (its
--     smallest quantum, which the plugins keep filter blocks ready for) to
--     State ("spatial-audio-active"), i.e.
--     ~/.local/state/wireplumber/spatial-audio-active, with a new serial, then
--     sets each plugin's Serial control so it rebuilds; the plugin reads that
--     file and the user's ~/.config/spatial-audio/settings.ini;
--   * points Master Ambisonics' and Master Objects' outputs at that device
--     (target.object);
--   * on a 16-bit device sets noise-shaped dither (shaped5) and restores the
--     previous setting when the Master moves on;
--   * when the spatial-audio command pokes the "spatial-audio" metadata after
--     changing settings, bumps the serial so the plugins reread them at once;
--     on its "spatial-audio.reactivate" key, suspends the Master's sinks so
--     PipeWire re-reads a changed plugin latency (a short gap).
-- The sandbox has no file I/O; State is the only way to write a file.

local log = Log.open_topic ("s-spatial-audio")

local MASTER_OUT = "master_position.output"
-- filter sink -> the Serial control of its plugin node
local SERIAL_CONTROLS = {
  ["master_position"] = "master:Serial",
  ["master_ambisonics"] = "dec:Serial",
  ["master_objects"] = "obj:Serial",
}
-- outputs that must play into the Master's device, outside the Master's chain
local ROUTED_OUTPUTS = { "master_ambisonics.output", "master_objects.output" }
local HEADPHONE_FORM_FACTORS = {
  ["headphone"] = true, ["headset"] = true, ["hands-free"] = true, ["handset"] = true,
}

local nodes_om = ObjectManager { Interest { type = "node" } }
local links_om = ObjectManager { Interest { type = "link" } }
local devices_om = ObjectManager { Interest { type = "device" } }
local meta_om = ObjectManager {
  Interest { type = "metadata", Constraint { "metadata.name", "=", "default" } },
}

-- PipeWire's own settings (clock.allowed-rates, clock.min-quantum, clock.rate).
local settings_om = ObjectManager {
  Interest { type = "metadata", Constraint { "metadata.name", "=", "settings" } },
}

local state = State ("spatial-audio-active")
local serial = tonumber ((state:load () or {}).serial or "0") or 0
local published = nil   -- "<device>|<positions>|<type>|<rates>" last written
local applied = {}      -- plugin sink bound-id -> serial last set on it
local routed = {}       -- routed output name -> "<output id>:<device serial>"
-- The device given shaped5, by object.serial (PipeWire reuses bound ids: a
-- device made again can get the old one's id, but never its serial).
local dithered = nil    -- { serial = device object.serial, previous = method }

local function node_by_name (name)
  return nodes_om:lookup { Constraint { "node.name", "=", name } }
end

local function node_by_id (id)
  return nodes_om:lookup { Constraint { "bound-id", "=", id, type = "gobject" } }
end

local function node_by_serial (serial)
  return nodes_om:lookup { Constraint { "object.serial", "=", serial } }
end

-- The classes WirePlumber picks a default sink from.
local SINK_CLASSES = { ["Audio/Sink"] = true, ["Audio/Duplex"] = true }

-- The device: the sink the Master's output is linked to. Links to anything
-- else, such as a recorder of the Master's output (OBS, qpwgraph), are not
-- followed: while only those are left, the Master plays into no device.
local function master_device ()
  local out = node_by_name (MASTER_OUT)
  if not out then return nil end
  for link in links_om:iterate {
    Constraint { "link.output.node", "=", out ["bound-id"], type = "pw-global" },
  } do
    local node = node_by_id (tonumber (link.properties ["link.input.node"]))
    if node and SINK_CLASSES [node.properties ["media.class"]] then return node end
  end
  return nil
end

local function positions_of (dev)
  local list = {}
  for p in (dev.properties ["audio.position"] or ""):gmatch ("[%w]+") do
    table.insert (list, p)
  end
  return table.concat (list, ",")
end

-- Route info is a flat struct: count, key1, value1, key2, value2, ...
local function info_value (info, key)
  for i = 2, #info - 1, 2 do
    if info [i] == key then return info [i + 1] end
  end
  return nil
end

-- "headphones" for a headphone jack/headset route or a Bluetooth headphone
-- form factor, else "speakers" (unknown form factors count as speakers).
local function device_type (dev)
  local p = dev.properties
  local card = p ["device.id"] and devices_om:lookup {
    Constraint { "bound-id", "=", tonumber (p ["device.id"]), type = "gobject" },
  }
  local ff = p ["device.form-factor"] or (card and card.properties ["device.form-factor"])
  if ff and HEADPHONE_FORM_FACTORS [ff] then return "headphones" end
  local cpd = tonumber (p ["card.profile.device"])
  if card and cpd then
    for param in card:iterate_params ("Route") do
      local r = param:parse ().properties
      if r and r.direction == "Output" and r.device == cpd and r.info then
        local t = info_value (r.info, "port.type")
        if t == "headphones" or t == "headset" then return "headphones" end
      end
    end
  end
  return "speakers"
end

local function serial_pod (control, value)
  return Pod.Object {
    "Spa:Pod:Object:Param:Props", "Props",
    params = Pod.Struct { control, Pod.Float (value) },
  }
end

local function dither_pod (method)
  return Pod.Object {
    "Spa:Pod:Object:Param:Props", "Props",
    params = Pod.Struct { "dither.method", method },
  }
end

local function props_value (node, key)
  for param in node:iterate_params ("Props") do
    local p = param:parse ().properties
    local l = p and p.params
    if l then
      for i = 1, #l - 1, 2 do
        if l [i] == key then return l [i + 1] end
      end
    end
  end
  return nil
end

-- The negotiated format exists only while the device runs.
local function is_16bit (dev)
  for param in dev:iterate_params ("Format") do
    local f = param:parse ().properties
    if f and type (f.format) == "string" and f.format:find ("S16") then return true end
  end
  return false
end

local function update_dither (dev)
  local serial = dev and dev.properties ["object.serial"]
  if dithered and dithered.serial ~= serial then
    -- Found by serial, which PipeWire never reuses: once that node is gone,
    -- nothing is restored, and no other node is touched.
    local old = node_by_serial (dithered.serial)
    if old then
      old:set_param ("Props", dither_pod (dithered.previous))
      log:info (string.format ("dither restored to %s", dithered.previous))
    end
    dithered = nil
  end
  if dev and serial and not dithered and is_16bit (dev) then
    local prev = tostring (props_value (dev, "dither.method") or "none")
    if prev ~= "shaped5" then
      dev:set_param ("Props", dither_pod ("shaped5"))
      dithered = { serial = serial, previous = prev }
      log:info (string.format ("%s is 16-bit: dither shaped5 (was %s)",
          tostring (dev.properties ["node.name"]), prev))
    end
  end
end

-- "44100,48000,..." from clock.allowed-rates ("[ 44100, 48000, ... ]"), or "".
local function allowed_rates ()
  local m = settings_om:lookup ()
  local v = m and m:find (0, "clock.allowed-rates")
  if not v then return "" end
  local rates = {}
  for r in string.gmatch (v, "%d+") do table.insert (rates, r) end
  return table.concat (rates, ",")
end

-- A number from PipeWire's settings metadata ("" when absent).
local function clock_number (key)
  local m = settings_om:lookup ()
  local v = m and m:find (0, key)
  return v and string.match (v, "%d+") or ""
end

-- force: settings changed (spatial-audio command), so bump the serial even
-- if the device didn't change.
local function apply (force)
  local dev = master_device ()
  if not dev then return end
  local name = dev.properties ["node.name"] or ""
  local positions = positions_of (dev)
  local dtype = device_type (dev)
  local rates = allowed_rates ()
  local min_quantum = clock_number ("clock.min-quantum")
  local clock_rate = clock_number ("clock.rate")
  local key = name .. "|" .. positions .. "|" .. dtype .. "|" .. rates .. "|" .. min_quantum .. "|" .. clock_rate
  if force or key ~= published then
    serial = serial + 1
    state:save {
      serial = tostring (serial), device = name, positions = positions, type = dtype,
      allowed_rates = rates, min_quantum = min_quantum, clock_rate = clock_rate,
    }
    published = key
    log:info (string.format ("serial %d: %s (%s) %s", serial, name, positions, dtype))
  end
  for sink, control in pairs (SERIAL_CONTROLS) do
    local node = node_by_name (sink)
    if node and applied [node ["bound-id"]] ~= serial then
      node:set_param ("Props", serial_pod (control, serial))
      applied [node ["bound-id"]] = serial
    end
  end
  local meta = meta_om:lookup ()
  local dserial = dev.properties ["object.serial"]
  for _, out_name in ipairs (ROUTED_OUTPUTS) do
    local out = node_by_name (out_name)
    if out and meta and dserial then
      local k = tostring (out ["bound-id"]) .. ":" .. dserial
      if routed [out_name] ~= k then
        meta:set (out ["bound-id"], "target.object", "Spa:Id", dserial)
        routed [out_name] = k
        log:info (string.format ("%s -> %s", out_name, name))
      end
    end
  end
  update_dither (dev)
end

-- The spatial-audio command writes the settings file, then sets a key here.
-- A global, like WirePlumber's own metadata.lua: a local that no callback
-- references is garbage-collected after the script loads, destroying the
-- metadata object.
spatial_audio_metadata = ImplMetadata ("spatial-audio")
spatial_audio_metadata:activate (Features.ALL, function (m, e)
  if e then
    log:warning ("cannot create the spatial-audio metadata: " .. tostring (e))
  end
end)
spatial_audio_metadata:connect ("changed", function (m, subject, key, vtype, value)
  if key == "spatial-audio.reactivate" then
    -- A plugin's latency changed: PipeWire reads it only when the plugin is
    -- activated, so suspend the Master's sinks (new instances on resume).
    for sink, _ in pairs (SERIAL_CONTROLS) do
      local node = node_by_name (sink)
      if node then
        node:send_command ("Suspend")
        log:info (string.format ("%s suspended to re-read its latency", sink))
      end
    end
  else
    apply (true)
  end
end)

nodes_om:connect ("object-added", function () apply (false) end)
links_om:connect ("object-added", function () apply (false) end)
links_om:connect ("object-removed", function () apply (false) end)
meta_om:connect ("object-added", function () apply (false) end)
nodes_om:activate ()
links_om:activate ()
devices_om:activate ()
meta_om:activate ()
settings_om:connect ("object-added", function (om, m)
  m:connect ("changed", function (_, subject, key)
    if key == "clock.allowed-rates" or key == "clock.min-quantum" or key == "clock.rate" then
      apply (false)
    end
  end)
  apply (false)
end)
settings_om:activate ()

-- A device's format (16-bit?) or route (headphones plugged in?) changed.
SimpleEventHook {
  name = "spatial-audio/params-changed",
  interests = {
    EventInterest {
      Constraint { "event.type", "=", "node-params-changed" },
      Constraint { "event.subject.param-id", "c", "Format", "Props" },
    },
    EventInterest {
      Constraint { "event.type", "=", "device-params-changed" },
      Constraint { "event.subject.param-id", "c", "Route", "EnumRoute" },
    },
  },
  execute = function (event) apply (false) end,
}:register ()
