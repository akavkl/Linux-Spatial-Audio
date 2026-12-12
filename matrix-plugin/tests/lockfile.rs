//! lsa-core has its own Cargo.lock (it is a package of its own, used by path):
//! the plugin's lock must pin every crate core depends on at the version,
//! source and checksum core's lock does, so the renderer the plugin builds is
//! the one core's tests checked (same FFTs, same output).

use std::collections::BTreeMap;

/// `[[package]]` entries: name -> (version, source, checksum).
fn packages(text: &str) -> BTreeMap<String, (String, String, String)> {
    let mut out = BTreeMap::new();
    for block in text.split("[[package]]").skip(1) {
        let field = |key: &str| {
            block
                .lines()
                .find_map(|l| l.strip_prefix(key).and_then(|r| r.trim_start().strip_prefix('=')).map(|v| v.trim().trim_matches('"').to_string()))
                .unwrap_or_default()
        };
        out.insert(field("name"), (field("version"), field("source"), field("checksum")));
    }
    out
}

#[test]
fn the_plugin_locks_cores_dependencies_as_core_does() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let core = packages(&std::fs::read_to_string(dir.join("../core/Cargo.lock")).unwrap());
    let plugin = packages(&std::fs::read_to_string(dir.join("Cargo.lock")).unwrap());
    assert!(core.contains_key("rustfft") && core.contains_key("realfft"), "core's lock lists its FFTs");
    for (name, want) in &core {
        if name == "lsa-core" {
            continue;
        }
        assert_eq!(plugin.get(name), Some(want), "{name}: the plugin's lock differs from core's");
    }
    let (version, ..) = &plugin["lsa-core"];
    assert_eq!(version, &core["lsa-core"].0, "lsa-core's version");
}
