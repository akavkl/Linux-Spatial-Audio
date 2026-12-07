//! Which GPU the GUI renders on: the user's saved choice if it is still there
//! and can present to the window; else the GPU that drives the display (by
//! rank when several do: integrated, then discrete); else by rank (integrated,
//! discrete, virtual / other, CPU), the first that can present.

use std::io;
use std::path::Path;

use eframe::wgpu;

/// An adapter as it is saved: ids survive driver updates, names may not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterKey {
    pub vendor: u32,
    pub device: u32,
    pub backend: String,
}

/// An adapter for the Preferences list.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuEntry {
    pub key: AdapterKey,
    pub name: String,
    pub kind: String,
    pub in_use: bool,
}

/// Lower is preferred.
pub fn rank(t: wgpu::DeviceType) -> u8 {
    match t {
        wgpu::DeviceType::IntegratedGpu => 0,
        wgpu::DeviceType::DiscreteGpu => 1,
        wgpu::DeviceType::VirtualGpu | wgpu::DeviceType::Other => 2,
        wgpu::DeviceType::Cpu => 3,
    }
}

/// An adapter as the selector sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct Cand {
    pub key: AdapterKey,
    pub rank: u8,
    /// It supports the window's surface.
    pub present: bool,
    /// Its GPU drives a connected display.
    pub drives_display: bool,
}

/// The adapter to draw on: the one chosen in Preferences if it can present;
/// else among the GPUs driving a connected display, by rank (integrated
/// first); else by rank among all that can present. `None`: none can.
pub fn pick(cands: &[Cand], saved: Option<&AdapterKey>) -> Option<usize> {
    if let Some(k) = saved
        && let Some(i) = cands.iter().position(|c| &c.key == k && c.present)
    {
        return Some(i);
    }
    let best = |f: &dyn Fn(&Cand) -> bool| (0..cands.len()).filter(|&i| cands[i].present && f(&cands[i])).min_by_key(|&i| cands[i].rank);
    best(&|c| c.drives_display).or_else(|| best(&|_| true))
}

/// (PCI vendor, device) of the GPUs with a connected display, from
/// `/sys/class/drm`.
pub fn display_gpus() -> Vec<(u32, u32)> {
    display_gpus_in(std::path::Path::new("/sys/class/drm"))
}

pub fn display_gpus_in(root: &Path) -> Vec<(u32, u32)> {
    let hex = |p: std::path::PathBuf| std::fs::read_to_string(p).ok().and_then(|v| u32::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok());
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(root) else { return out };
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        // Connectors are named "<card>-<connector>" (card2-eDP-1).
        let Some((card, _)) = name.split_once('-') else { continue };
        if !card.starts_with("card") || std::fs::read_to_string(e.path().join("status")).map(|s| s.trim() != "connected").unwrap_or(true) {
            continue;
        }
        let dev = root.join(card).join("device");
        if let (Some(v), Some(d)) = (hex(dev.join("vendor")), hex(dev.join("device")))
            && !out.contains(&(v, d))
        {
            out.push((v, d));
        }
    }
    out
}

/// The saved choice (`[gpu]` with `vendor`, `device`, `backend`).
pub fn load_pref(path: &Path) -> Option<AdapterKey> {
    let s = crate::ini::Settings::read(path);
    let hex = |k: &str| s.get("gpu", k).and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok());
    Some(AdapterKey { vendor: hex("vendor")?, device: hex("device")?, backend: s.get("gpu", "backend")?.to_string() })
}

pub fn save_pref(path: &Path, k: &AdapterKey) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, format!("[gpu]\nvendor = {:#x}\ndevice = {:#x}\nbackend = {}\n", k.vendor, k.device, k.backend))
}

/// An adapter's key as it is saved.
pub fn key_of(info: &wgpu::AdapterInfo) -> AdapterKey {
    AdapterKey { vendor: info.vendor, device: info.device, backend: format!("{:?}", info.backend).to_lowercase() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(v: u32) -> AdapterKey {
        AdapterKey { vendor: v, device: 1, backend: "vulkan".into() }
    }

    /// (key, rank, can present), no display information.
    fn choose(cands: &[(AdapterKey, u8, bool)], saved: Option<&AdapterKey>) -> Option<usize> {
        let c: Vec<Cand> = cands.iter().map(|(k, r, p)| Cand { key: k.clone(), rank: *r, present: *p, drives_display: false }).collect();
        pick(&c, saved)
    }

    #[test]
    fn ranking_prefers_integrated_then_discrete() {
        use wgpu::DeviceType::*;
        assert!(rank(IntegratedGpu) < rank(DiscreteGpu));
        assert!(rank(DiscreteGpu) < rank(VirtualGpu));
        assert_eq!(rank(VirtualGpu), rank(Other));
        assert!(rank(Other) < rank(Cpu));
        // NVIDIA listed first, Intel second: Intel wins by rank.
        let cands = [(key(0x10de), rank(DiscreteGpu), true), (key(0x8086), rank(IntegratedGpu), true)];
        assert_eq!(choose(&cands, None), Some(1));
        // The integrated one can't present: the discrete one.
        let cands = [(key(0x10de), rank(DiscreteGpu), true), (key(0x8086), rank(IntegratedGpu), false)];
        assert_eq!(choose(&cands, None), Some(0));
    }

    #[test]
    fn saved_adapter_wins_if_it_can_present() {
        let cands = [(key(0x8086), 0, true), (key(0x10de), 1, true)];
        assert_eq!(choose(&cands, Some(&key(0x10de))), Some(1));
        let cands = [(key(0x8086), 0, true), (key(0x10de), 1, false)];
        assert_eq!(choose(&cands, Some(&key(0x10de))), Some(0), "saved one can't present");
    }

    #[test]
    fn saved_adapter_gone_falls_back() {
        let cands = [(key(0x10de), 1, true), (key(0x8086), 0, true)];
        assert_eq!(choose(&cands, Some(&key(0x1002))), Some(1));
    }

    #[test]
    fn nothing_presentable_is_none() {
        assert_eq!(choose(&[(key(1), 0, false), (key(2), 3, false)], None), None);
        assert_eq!(choose(&[], None), None);
    }

    fn cand(v: u32, rank: u8, present: bool, drives: bool) -> Cand {
        Cand { key: key(v), rank, present, drives_display: drives }
    }

    #[test]
    fn the_gpu_driving_the_display_renders() {
        // This laptop: the panel (eDP-1) is on the NVIDIA card; Intel drives nothing.
        let cands = [cand(0x8086, 0, true, false), cand(0x10de, 1, true, true)];
        assert_eq!(pick(&cands, None), Some(1));
        // Hybrid mode: the panel on Intel.
        let cands = [cand(0x8086, 0, true, true), cand(0x10de, 1, true, false)];
        assert_eq!(pick(&cands, None), Some(0));
        // Displays on both: the iGPU first, then the dGPU.
        let cands = [cand(0x10de, 1, true, true), cand(0x8086, 0, true, true)];
        assert_eq!(pick(&cands, None), Some(1));
        // The display's GPU can't present: the ranking over the others.
        let cands = [cand(0x8086, 0, true, false), cand(0x10de, 1, false, true)];
        assert_eq!(pick(&cands, None), Some(0));
        // Nothing known about displays (no sysfs): the ranking.
        let cands = [cand(0x10de, 1, true, false), cand(0x8086, 0, true, false)];
        assert_eq!(pick(&cands, None), Some(1));
        // A GPU chosen in Preferences wins if it can present.
        let cands = [cand(0x8086, 0, true, false), cand(0x10de, 1, true, true)];
        assert_eq!(pick(&cands, Some(&key(0x8086))), Some(0));
    }

    #[test]
    fn display_gpus_from_sysfs() {
        let root = std::env::temp_dir().join(format!("sa-drm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let card = |name: &str, vendor: &str, device: &str| {
            std::fs::create_dir_all(root.join(name).join("device")).unwrap();
            std::fs::write(root.join(name).join("device/vendor"), format!("{vendor}\n")).unwrap();
            std::fs::write(root.join(name).join("device/device"), format!("{device}\n")).unwrap();
        };
        let conn = |name: &str, status: &str| {
            std::fs::create_dir_all(root.join(name)).unwrap();
            std::fs::write(root.join(name).join("status"), format!("{status}\n")).unwrap();
        };
        card("card1", "0x8086", "0x7d67");
        card("card2", "0x10de", "0x2c58");
        conn("card1-DP-1", "disconnected");
        conn("card2-eDP-1", "connected");
        conn("card2-HDMI-A-1", "disconnected");
        std::fs::create_dir_all(root.join("renderD128")).unwrap();
        assert_eq!(display_gpus_in(&root), vec![(0x10de, 0x2c58)]);
        conn("card1-DP-2", "connected");
        let mut both = display_gpus_in(&root);
        both.sort();
        assert_eq!(both, vec![(0x10de, 0x2c58), (0x8086, 0x7d67)]);
        assert!(display_gpus_in(&root.join("missing")).is_empty());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn pref_round_trip() {
        let dir = std::env::temp_dir().join(format!("sa-gpu-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("gui.ini");
        assert_eq!(load_pref(&path), None);
        let k = AdapterKey { vendor: 0x8086, device: 0x7d67, backend: "vulkan".into() };
        save_pref(&path, &k).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "[gpu]\nvendor = 0x8086\ndevice = 0x7d67\nbackend = vulkan\n");
        assert_eq!(load_pref(&path), Some(k));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
