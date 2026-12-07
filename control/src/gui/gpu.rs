//! Which GPU the GUI renders on: the user's saved choice if it is still there
//! and can present to the window, else by rank (integrated, discrete,
//! virtual / other, CPU), the first that can present.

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

/// The index of the adapter to use among (key, rank, can present), or `None`
/// when none can present.
pub fn choose(cands: &[(AdapterKey, u8, bool)], saved: Option<&AdapterKey>) -> Option<usize> {
    if let Some(k) = saved
        && let Some(i) = cands.iter().position(|(key, _, ok)| key == k && *ok)
    {
        return Some(i);
    }
    (0..cands.len()).filter(|&i| cands[i].2).min_by_key(|&i| cands[i].1)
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
