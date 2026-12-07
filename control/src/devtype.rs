//! Headphones or speakers, for a sink that is not the Master's current device:
//! the WirePlumber script's `device_type` (`wireplumber/spatial-audio.lua`).

use crate::pw::{Device, Sink};

/// Form factors that mean headphones (the script's `HEADPHONE_FORM_FACTORS`).
pub const HEADPHONE_FORM_FACTORS: [&str; 4] = ["headphone", "headset", "hands-free", "handset"];

/// "headphones" for a headphone form factor (the node's, else its device's)
/// or an active output route of type headphones / headset for the node's
/// `card.profile.device`; else "speakers".
pub fn device_type(sink: &Sink, devices: &[Device]) -> &'static str {
    let card = sink.device_id.and_then(|id| devices.iter().find(|d| d.id == id));
    let ff = sink.form_factor.as_deref().or_else(|| card.and_then(|c| c.form_factor.as_deref()));
    if ff.is_some_and(|f| HEADPHONE_FORM_FACTORS.contains(&f)) {
        return "headphones";
    }
    if let (Some(card), Some(cpd)) = (card, sink.profile_device)
        && card.routes.iter().any(|r| r.output && r.device == cpd && matches!(r.port_type.as_deref(), Some("headphones" | "headset")))
    {
        return "headphones";
    }
    "speakers"
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pw::Route;

    const LUA: &str = include_str!("../../wireplumber/spatial-audio.lua");

    #[test]
    fn form_factors_match_lua() {
        let start = LUA.find("local HEADPHONE_FORM_FACTORS = {").expect("the table in the Lua script");
        let block = &LUA[start..start + LUA[start..].find('}').unwrap()];
        let names: Vec<&str> = block.split("[\"").skip(1).map(|s| &s[..s.find('"').unwrap()]).collect();
        assert_eq!(names, HEADPHONE_FORM_FACTORS);
    }

    fn sink(ff: Option<&str>, device: Option<u32>, cpd: Option<i32>) -> Sink {
        Sink { device_id: device, profile_device: cpd, form_factor: ff.map(str::to_string), ..Sink::default() }
    }

    fn dev(id: u32, ff: Option<&str>, routes: Vec<Route>) -> Device {
        Device { id, form_factor: ff.map(str::to_string), routes }
    }

    fn route(output: bool, device: i32, t: &str) -> Route {
        Route { output, device, port_type: Some(t.into()) }
    }

    #[test]
    fn device_type_cases() {
        assert_eq!(device_type(&sink(Some("headset"), None, None), &[]), "headphones", "the node's form factor");
        assert_eq!(device_type(&sink(None, Some(7), None), &[dev(7, Some("headphone"), vec![])]), "headphones", "the device's form factor");
        assert_eq!(device_type(&sink(Some("speaker"), Some(7), None), &[dev(7, Some("headphone"), vec![])]), "speakers", "the node's own form factor wins");
        let card = dev(7, None, vec![route(true, 3, "headset"), route(true, 1, "speaker"), route(false, 6, "headphones")]);
        assert_eq!(device_type(&sink(None, Some(7), Some(3)), std::slice::from_ref(&card)), "headphones", "route of the profile device");
        assert_eq!(device_type(&sink(None, Some(7), Some(1)), std::slice::from_ref(&card)), "speakers", "another route");
        assert_eq!(device_type(&sink(None, Some(7), Some(6)), std::slice::from_ref(&card)), "speakers", "an input route doesn't count");
        assert_eq!(device_type(&sink(None, None, Some(3)), &[]), "speakers", "no device");
    }
}
