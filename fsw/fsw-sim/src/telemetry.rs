//! Exporting a run as a watchable record.
//!
//! The acceptance suites reduce a run to a handful of numbers — a ratio, a
//! percentile, a peak. Those numbers are the evidence, and they are not the
//! behaviour: `0.997 on_plan` does not show the vehicle slewing at a segment
//! boundary, the wheels filling along the axis gravity gradient is pushing, or
//! the estimator converging one axis at a time because eclipse left it a single
//! reference vector. The scenarios already record all of that per cycle and
//! then throw it away at the end of the test. This module writes it out.
//!
//! # Why the JSON is written by hand
//!
//! Not for the reason `fsw-proto` is hand-written — there is no second
//! implementation to disagree with here, so none of that argument applies.
//! The reasons are smaller and specific: this is a host-only development
//! artifact in a workspace whose entire dependency list is three crates, and
//! float formatting is the thing that actually governs the file size. Writing
//! the digits explicitly is worth more than deriving them, because
//! `serde_json` would emit `0.07499999999999999` for a number that means
//! 0.075 and triple the artifact for no information.
//!
//! # Precision
//!
//! Each quantity is written at the precision it is *known* to, not at the
//! precision `f64` can represent. A unit vector gets five decimals (about
//! 20 µrad, far below anything the estimator resolves); an area gets six
//! (0.01 cm², against a vehicle whose envelope is 100–1000 cm²); a position
//! gets one decimal of a kilometre. Rounding here is not lossy in any sense
//! the viewer cares about, and it roughly halves the file.

use crate::campaign_run::{CampaignReport, CampaignScenario};
use crate::scenario::{Scenario, ScenarioReport};
use fsw_core::attitude::Quat;
use fsw_core::linalg::Vec3;
use fsw_core::modes::Mode;
use fsw_proto::{
    STATUS_ACQUIRING, STATUS_DEGRADED, STATUS_NOMINAL, STATUS_NO_PLAN, STATUS_REJECTED,
    STATUS_REVERTED,
};
use std::fmt::Write as _;

/// Bumped when the shape changes in a way a reader has to know about.
pub const SCHEMA: &str = "fsw.telemetry.v1";

/// Sentinel the campaign layer uses for "not inside any segment".
const NO_SEGMENT: u8 = 0xFF;

// ------------------------------------------------------------- formatting ---

/// A number at fixed precision, with trailing zeros trimmed.
///
/// Non-finite values become `null` rather than `NaN`, which is not JSON and
/// which every browser parser rejects. A filter that has diverged is a real
/// thing to want to see, so it has to survive the trip rather than break it.
fn num(v: f64, dp: usize) -> String {
    if !v.is_finite() {
        return "null".into();
    }
    let mut s = format!("{v:.dp$}");
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    // `-0` is valid JSON but reads as a bug in a viewer.
    if s == "-0" {
        s = "0".into();
    }
    s
}

fn vec3(v: Vec3<f64>, dp: usize) -> String {
    format!("[{},{},{}]", num(v.x, dp), num(v.y, dp), num(v.z, dp))
}

/// A quaternion as `[w,x,y,z]`, sign-normalised; `null` if it is not a
/// rotation.
///
/// Two separate concerns, both worth handling here rather than in the viewer:
///
/// A non-unit quaternion is the HIL path's sentinel for "the firmware has no
/// attitude estimate yet", which is a real state and not an error. It is
/// written as `null` so a reader cannot render a zero quaternion as some
/// arbitrary orientation.
///
/// `q` and `−q` are otherwise the same rotation, which `fsw-core`'s property
/// tests hold deliberately. A viewer interpolating between successive samples
/// does not know that, and a sign flip between two frames renders as the
/// vehicle snapping through a full turn. Choosing `w >= 0` costs nothing here
/// and removes a whole class of confusing artefact downstream.
fn quat(q: Quat<f64>, dp: usize) -> String {
    let n = (q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z).sqrt();
    if !n.is_finite() || (n - 1.0).abs() > 1e-3 {
        return "null".into();
    }
    let s = if q.w < 0.0 { -1.0 } else { 1.0 };
    format!(
        "[{},{},{},{}]",
        num(q.w * s, dp),
        num(q.x * s, dp),
        num(q.y * s, dp),
        num(q.z * s, dp)
    )
}

fn boolean(b: bool) -> &'static str {
    if b {
        "1"
    } else {
        "0"
    }
}

fn quoted(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn status_label(status: u8) -> &'static str {
    match status {
        STATUS_NOMINAL => "nominal",
        STATUS_ACQUIRING => "acquiring",
        STATUS_DEGRADED => "degraded",
        STATUS_REVERTED => "reverted",
        STATUS_REJECTED => "rejected",
        STATUS_NO_PLAN => "no_plan",
        _ => "unknown",
    }
}

fn mode_label(mode: Mode) -> &'static str {
    match mode {
        Mode::Detumble => "detumble",
        Mode::Acquire => "acquire",
        Mode::Nominal => "nominal",
    }
}

// ------------------------------------------------------------------ films ---

/// What a film is of, for the viewer to caption itself with.
pub struct FilmMeta<'a> {
    /// Short identifier; also the filename stem.
    pub name: &'a str,
    /// One line, shown as the title.
    pub label: &'a str,
    /// What the run is meant to show, including any caveat that belongs
    /// next to it. Written into the artifact rather than the viewer so the
    /// caveat cannot drift away from the data it qualifies.
    pub note: &'a str,
    /// Seconds between samples.
    pub cadence_s: f64,
}

/// A campaign run: the ground segment's plan, flown.
pub fn campaign_film(
    meta: &FilmMeta,
    sc: &CampaignScenario,
    report: &CampaignReport,
    tolerance: f64,
) -> String {
    let mut out = String::with_capacity(report.samples.len() * 320 + 2048);

    out.push_str("{\n");
    let _ = writeln!(out, "  \"schema\": {},", quoted(SCHEMA));
    out.push_str("  \"kind\": \"campaign\",\n");
    let _ = writeln!(out, "  \"name\": {},", quoted(meta.name));
    let _ = writeln!(out, "  \"label\": {},", quoted(meta.label));
    let _ = writeln!(out, "  \"note\": {},", quoted(meta.note));
    let _ = writeln!(out, "  \"cadence_s\": {},", num(meta.cadence_s, 3));

    // The vehicle, so the viewer can draw the body and the area function to
    // scale instead of inventing a shape.
    let area = &sc.vehicle.area;
    out.push_str("  \"vehicle\": {\n");
    let _ = writeln!(out, "    \"area_coeff_m2\": {},", vec3(area.coeff, 6));
    let _ = writeln!(out, "    \"min_area_m2\": {},", num(area.min_area(), 6));
    let _ = writeln!(out, "    \"max_area_m2\": {},", num(area.max_area(), 6));
    let _ = writeln!(
        out,
        "    \"inertia_kg_m2\": {},",
        vec3(sc.vehicle.mass.inertia, 6)
    );
    let _ = writeln!(
        out,
        "    \"max_wheel_momentum_nms\": {}",
        num(sc.controller.wheels.max_momentum, 6)
    );
    out.push_str("  },\n");

    // The verdict, computed the way the ground segment computes it.
    out.push_str("  \"result\": {\n");
    let _ = writeln!(
        out,
        "    \"planned_area_time_cm2_s\": {},",
        report.planned_area_time_cm2_s
    );
    let _ = writeln!(
        out,
        "    \"achieved_area_time_cm2_s\": {},",
        report.achieved_area_time_cm2_s
    );
    let _ = writeln!(
        out,
        "    \"true_area_time_cm2_s\": {},",
        num(report.true_area_time_cm2_s, 1)
    );
    let _ = writeln!(out, "    \"ratio\": {},", num(report.ratio(), 5));
    let _ = writeln!(
        out,
        "    \"verdict\": {},",
        quoted(report.verdict(tolerance))
    );
    let _ = writeln!(out, "    \"divergence_tolerance\": {},", num(tolerance, 4));
    let _ = writeln!(
        out,
        "    \"worst_momentum_fraction\": {},",
        num(report.worst_momentum_fraction, 5)
    );
    let _ = writeln!(
        out,
        "    \"min_battery_soc\": {},",
        num(report.min_battery_soc, 5)
    );
    let _ = writeln!(out, "    \"degraded_cycles\": {},", report.degraded_cycles);
    let _ = writeln!(
        out,
        "    \"power_override_cycles\": {},",
        report.power_override_cycles
    );
    let _ = writeln!(out, "    \"reverted_cycles\": {},", report.reverted_cycles);
    let _ = writeln!(out, "    \"cycles\": {}", report.cycles);
    out.push_str("  },\n");

    // Per-sample keys, documented once here rather than repeated 4000 times.
    out.push_str(
        "  \"fields\": {\
\n    \"t\": \"seconds since start\",\
\n    \"seg\": \"segment index, null between segments\",\
\n    \"pl\": \"planned area, m^2\",\
\n    \"cm\": \"commanded area after any degradation, m^2\",\
\n    \"ac\": \"achieved area from the true attitude, m^2\",\
\n    \"st\": \"status label\",\
\n    \"h\": \"wheel momentum, fraction of storage\",\
\n    \"soc\": \"battery state of charge\",\
\n    \"si\": \"solar incidence on the wing\",\
\n    \"ec\": \"in eclipse\",\
\n    \"ps\": \"in a ground station pass\",\
\n    \"pe\": \"pointing error, rad\",\
\n    \"q\": \"true attitude, body->TEME, [w,x,y,z]\",\
\n    \"qc\": \"commanded attitude, [w,x,y,z]\",\
\n    \"vb\": \"airflow direction in body coordinates\",\
\n    \"sb\": \"sun direction in body coordinates, zero in eclipse\",\
\n    \"hb\": \"per-axis wheel momentum, signed fraction of storage\",\
\n    \"po\": \"TEME position, km\"\
\n  },\n",
    );

    out.push_str("  \"samples\": [\n");
    for (i, s) in report.samples.iter().enumerate() {
        if i > 0 {
            out.push_str(",\n");
        }
        let seg = if s.segment_index == NO_SEGMENT {
            "null".into()
        } else {
            s.segment_index.to_string()
        };
        let _ = write!(
            out,
            "    {{\"t\":{},\"seg\":{},\"pl\":{},\"cm\":{},\"ac\":{},\"st\":{},\
             \"h\":{},\"soc\":{},\"si\":{},\"ec\":{},\"ps\":{},\"pe\":{},\
             \"q\":{},\"qc\":{},\"vb\":{},\"sb\":{},\"hb\":{},\"po\":{}}}",
            num(s.t_s, 1),
            seg,
            num(s.planned_area_m2, 6),
            num(s.commanded_area_m2, 6),
            num(s.achieved_area_m2, 6),
            quoted(status_label(s.status)),
            num(s.momentum_fraction, 5),
            num(s.battery_soc, 4),
            num(s.solar_incidence, 4),
            boolean(s.eclipsed),
            boolean(s.in_pass),
            num(s.pointing_error_rad, 6),
            quat(s.q_true, 5),
            quat(s.q_cmd, 5),
            vec3(s.v_hat_body, 5),
            vec3(s.sun_body, 5),
            vec3(s.momentum_body, 5),
            vec3(s.position_km, 1),
        );
    }
    out.push_str("\n  ]\n}\n");
    out
}

/// An attitude-control run: detumble, acquisition, pointing.
pub fn scenario_film(meta: &FilmMeta, sc: &Scenario, report: &ScenarioReport) -> String {
    let mut out = String::with_capacity(report.samples.len() * 220 + 2048);

    out.push_str("{\n");
    let _ = writeln!(out, "  \"schema\": {},", quoted(SCHEMA));
    out.push_str("  \"kind\": \"attitude\",\n");
    let _ = writeln!(out, "  \"name\": {},", quoted(meta.name));
    let _ = writeln!(out, "  \"label\": {},", quoted(meta.label));
    let _ = writeln!(out, "  \"note\": {},", quoted(meta.note));
    let _ = writeln!(out, "  \"cadence_s\": {},", num(meta.cadence_s, 3));

    let area = &sc.vehicle.area;
    out.push_str("  \"vehicle\": {\n");
    let _ = writeln!(out, "    \"area_coeff_m2\": {},", vec3(area.coeff, 6));
    let _ = writeln!(out, "    \"min_area_m2\": {},", num(area.min_area(), 6));
    let _ = writeln!(out, "    \"max_area_m2\": {},", num(area.max_area(), 6));
    let _ = writeln!(
        out,
        "    \"inertia_kg_m2\": {}",
        vec3(sc.vehicle.mass.inertia, 6)
    );
    out.push_str("  },\n");

    out.push_str(
        "  \"fields\": {\
\n    \"t\": \"seconds since start\",\
\n    \"md\": \"flight mode\",\
\n    \"rt\": \"true body rate magnitude, rad/s\",\
\n    \"pe\": \"pointing error, rad\",\
\n    \"ee\": \"estimator error against truth, rad\",\
\n    \"sg\": \"filter 1-sigma attitude uncertainty, rad\",\
\n    \"be\": \"gyro bias error, rad/s\",\
\n    \"h\": \"wheel momentum, fraction of storage\",\
\n    \"ec\": \"in eclipse\",\
\n    \"mv\": \"magnetometer sample accepted this cycle\",\
\n    \"ar\": \"projected frontal area, m^2\",\
\n    \"q\": \"true attitude, body->TEME, [w,x,y,z]\",\
\n    \"qe\": \"estimated attitude, [w,x,y,z]\",\
\n    \"qc\": \"commanded attitude, [w,x,y,z]\",\
\n    \"w\": \"true body rate vector, rad/s\",\
\n    \"fl\": \"injected hardware fault active, or null\",\
\n    \"rq\": \"forced re-acquisitions so far\"\
\n  },\n",
    );

    out.push_str("  \"samples\": [\n");
    for (i, s) in report.samples.iter().enumerate() {
        if i > 0 {
            out.push_str(",\n");
        }
        let _ = write!(
            out,
            "    {{\"t\":{},\"md\":{},\"rt\":{},\"pe\":{},\"ee\":{},\"sg\":{},\
             \"be\":{},\"h\":{},\"ec\":{},\"mv\":{},\"ar\":{},\
             \"fl\":{},\"rq\":{},\
             \"q\":{},\"qe\":{},\"qc\":{},\"w\":{}}}",
            num(s.t_s, 2),
            quoted(mode_label(s.mode)),
            num(s.rate_true, 7),
            num(s.pointing_error_rad, 6),
            num(s.estimator_error_rad, 6),
            num(s.attitude_sigma_rad, 6),
            num(s.bias_error_rad_s, 8),
            num(s.wheel_momentum_fraction, 5),
            boolean(s.eclipsed),
            boolean(s.magnetometer_valid),
            num(s.area_m2, 6),
            match s.fault {
                Some(f) => quoted(f),
                None => "null".to_string(),
            },
            s.reacquisitions,
            quat(s.q_true, 5),
            quat(s.q_est, 5),
            quat(s.q_cmd, 5),
            vec3(s.omega_true, 7),
        );
    }
    out.push_str("\n  ]\n}\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_trimmed_and_never_nan() {
        assert_eq!(num(0.075, 6), "0.075");
        assert_eq!(num(1.0, 6), "1");
        assert_eq!(num(-0.0000001, 5), "0");
        assert_eq!(num(f64::NAN, 5), "null");
        assert_eq!(num(f64::INFINITY, 5), "null");
    }

    /// A sign flip between frames renders as a full-turn snap in a viewer.
    #[test]
    fn quaternions_are_sign_normalised() {
        let q = Quat::new(-0.5, 0.5, -0.5, 0.5);
        assert_eq!(quat(q, 5), "[0.5,-0.5,0.5,-0.5]");
    }

    /// The HIL path's "no estimate yet" sentinel must not render as an
    /// orientation.
    #[test]
    fn a_non_rotation_quaternion_is_null() {
        assert_eq!(quat(Quat::new(0.0, 0.0, 0.0, 0.0), 5), "null");
        assert_eq!(quat(Quat::new(f64::NAN, 0.0, 0.0, 0.0), 5), "null");
    }

    #[test]
    fn strings_are_escaped() {
        assert_eq!(quoted("a\"b\\c"), "\"a\\\"b\\\\c\"");
    }
}
