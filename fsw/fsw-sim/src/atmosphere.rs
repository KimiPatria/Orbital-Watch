//! Thermospheric density — a port of `backend/app/astro/atmosphere.py`.
//!
//! Same model family as the ground segment **by construction, not by
//! coincidence**. If the two disagreed about density they would disagree about
//! drag authority, and a campaign the ground certified would be one the flight
//! software could not fly. `tests/atmosphere_parity.rs` checks the port against
//! values computed by the Python model over a grid.
//!
//! The design rationale is the ground segment's and is repeated here only in
//! summary: a full empirical model like NRLMSISE-00 buys accuracy this pipeline
//! cannot use, because the surrounding numbers — TLE-derived uncertainty, a
//! multi-day solar flux *forecast* — are already good only to tens of percent.
//! A layered exponential whose scale height responds to solar and geomagnetic
//! activity sits well inside that error budget.
//!
//! Activity enters as an **altitude** correction rather than a multiplier:
//! solar EUV and geomagnetic heating inflate the thermosphere rather than
//! scaling it uniformly. That costs the same arithmetic and gets the asymmetry
//! right — roughly 3.5x the reference density at 400 km at solar maximum but
//! about an eighth at solar minimum, which a symmetric correction cannot
//! reproduce.

/// Reference profile at moderate activity (F10.7 = 140, Ap = 9):
/// altitude (km), mass density (kg/m^3). Log-linear interpolation between rows
/// is exactly an exponential atmosphere with that layer's scale height.
const LAYERS: [(f64, f64); 17] = [
    (100.0, 5.60e-07),
    (120.0, 2.20e-08),
    (150.0, 2.00e-09),
    (180.0, 5.30e-10),
    (200.0, 2.70e-10),
    (250.0, 6.50e-11),
    (300.0, 2.20e-11),
    (350.0, 8.30e-12),
    (400.0, 3.30e-12),
    (450.0, 1.40e-12),
    (500.0, 6.20e-13),
    (550.0, 2.90e-13),
    (600.0, 1.40e-13),
    (700.0, 3.80e-14),
    (800.0, 1.20e-14),
    (900.0, 5.20e-15),
    (1000.0, 2.60e-15),
];

pub const REFERENCE_F107: f64 = 140.0;
pub const REFERENCE_AP: f64 = 9.0;

/// Base of the thermosphere: below this, density barely responds to activity,
/// so the inflation is anchored here.
const H_BASE_KM: f64 = 120.0;

/// Exospheric temperature (K), Jacchia-style.
///
/// The 81-day mean sets the cycle-scale level; the daily value adds the
/// 27-day solar-rotation ripple. Geomagnetic heating saturates, so a moderate
/// storm buys most of the effect a severe one does.
fn exospheric_temperature(f107: f64, f107_81: f64, ap: f64) -> f64 {
    let mut t = 379.0 + 3.24 * f107_81 + 1.30 * (f107 - f107_81);
    t += ap + 100.0 * (1.0 - (-0.08 * ap.max(0.0)).exp());
    t
}

fn reference_temperature() -> f64 {
    exospheric_temperature(REFERENCE_F107, REFERENCE_F107, REFERENCE_AP)
}

/// Reference-activity density by log-linear interpolation.
fn base_density(alt_km: f64) -> f64 {
    let first = LAYERS[0];
    let last = LAYERS[LAYERS.len() - 1];
    if alt_km <= first.0 {
        // Below the table nothing survives long enough to be screened, but
        // stay monotone rather than returning something non-physical.
        return first.1;
    }
    if alt_km >= last.0 {
        // Extrapolate on the top layer's scale height rather than clamping, so
        // the model stays smooth for high-perigee objects.
        let prev = LAYERS[LAYERS.len() - 2];
        let h_scale = (last.0 - prev.0) / (prev.1.ln() - last.1.ln());
        return (last.1.ln() - (alt_km - last.0) / h_scale).exp();
    }
    for w in LAYERS.windows(2) {
        let (h0, r0) = w[0];
        let (h1, r1) = w[1];
        if alt_km <= h1 {
            let f = (alt_km - h0) / (h1 - h0);
            return (r0.ln() + f * (r1.ln() - r0.ln())).exp();
        }
    }
    last.1
}

/// Thermospheric mass density, kg/m^3.
///
/// * `f107` — daily 10.7 cm solar flux (sfu)
/// * `f107_81` — 81-day centred mean
/// * `ap` — daily average planetary geomagnetic index
pub fn density_kg_m3(alt_km: f64, f107: f64, f107_81: f64, ap: f64) -> f64 {
    if alt_km <= H_BASE_KM {
        return base_density(alt_km);
    }
    let m = exospheric_temperature(f107, f107_81, ap) / reference_temperature();
    // Hotter thermosphere -> inflated -> the density found at h under
    // reference conditions is now found higher up.
    let alt_eff = H_BASE_KM + (alt_km - H_BASE_KM) / m.max(0.2);
    base_density(alt_eff)
}

/// Density at reference activity.
pub fn density_reference(alt_km: f64) -> f64 {
    density_kg_m3(alt_km, REFERENCE_F107, REFERENCE_F107, REFERENCE_AP)
}

/// Local density scale height, km.
pub fn scale_height_km(alt_km: f64, f107: f64, f107_81: f64, ap: f64) -> f64 {
    let dh = 1.0;
    let lo = density_kg_m3(alt_km - dh, f107, f107_81, ap);
    let hi = density_kg_m3(alt_km + dh, f107, f107_81, ap);
    let slope = (hi.ln() - lo.ln()) / (2.0 * dh);
    if slope >= -1e-9 {
        100.0
    } else {
        -1.0 / slope
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn density_decreases_monotonically_with_altitude() {
        let mut last = f64::INFINITY;
        let mut h = 100.0;
        while h <= 1000.0 {
            let d = density_reference(h);
            assert!(d < last, "density rose at {h} km");
            last = d;
            h += 5.0;
        }
    }

    /// The calibration anchor: SGP4's B* for an archived ISS TLE at 416 km
    /// with F10.7 ~ 70 implies rho = 3.9e-13, derived from real tracking data
    /// rather than from another model.
    ///
    /// The model returns 4.80e-13 — 23% high, inside the 25-35% error the
    /// ground segment charges itself at this altitude. Note that
    /// `atmosphere.py`'s docstring claims 4.1e-13 here; that figure is stale
    /// relative to its own code, and `tests/atmosphere_parity.rs` records the
    /// discrepancy rather than quietly matching the prose.
    #[test]
    fn matches_the_tracking_derived_anchor_within_the_error_budget() {
        let rho = density_kg_m3(416.0, 70.0, 70.0, 9.0);
        assert!(
            (rho - 3.9e-13).abs() / 3.9e-13 < 0.35,
            "expected the ISS anchor to within the stated error budget, got {rho:e}"
        );
    }

    /// Activity response must be large and *asymmetric* — that asymmetry is
    /// the whole reason the correction is applied in altitude rather than as a
    /// multiplier.
    #[test]
    fn solar_response_is_large_and_asymmetric() {
        let quiet = density_kg_m3(400.0, 70.0, 70.0, 9.0);
        let reference = density_reference(400.0);
        let active = density_kg_m3(400.0, 250.0, 250.0, 9.0);

        assert!(
            active / reference > 2.5,
            "solar max should raise density a lot"
        );
        assert!(reference / quiet > 4.0, "solar min should cut it a lot");
        // Asymmetric: the drop at minimum is bigger than the rise at maximum.
        assert!(
            reference / quiet > active / reference,
            "a symmetric response would mean the altitude correction is wrong"
        );
    }

    #[test]
    fn a_geomagnetic_storm_raises_density_at_400km() {
        let calm = density_kg_m3(400.0, 140.0, 140.0, 4.0);
        let storm = density_kg_m3(400.0, 140.0, 140.0, 80.0);
        assert!(storm / calm > 1.5, "storm ratio {}", storm / calm);
    }

    #[test]
    fn scale_height_is_sane_in_leo() {
        for h in [300.0, 400.0, 500.0, 600.0] {
            let sh = scale_height_km(h, REFERENCE_F107, REFERENCE_F107, REFERENCE_AP);
            assert!((20.0..120.0).contains(&sh), "scale height {sh} at {h} km");
        }
    }

    #[test]
    fn interpolation_reproduces_the_table_rows_exactly() {
        for (h, rho) in LAYERS {
            let got = density_reference(h);
            assert!(
                (got - rho).abs() / rho < 1e-9,
                "table row {h} km: expected {rho:e}, got {got:e}"
            );
        }
    }
}
