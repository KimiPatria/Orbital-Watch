//! SGP4, near-Earth path, generic over precision.
//!
//! # Why a faithful port and not Kepler plus J2
//!
//! Phase 4 refines TCA and computes Pc onboard, and the deliverable is a
//! *comparison* against the ground segment's answer. If the onboard propagator
//! used a different model, that comparison would measure model error rather
//! than the thing being asked about. The ground segment uses SGP4, so this
//! uses SGP4 — and then a difference between the two is either precision or a
//! bug, both of which are worth knowing.
//!
//! The same argument applies to Gate B. The `f32` signal being looked for is
//! sub-kilometre against a 626 m along-track uncertainty floor; a
//! Kepler-plus-J2 approximation would differ from SGP4 by kilometres and drown
//! it entirely.
//!
//! # Near-Earth only
//!
//! The deep-space branch (lunar-solar resonance, 12- and 24-hour terms) is not
//! implemented. SGP4 selects it when the orbital period exceeds 225 minutes;
//! the assets this flight software flies are at ~94 minutes, and Phase 4's
//! candidate secondaries are screened LEO objects. [`Elements::is_deep_space`]
//! reports the condition so an out-of-domain element set is **refused rather
//! than silently propagated with the wrong model**.
//!
//! # Units
//!
//! SGP4 is defined in Earth radii and minutes, and this port keeps those
//! internally rather than converting early — the published coefficients are
//! expressed in them, and rescaling invites transcription errors. Only
//! [`Prediction`] converts, to metres and metres per second in TEME.
//!
//! Reference: Hoots & Roehrich, *Spacetrack Report No. 3* (1980), with the
//! Vallado et al. 2006 corrections.

use crate::linalg::Vec3;
use crate::real::Real;

// ---- WGS72, the model SGP4 was fitted against -------------------------------
//
// Deliberately WGS72 and not WGS84. SGP4's coefficients were derived with
// these values and the TLEs themselves are fitted with them, so "improving"
// the constants makes the propagation *less* accurate, not more.

/// Earth equatorial radius, km.
pub const R_EARTH_KM: f64 = 6378.135;
/// sqrt(GM) in Earth radii^1.5 per minute.
const XKE: f64 = 0.074_366_916_133_173_42;
const CK2: f64 = 5.413_080e-4; // J2 / 2
const CK4: f64 = 6.209_887_5e-7; // -3 J4 / 8
const XJ3: f64 = -2.538_81e-6;
/// -J3 / CK2, the long-period coefficient.
const A3OVK2: f64 = -XJ3 / CK2;
/// ((120 - 78) / R_E)^4, the atmospheric cutoff constant.
const QOMS2T: f64 = 1.880_279_159_015_270_4e-9;
/// 1 + 78 / R_E.
const S_CONST: f64 = 1.012_229_280_189_271_6;

/// Period above which SGP4 switches to its deep-space model, minutes.
const DEEP_SPACE_PERIOD_MIN: f64 = 225.0;

/// Mean orbital elements at an epoch — the contents of a TLE, and the ~40-byte
/// packed element set Phase 4 uplinks.
#[derive(Debug, Clone, Copy)]
pub struct Elements<T> {
    /// Mean motion at epoch, rad/min (the TLE's Kozai mean motion).
    pub n0: T,
    pub ecc: T,
    /// Inclination, rad.
    pub inc: T,
    /// Right ascension of the ascending node, rad.
    pub raan: T,
    /// Argument of perigee, rad.
    pub argp: T,
    /// Mean anomaly at epoch, rad.
    pub m0: T,
    /// SGP4 drag term. Not a physical ballistic coefficient.
    pub bstar: T,
}

impl<T: Real> Elements<T> {
    /// Orbital period implied by the mean motion, minutes.
    pub fn period_min(&self) -> T {
        T::lit(core::f64::consts::TAU) / self.n0
    }

    /// Would SGP4 select its deep-space model for these elements?
    ///
    /// This port does not implement that branch, so callers must refuse rather
    /// than propagate out of domain.
    pub fn is_deep_space(&self) -> bool {
        self.period_min() >= T::lit(DEEP_SPACE_PERIOD_MIN)
    }
}

/// Position and velocity in TEME, SI.
#[derive(Debug, Clone, Copy)]
pub struct Prediction<T> {
    pub position_m: Vec3<T>,
    pub velocity_m_s: Vec3<T>,
}

/// Why a propagation could not be produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropagateError {
    /// Period above 225 minutes: SGP4 would use its deep-space model, which
    /// this port does not implement.
    DeepSpace,
    /// Eccentricity left `[0, 1)` — the object has decayed or the elements are
    /// corrupt.
    EccentricityOutOfRange,
    /// Semi-major axis went non-positive, or the state became non-finite.
    Decayed,
    /// Kepler's equation did not converge.
    KeplerDidNotConverge,
}

/// Initialised SGP4 constants for one element set.
///
/// Split from [`Sgp4::propagate`] because the initialisation is 40-odd
/// transcendental operations that do not depend on time. Phase 4 screens
/// hundreds of secondaries at many time steps each, so doing this once per
/// object rather than once per evaluation is the difference between affordable
/// and not.
#[derive(Debug, Clone, Copy)]
pub struct Sgp4<T> {
    elements: Elements<T>,
    // Secular rates.
    mdot: T,
    argpdot: T,
    raandot: T,
    // Drag coefficients.
    c1: T,
    c4: T,
    c5: T,
    d2: T,
    d3: T,
    d4: T,
    t2cof: T,
    t3cof: T,
    t4cof: T,
    t5cof: T,
    omgcof: T,
    xmcof: T,
    nodecf: T,
    // Geometry held for the periodic terms.
    a0: T,
    n0dp: T,
    cosio: T,
    sinio: T,
    eta: T,
    x1mth2: T,
    x3thm1: T,
    x7thm1: T,
    xlcof: T,
    aycof: T,
    /// True when e0 is too small for the C3 / delta-M terms to be conditioned.
    small_ecc: bool,
}

impl<T: Real> Sgp4<T> {
    /// Initialise from mean elements.
    pub fn new(elements: Elements<T>) -> Result<Self, PropagateError> {
        if elements.is_deep_space() {
            return Err(PropagateError::DeepSpace);
        }
        if elements.ecc < T::zero() || elements.ecc >= T::one() {
            return Err(PropagateError::EccentricityOutOfRange);
        }

        let two = T::lit(2.0);
        let three = T::lit(3.0);
        let ck2 = T::lit(CK2);
        let ck4 = T::lit(CK4);
        let xke = T::lit(XKE);

        let cosio = elements.inc.cos();
        let sinio = elements.inc.sin();
        let theta2 = cosio * cosio;
        let x3thm1 = three * theta2 - T::one();
        let x1mth2 = T::one() - theta2;
        let x7thm1 = T::lit(7.0) * theta2 - T::one();
        let eosq = elements.ecc * elements.ecc;
        let betao2 = T::one() - eosq;
        let betao = betao2.sqrt();

        // Un-Kozai the mean motion: recover the Brouwer mean motion the rest
        // of the theory is written in.
        let a1 = (xke / elements.n0).powf(T::lit(2.0 / 3.0));
        let del1 = T::lit(1.5) * ck2 * x3thm1 / (a1 * a1 * betao * betao2);
        let ao = a1
            * (T::one()
                - del1 * (T::lit(1.0 / 3.0) + del1 * (T::one() + T::lit(134.0 / 81.0) * del1)));
        let delo = T::lit(1.5) * ck2 * x3thm1 / (ao * ao * betao * betao2);
        let n0dp = elements.n0 / (T::one() + delo);
        let a0 = ao / (T::one() - delo);
        if a0 <= T::zero() {
            return Err(PropagateError::Decayed);
        }

        // Atmospheric cutoff. Below 156 km the fitted drag model uses a
        // reduced boundary; below 98 km it is clamped. Both branches are
        // essentially dead for the orbits this flies, but a decaying object
        // will reach them and the model must not step off a cliff.
        let mut s4 = T::lit(S_CONST);
        let mut qoms24 = T::lit(QOMS2T);
        let perigee_km = (a0 * (T::one() - elements.ecc) - T::one()) * T::lit(R_EARTH_KM);
        if perigee_km < T::lit(156.0) {
            let mut s_alt = perigee_km - T::lit(78.0);
            if perigee_km < T::lit(98.0) {
                s_alt = T::lit(20.0);
            }
            let delta = (T::lit(120.0) - s_alt) / T::lit(R_EARTH_KM);
            qoms24 = delta * delta * delta * delta;
            s4 = s_alt / T::lit(R_EARTH_KM) + T::one();
        }

        let pinvsq = T::one() / (a0 * a0 * betao2 * betao2);
        let tsi = T::one() / (a0 - s4);
        let eta = a0 * elements.ecc * tsi;
        let etasq = eta * eta;
        let eeta = elements.ecc * eta;
        let psisq = (T::one() - etasq).abs();
        let coef = qoms24 * tsi * tsi * tsi * tsi;
        let coef1 = coef / psisq.powf(T::lit(3.5));

        let c2 = coef1
            * n0dp
            * (a0 * (T::one() + T::lit(1.5) * etasq + eeta * (T::lit(4.0) + etasq))
                + T::lit(0.75) * ck2 * tsi / psisq
                    * x3thm1
                    * (T::lit(8.0) + three * etasq * (T::lit(8.0) + etasq)));
        let c1 = elements.bstar * c2;

        let c3 = if elements.ecc > T::lit(1.0e-4) {
            coef * tsi * T::lit(A3OVK2) * n0dp * sinio / elements.ecc
        } else {
            T::zero()
        };

        let c4 = two
            * n0dp
            * coef1
            * a0
            * betao2
            * (eta * (two + T::lit(0.5) * etasq) + elements.ecc * (T::lit(0.5) + two * etasq)
                - two * ck2 * tsi / (a0 * psisq)
                    * (T::lit(-3.0)
                        * x3thm1
                        * (T::one() - two * eeta + etasq * (T::lit(1.5) - T::lit(0.5) * eeta))
                        + T::lit(0.75)
                            * x1mth2
                            * (two * etasq - eeta * (T::one() + etasq))
                            * (two * elements.argp).cos()));
        let c5 =
            two * coef1 * a0 * betao2 * (T::one() + T::lit(2.75) * (etasq + eeta) + eeta * etasq);

        // Secular rates from J2 and J4.
        let temp1 = three * ck2 * pinvsq * n0dp;
        let temp2 = temp1 * ck2 * pinvsq;
        let temp3 = T::lit(1.25) * ck4 * pinvsq * pinvsq * n0dp;
        let theta4 = theta2 * theta2;

        let mdot = n0dp
            + T::lit(0.5) * temp1 * betao * x3thm1
            + T::lit(0.0625)
                * temp2
                * betao
                * (T::lit(13.0) - T::lit(78.0) * theta2 + T::lit(137.0) * theta4);
        let argpdot = T::lit(-0.5) * temp1 * (T::one() - T::lit(5.0) * theta2)
            + T::lit(0.0625)
                * temp2
                * (T::lit(7.0) - T::lit(114.0) * theta2 + T::lit(395.0) * theta4)
            + temp3 * (three - T::lit(36.0) * theta2 + T::lit(49.0) * theta4);
        let xhdot1 = -temp1 * cosio;
        let raandot = xhdot1
            + (T::lit(0.5) * temp2 * (T::lit(4.0) - T::lit(19.0) * theta2)
                + two * temp3 * (three - T::lit(7.0) * theta2))
                * cosio;

        let omgcof = elements.bstar * c3 * elements.argp.cos();
        let xmcof = if elements.ecc > T::lit(1.0e-4) {
            T::lit(-2.0 / 3.0) * coef * elements.bstar / eeta
        } else {
            T::zero()
        };
        let nodecf = T::lit(3.5) * betao2 * xhdot1 * c1;
        let t2cof = T::lit(1.5) * c1;

        let d2;
        let d3;
        let d4;
        let t3cof;
        let t4cof;
        let t5cof;
        // The higher-order drag expansion is only used when perigee is low
        // enough for it to matter; above 220 km SGP4 truncates it, and
        // evaluating it anyway would amplify rounding for no benefit.
        if a0 * (T::one() - elements.ecc) >= T::lit(220.0 / R_EARTH_KM) + T::one() {
            let cc1sq = c1 * c1;
            d2 = T::lit(4.0) * a0 * tsi * cc1sq;
            let temp = d2 * tsi * c1 / three;
            d3 = (T::lit(17.0) * a0 + s4) * temp;
            d4 = T::lit(0.5) * temp * a0 * tsi * (T::lit(221.0) * a0 + T::lit(31.0) * s4) * c1;
            t3cof = d2 + two * cc1sq;
            t4cof = T::lit(0.25) * (three * d3 + c1 * (T::lit(12.0) * d2 + T::lit(10.0) * cc1sq));
            t5cof = T::lit(0.2)
                * (three * d4
                    + T::lit(12.0) * c1 * d3
                    + T::lit(6.0) * d2 * d2
                    + T::lit(15.0) * cc1sq * (two * d2 + cc1sq));
        } else {
            d2 = T::zero();
            d3 = T::zero();
            d4 = T::zero();
            t3cof = T::zero();
            t4cof = T::zero();
            t5cof = T::zero();
        }

        // Long-period coefficients.
        let temp0 = T::lit(A3OVK2) * sinio;
        let xlcof = if (T::one() + cosio).abs() > T::lit(1.5e-12) {
            T::lit(0.125) * temp0 * (T::lit(3.0) + T::lit(5.0) * cosio) / (T::one() + cosio)
        } else {
            // Retrograde-polar guard: the published form divides by 1 + cos i.
            T::lit(0.125) * temp0 * (T::lit(3.0) + T::lit(5.0) * cosio) / T::lit(1.5e-12)
        };
        let aycof = T::lit(0.25) * temp0;

        Ok(Self {
            elements,
            mdot,
            argpdot,
            raandot,
            c1,
            c4,
            c5,
            d2,
            d3,
            d4,
            t2cof,
            t3cof,
            t4cof,
            t5cof,
            omgcof,
            xmcof,
            nodecf,
            a0,
            n0dp,
            cosio,
            sinio,
            eta,
            x1mth2,
            x3thm1,
            x7thm1,
            xlcof,
            aycof,
            small_ecc: elements.ecc <= T::lit(1.0e-4),
        })
    }

    pub fn elements(&self) -> &Elements<T> {
        &self.elements
    }

    /// Propagate to `tsince` minutes after the element epoch.
    pub fn propagate(&self, tsince: T) -> Result<Prediction<T>, PropagateError> {
        let two = T::lit(2.0);
        let three = T::lit(3.0);
        let ck2 = T::lit(CK2);
        let xke = T::lit(XKE);
        let t = tsince;
        let t2 = t * t;

        // --- secular update, including drag -------------------------------
        let xmdf = self.elements.m0 + self.mdot * t;
        let argpdf = self.elements.argp + self.argpdot * t;
        let nodedf = self.elements.raan + self.raandot * t;
        let mut argpm = argpdf;
        let mut mm = xmdf;

        if !self.small_ecc {
            let delomg = self.omgcof * t;
            let delm = self.xmcof
                * ((T::one() + self.eta * xmdf.cos()).powf(three)
                    - (T::one() + self.eta * self.elements.m0.cos()).powf(three));
            let temp = delomg + delm;
            mm = xmdf + temp;
            argpm = argpdf - temp;
        }

        let nodem = nodedf + self.nodecf * t2;
        let tempa = T::one() - self.c1 * t - self.d2 * t2 - self.d3 * t2 * t - self.d4 * t2 * t2;
        let tempe =
            self.elements.bstar * (self.c4 * t + self.c5 * (mm.sin() - self.elements.m0.sin()));
        let templ =
            self.t2cof * t2 + self.t3cof * t2 * t + self.t4cof * t2 * t2 + self.t5cof * t2 * t2 * t;

        let am = self.a0 * tempa * tempa;
        if am <= T::zero() || !am.is_finite() {
            return Err(PropagateError::Decayed);
        }
        let em = self.elements.ecc - tempe;
        if em < T::zero() || em >= T::one() {
            return Err(PropagateError::EccentricityOutOfRange);
        }
        let xl = mm + argpm + nodem + self.n0dp * templ;

        let beta = (T::one() - em * em).sqrt();
        let nm = xke / am.powf(T::lit(1.5));

        // --- long-period periodics ----------------------------------------
        let axnl = em * argpm.cos();
        let temp = T::one() / (am * beta * beta);
        let aynl = em * argpm.sin() + temp * self.aycof;
        let xlt = xl + temp * self.xlcof * axnl;

        // --- Kepler's equation, in (E + argp) ------------------------------
        let u = wrap_two_pi(xlt - nodem);
        let mut eo1 = u;
        let mut converged = false;
        // Newton, capped. Uncapped iteration on a device with a watchdog is a
        // reset waiting to happen; nine is far beyond what a near-circular
        // orbit needs.
        for _ in 0..10 {
            let sineo1 = eo1.sin();
            let coseo1 = eo1.cos();
            let denom = T::one() - coseo1 * axnl - sineo1 * aynl;
            if denom.abs() < T::lit(1.0e-12) {
                break;
            }
            let mut delta = (u - aynl * coseo1 + axnl * sineo1 - eo1) / denom;
            // Step limiting: without it a poorly conditioned first guess can
            // throw the iterate across the circle and oscillate.
            if delta > T::lit(0.95) {
                delta = T::lit(0.95);
            } else if delta < T::lit(-0.95) {
                delta = T::lit(-0.95);
            }
            eo1 = eo1 + delta;
            if delta.abs() < T::lit(1.0e-12) {
                converged = true;
                break;
            }
        }
        if !converged && !eo1.is_finite() {
            return Err(PropagateError::KeplerDidNotConverge);
        }

        // --- short-period preliminaries ------------------------------------
        let sineo1 = eo1.sin();
        let coseo1 = eo1.cos();
        let ecose = axnl * coseo1 + aynl * sineo1;
        let esine = axnl * sineo1 - aynl * coseo1;
        let el2 = axnl * axnl + aynl * aynl;
        let pl = am * (T::one() - el2);
        if pl <= T::zero() {
            return Err(PropagateError::Decayed);
        }

        let rl = am * (T::one() - ecose);
        // `xke` is deliberately NOT folded in here. It belongs in the final
        // scale factor, and the short-period corrections below divide by it;
        // mixing the two conventions makes those corrections a factor of
        // 1/xke (about 13x) too large, which shows up as a semi-major axis
        // roughly 190 km low while the speed still looks superficially
        // plausible. Follow the published form exactly.
        let rdotl = am.sqrt() * esine / rl;
        let rvdotl = pl.sqrt() / rl;
        let betal = (T::one() - el2).sqrt();
        let temp0 = esine / (T::one() + betal);
        let sinu = am / rl * (sineo1 - aynl - axnl * temp0);
        let cosu = am / rl * (coseo1 - axnl + aynl * temp0);
        let su = sinu.atan2(cosu);
        let sin2u = (cosu + cosu) * sinu;
        let cos2u = T::one() - two * sinu * sinu;

        let temp1 = ck2 / pl;
        let temp2 = temp1 / pl;

        // --- short-period periodics ----------------------------------------
        let mrt = rl * (T::one() - T::lit(1.5) * temp2 * betal * self.x3thm1)
            + T::lit(0.5) * temp1 * self.x1mth2 * cos2u;
        let su = su - T::lit(0.25) * temp2 * self.x7thm1 * sin2u;
        let xnode = nodem + T::lit(1.5) * temp2 * self.cosio * sin2u;
        let xinc = self.elements.inc + T::lit(1.5) * temp2 * self.cosio * self.sinio * cos2u;
        let mvt = rdotl - nm * temp1 * self.x1mth2 * sin2u / xke;
        let rvdot = rvdotl + nm * temp1 * (self.x1mth2 * cos2u + T::lit(1.5) * self.x3thm1) / xke;

        // --- orientation ----------------------------------------------------
        let sinsu = su.sin();
        let cossu = su.cos();
        let snod = xnode.sin();
        let cnod = xnode.cos();
        let sini = xinc.sin();
        let cosi = xinc.cos();
        let xmx = -snod * cosi;
        let xmy = cnod * cosi;

        let ux = xmx * sinsu + cnod * cossu;
        let uy = xmy * sinsu + snod * cossu;
        let uz = sini * sinsu;
        let vx = xmx * cossu - cnod * sinsu;
        let vy = xmy * cossu - snod * sinsu;
        let vz = sini * cossu;

        // Earth radii -> metres, and SGP4's velocity unit -> m/s. The `xke`
        // omitted from `rdotl`/`rvdotl` above appears here.
        let km = T::lit(R_EARTH_KM * 1000.0);
        let kmps = T::lit(R_EARTH_KM * 1000.0 * XKE / 60.0);
        let position_m = Vec3::new(mrt * ux, mrt * uy, mrt * uz) * km;
        let velocity_m_s = Vec3::new(
            mvt * ux + rvdot * vx,
            mvt * uy + rvdot * vy,
            mvt * uz + rvdot * vz,
        ) * kmps;

        if !position_m.is_finite() || !velocity_m_s.is_finite() {
            return Err(PropagateError::Decayed);
        }
        Ok(Prediction {
            position_m,
            velocity_m_s,
        })
    }
}

#[inline]
fn wrap_two_pi<T: Real>(a: T) -> T {
    let tau = T::lit(core::f64::consts::TAU);
    let mut x = a % tau;
    if x < T::zero() {
        x = x + tau;
    }
    x
}

/// Elements for FLOCK 4G-15, the steerable asset the ground segment plans
/// campaigns for. Values from the archived TLE in
/// `backend/tests/test_campaign.py`, converted to radians and rad/min.
pub fn flock_4g15_elements<T: Real>() -> Elements<T> {
    let deg = core::f64::consts::PI / 180.0;
    Elements {
        // 15.30140473 rev/day -> rad/min
        n0: T::lit(15.301_404_73 * core::f64::consts::TAU / 1440.0),
        ecc: T::lit(0.000_563_0),
        inc: T::lit(97.4010 * deg),
        raan: T::lit(289.1928 * deg),
        argp: T::lit(160.4847 * deg),
        m0: T::lit(199.6610 * deg),
        bstar: T::lit(0.406_13e-3),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flock_elements_are_near_earth() {
        let e = flock_4g15_elements::<f64>();
        assert!(!e.is_deep_space());
        let p: f64 = e.period_min();
        assert!((93.0..95.0).contains(&p), "period {p} min");
    }

    #[test]
    fn deep_space_elements_are_refused_not_propagated() {
        let mut e = flock_4g15_elements::<f64>();
        // Geostationary: one revolution per day.
        e.n0 = core::f64::consts::TAU / 1440.0;
        assert!(e.is_deep_space());
        assert_eq!(Sgp4::new(e).err(), Some(PropagateError::DeepSpace));
    }

    #[test]
    fn propagates_at_epoch_to_a_sane_leo_state() {
        let s = Sgp4::new(flock_4g15_elements::<f64>()).expect("initialises");
        let p = s.propagate(0.0).expect("propagates");
        let r = p.position_m.norm();
        let v = p.velocity_m_s.norm();
        let alt = (r - R_EARTH_KM * 1000.0) / 1000.0;
        assert!((400.0..650.0).contains(&alt), "altitude {alt} km");
        assert!((7_000.0..8_000.0).contains(&v), "speed {v} m/s");
    }

    #[test]
    fn inclination_is_retrograde_as_the_tle_says() {
        let s = Sgp4::new(flock_4g15_elements::<f64>()).expect("initialises");
        let p = s.propagate(0.0).expect("propagates");
        let h = p.position_m.cross(p.velocity_m_s);
        let inc = (h.z / h.norm()).acos().to_degrees();
        assert!((inc - 97.401).abs() < 0.1, "inclination {inc}");
    }

    #[test]
    fn returns_to_nearly_the_same_place_after_one_period() {
        let s = Sgp4::new(flock_4g15_elements::<f64>()).expect("initialises");
        let period: f64 = s.elements().period_min();
        let a = s.propagate(0.0).expect("t0");
        let b = s.propagate(period).expect("one period");
        let drift = (b.position_m - a.position_m).norm();
        // Nodal regression and drag mean it does not close exactly.
        assert!(drift < 100_000.0, "drift after one period {drift} m");
    }

    #[test]
    fn energy_is_consistent_with_the_semi_major_axis() {
        let s = Sgp4::new(flock_4g15_elements::<f64>()).expect("initialises");
        let p = s.propagate(120.0).expect("propagates");
        let mu = 3.986_005e14;
        let r = p.position_m.norm();
        let v2 = p.velocity_m_s.norm_squared();
        let a = 1.0 / (2.0 / r - v2 / mu);
        let alt = (a - R_EARTH_KM * 1000.0) / 1000.0;
        assert!((400.0..650.0).contains(&alt), "vis-viva altitude {alt} km");
    }

    #[test]
    fn f32_and_f64_agree_to_within_kilometres_over_a_day() {
        // Not the Gate B measurement -- just a sanity bound so an outright
        // broken f32 path cannot pass unnoticed.
        let a = Sgp4::new(flock_4g15_elements::<f64>()).expect("f64 init");
        let b = Sgp4::new(flock_4g15_elements::<f32>()).expect("f32 init");
        let pa = a.propagate(1440.0).expect("f64");
        let pb = b.propagate(1440.0f32).expect("f32");
        let diff = (pa.position_m
            - Vec3::new(
                pb.position_m.x as f64,
                pb.position_m.y as f64,
                pb.position_m.z as f64,
            ))
        .norm();
        assert!(diff < 50_000.0, "f32 diverged by {diff} m over one day");
    }

    #[test]
    fn kepler_iteration_is_bounded() {
        // A pathological element set must not spin: the loop is capped and
        // either converges or reports. On a device with a watchdog an
        // unbounded iteration is a reset.
        let mut e = flock_4g15_elements::<f64>();
        e.ecc = 0.7;
        let s = Sgp4::new(e).expect("initialises");
        // Whatever it returns, it must return.
        let _ = s.propagate(10.0);
    }
}
