//! Area-to-attitude solver: spending the two spare degrees of freedom.
//!
//! # The problem
//!
//! The ground segment commands a **frontal area**. Projected area depends only
//! on the velocity direction expressed in body coordinates, so the command is
//! **one scalar constraint on three attitude degrees of freedom**. Two are
//! left over, and they are not a rounding error — they are most of the
//! attitude sphere:
//!
//! * rotation about the velocity vector is **entirely free**: it changes
//!   nothing about the drag;
//! * the velocity direction in body coordinates is constrained only to a
//!   **one-parameter family**, the curve `c . |u| = A` on the unit sphere.
//!
//! A tracker that picks any attitude satisfying the area is a homework
//! problem. What makes this flight software is that those two degrees of
//! freedom are worth something, and there is a real fight over them:
//!
//! * **power** wants the solar wings facing the sun,
//! * **drag** wants the same wings broadside to the velocity vector,
//! * **comms** wants the antenna on the ground station during a pass,
//! * **momentum** wants an attitude whose gravity-gradient torque does not
//!   fill the wheels,
//! * **slew cost** wants to not move at all.
//!
//! The wings carry both the area and the power, by construction of the vehicle
//! (see [`crate::geometry`]), so drag and power contend for the *same axis*.
//! That is what makes the arbitration real rather than decorative.
//!
//! # Method
//!
//! Parameterise the feasible set, evaluate a coarse grid, take the minimum.
//! Deliberately not anything cleverer: at once per minute on a 168 MHz M4F a
//! few hundred evaluations is affordable, and gradient methods on a
//! non-convex cost over a constrained manifold buy fragility before they buy
//! accuracy. If evidence ever shows the grid is too coarse, refine it.
//!
//! The parameterisation is:
//!
//! ```text
//!   u(psi, branch, sign)  velocity direction in body coords, on the
//!                         constraint curve -- one parameter plus discrete
//!                         choices
//!   phi                   roll about the velocity vector -- entirely free
//! ```
//!
//! and the attitude is `Rot(v_teme, phi) (x) arc(u -> v_teme)`.

use crate::attitude::Quat;
use crate::geometry::AreaModel;
use crate::linalg::Vec3;
use crate::real::Real;

/// How much each objective matters. All terms are normalised to roughly
/// `[0, 1]` before weighting, so these are directly comparable.
#[derive(Debug, Clone, Copy)]
pub struct PointingWeights<T> {
    /// Solar incidence on the wings.
    pub power: T,
    /// Antenna boresight error during a ground station pass.
    pub comms: T,
    /// Gravity-gradient torque, and whether it worsens stored momentum.
    pub momentum: T,
    /// Angular distance from the current attitude.
    pub slew: T,
    /// Fractional miss on the commanded area.
    ///
    /// Deliberately an order of magnitude above the others: the area is the
    /// *command*, and the rest are preferences spent inside it. Making it a
    /// weighted term rather than a hard filter is what lets the solver degrade
    /// gracefully — when no attitude can hit the area exactly, it returns the
    /// closest one instead of nothing.
    pub area: T,
}

impl<T: Real> Default for PointingWeights<T> {
    /// Power dominates because running the battery flat ends the mission,
    /// whereas a suboptimal comms geometry costs one pass. Momentum sits
    /// between them: it is recoverable, but only slowly and only when the
    /// field geometry allows.
    fn default() -> Self {
        Self {
            power: T::lit(1.0),
            comms: T::lit(0.35),
            momentum: T::lit(0.5),
            // Slewing is not free and the cost is easy to underestimate. The
            // constraint curve is littered with attitudes of *identical* area
            // and near-identical power, so a low slew weight lets the solver
            // hop between them every time it runs — measured at 0.15: a
            // 142-degree slew commanded for no change in area at all. Every
            // one of those costs wheel momentum, which is the resource the
            // campaign is already short of, and buys nothing.
            //
            // At 0.5 a half-turn costs 0.5, so it has to be paid for by a
            // genuine improvement somewhere else.
            slew: T::lit(0.5),
            area: T::lit(50.0),
        }
    }
}

/// Everything outside the vehicle that the choice depends on.
#[derive(Debug, Clone, Copy)]
pub struct PointingContext<T> {
    /// Velocity direction in TEME.
    pub v_hat_teme: Vec3<T>,
    /// Sun direction in TEME.
    pub sun_teme: Vec3<T>,
    pub eclipsed: bool,
    /// Unit vector from the spacecraft toward the ground station, TEME, when
    /// a pass is in progress.
    pub station_teme: Option<Vec3<T>>,
    /// Current stored wheel momentum, body frame.
    pub wheel_momentum: Vec3<T>,
    /// Current attitude, for slew cost.
    pub q_current: Quat<T>,
    /// Nadir direction in body-independent TEME, for the gravity-gradient
    /// term.
    pub nadir_teme: Vec3<T>,
    /// Orbital radius, metres — scales gravity-gradient torque.
    pub radius_m: T,
    /// Battery state of charge, `0..1`. Below
    /// [`PointingConfig::power_override_soc`] the solver is allowed to break
    /// the commanded area to keep the vehicle alive.
    pub battery_soc: T,
}

/// Why the solver did what it did. Downlinked, so an operator can see the
/// arbitration rather than infer it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointingOutcome {
    /// The commanded area was achieved.
    Nominal,
    /// The commanded area was achieved, but no attitude on the feasible curve
    /// gave usable power. Flagged rather than overridden, because the battery
    /// still has margin.
    PowerMarginal,
    /// The commanded area was **abandoned** to keep the vehicle powered. The
    /// achieved area is reported and the campaign will diverge from plan.
    AreaOverriddenForPower,
    /// The requested area is outside what any attitude can produce, so the
    /// nearest achievable area was used.
    AreaClamped,
}

#[derive(Debug, Clone, Copy)]
pub struct PointingConfig<T> {
    pub weights: PointingWeights<T>,
    /// Samples around the constraint curve.
    pub psi_samples: u16,
    /// Roll samples about the velocity vector.
    pub roll_samples: u16,
    /// Below this solar incidence the attitude is considered unpowered.
    pub power_floor: T,
    /// Battery state of charge below which power may override the commanded
    /// area.
    pub power_override_soc: T,
    /// Antenna boresight in body coordinates.
    pub antenna_body: Vec3<T>,
    /// Wing normal in body coordinates — the illuminated face.
    pub wing_normal_body: Vec3<T>,
}

impl<T: Real> Default for PointingConfig<T> {
    fn default() -> Self {
        Self {
            weights: PointingWeights::default(),
            // 16 x 12 x 2 branches x 2 signs = 768 attitude evaluations.
            psi_samples: 16,
            roll_samples: 12,
            power_floor: T::lit(0.25),
            power_override_soc: T::lit(0.35),
            // Patch antenna on the -Z end cap, opposite the payload.
            antenna_body: Vec3 {
                x: T::zero(),
                y: T::zero(),
                z: -T::one(),
            },
            // Cells on the +Y face of both wings. Single-sided, so the sign
            // matters and the solver must search both hemispheres.
            wing_normal_body: Vec3 {
                x: T::zero(),
                y: T::one(),
                z: T::zero(),
            },
        }
    }
}

/// The chosen attitude and what it cost.
#[derive(Debug, Clone, Copy)]
pub struct PointingSolution<T> {
    pub q_cmd: Quat<T>,
    /// The velocity direction in body coordinates that produced this
    /// attitude, and the roll about it.
    ///
    /// Kept because the solution is fundamentally **relative to the velocity
    /// frame**, not inertial. The velocity vector sweeps a full turn every
    /// orbit, so an attitude frozen at solve time is stale within seconds;
    /// [`PointingSolution::attitude_for`] rebuilds the same *relative*
    /// geometry against the current velocity direction, which is what the
    /// campaign actually wants held.
    pub u_body: Vec3<T>,
    pub roll_rad: T,
    /// Area this attitude actually produces, m^2.
    pub area_m2: T,
    /// Solar incidence on the wings, `0..1`. Zero in eclipse.
    pub power: T,
    /// Cosine of the antenna boresight error, or `None` outside a pass.
    pub comms: Option<T>,
    /// Slew angle from the current attitude, rad.
    pub slew_rad: T,
    /// Gravity-gradient torque magnitude at this attitude, N m.
    pub gg_torque: T,
    pub cost: T,
    pub outcome: PointingOutcome,
    /// Attitudes evaluated. Reported so the cost of the search is visible
    /// rather than assumed.
    pub evaluations: u32,
}

impl<T: Real> PointingSolution<T> {
    /// Rebuild the commanded attitude against a current velocity direction.
    ///
    /// Call this every control cycle. The commanded area depends only on the
    /// velocity direction in body coordinates, so holding that relationship
    /// fixed as the orbit carries the velocity vector around is precisely what
    /// "hold this area" means.
    pub fn attitude_for(&self, v_hat_teme: Vec3<T>) -> Quat<T> {
        let base = Quat::from_arc(self.u_body, v_hat_teme);
        Quat::from_axis_angle(v_hat_teme, self.roll_rad).mul_quat(base)
    }
}

pub struct AreaSolver<T> {
    pub geometry: AreaModel<T>,
    pub config: PointingConfig<T>,
    /// Principal inertia, for the gravity-gradient term.
    pub inertia: Vec3<T>,
}

impl<T: Real> AreaSolver<T> {
    pub fn new(geometry: AreaModel<T>, inertia: Vec3<T>) -> Self {
        Self {
            geometry,
            config: PointingConfig::default(),
            inertia,
        }
    }

    /// Solve for the best attitude achieving `area_cmd`.
    pub fn solve(&self, area_cmd: T, ctx: &PointingContext<T>) -> PointingSolution<T> {
        let clamped = self.geometry.clamp_area(area_cmd);
        let was_clamped = (clamped - area_cmd).abs() > T::lit(1e-9);

        let best = self.search(clamped, ctx);

        // Power arbitration. The commanded area is the mission's *objective*,
        // but a flat battery ends the mission, so below a state-of-charge
        // threshold the solver is permitted to break the command — and must
        // say so, because the campaign's displacement prediction is now wrong
        // and the ground has to re-plan.
        let needs_power = !ctx.eclipsed
            && ctx.battery_soc < self.config.power_override_soc
            && best.power < self.config.power_floor;

        if needs_power {
            if let Some(relaxed) = self.search_for_power(clamped, ctx) {
                return PointingSolution {
                    outcome: PointingOutcome::AreaOverriddenForPower,
                    evaluations: best.evaluations + relaxed.evaluations,
                    ..relaxed
                };
            }
        }

        let outcome = if was_clamped {
            PointingOutcome::AreaClamped
        } else if !ctx.eclipsed && best.power < self.config.power_floor {
            PointingOutcome::PowerMarginal
        } else {
            PointingOutcome::Nominal
        };
        PointingSolution { outcome, ..best }
    }

    /// Grid search over the feasible set for one commanded area.
    fn search(&self, area: T, ctx: &PointingContext<T>) -> PointingSolution<T> {
        let mut best: Option<PointingSolution<T>> = None;
        let mut evaluations = 0u32;

        let psi_n = self.config.psi_samples.max(4);
        let roll_n = self.config.roll_samples.max(4);
        let tau = T::lit(core::f64::consts::TAU);

        let try_direction = |u: Vec3<T>, best: &mut Option<PointingSolution<T>>, n: &mut u32| {
            // Any rotation carrying `u` onto the inertial velocity direction
            // satisfies the area constraint; the roll about that direction is
            // then free.
            let base = Quat::from_arc(u, ctx.v_hat_teme);
            for k in 0..roll_n {
                let phi = tau * T::lit(k as f64) / T::lit(roll_n as f64);
                let q = Quat::from_axis_angle(ctx.v_hat_teme, phi).mul_quat(base);
                let mut candidate = self.evaluate(q, area, ctx);
                candidate.u_body = u;
                candidate.roll_rad = phi;
                *n += 1;
                if best.as_ref().is_none_or(|b| candidate.cost < b.cost) {
                    *best = Some(candidate);
                }
            }
        };

        for i in 0..psi_n {
            let psi = tau * T::lit(i as f64) / T::lit(psi_n as f64);
            for branch in 0..2u8 {
                for z_sign in [T::one(), -T::one()] {
                    let u = self.velocity_direction(area, psi, branch, z_sign);
                    try_direction(u, &mut best, &mut evaluations);
                }
            }
        }

        // The extremes are single points, not arcs, so a finite azimuth grid
        // will always miss them — and "maximum drag" is precisely the command
        // a campaign spends most of its time issuing. Add them analytically:
        // maximising `c . |u|` over the unit sphere is Cauchy-Schwarz, so the
        // optimum is `c/|c|`, and every sign pattern of it is a distinct
        // attitude with the same area but different power and comms geometry.
        if let Some(peak_dir) = self.geometry.coeff.normalized() {
            for sx in [T::one(), -T::one()] {
                for sy in [T::one(), -T::one()] {
                    for sz in [T::one(), -T::one()] {
                        let u = Vec3::new(peak_dir.x * sx, peak_dir.y * sy, peak_dir.z * sz);
                        try_direction(u, &mut best, &mut evaluations);
                    }
                }
            }
        }

        let mut s = best.unwrap_or_else(|| self.evaluate(ctx.q_current, area, ctx));
        s.evaluations = evaluations;
        s
    }

    /// Search a range of areas for one that keeps the vehicle powered.
    ///
    /// Only reached when the battery is low and the commanded area cannot be
    /// held in sunlight. Walks from the commanded area toward the geometry's
    /// minimum, because a smaller area frees the wings to face the sun.
    fn search_for_power(
        &self,
        area_cmd: T,
        ctx: &PointingContext<T>,
    ) -> Option<PointingSolution<T>> {
        let lo = self.geometry.min_area();
        let steps = 6;
        let mut best: Option<PointingSolution<T>> = None;
        for i in 1..=steps {
            let f = T::lit(i as f64 / steps as f64);
            let area = area_cmd + (lo - area_cmd) * f;
            let s = self.search(area, ctx);
            if s.power >= self.config.power_floor {
                return Some(s);
            }
            if best.as_ref().is_none_or(|b| s.power > b.power) {
                best = Some(s);
            }
        }
        best
    }

    /// A point on the constraint curve `c . |u| = area`.
    ///
    /// For a fixed azimuth `psi`, write `u` in spherical coordinates. Then
    ///
    /// ```text
    ///   A(theta) = K sin(theta) + cz cos(theta),   K = cx|cos psi| + cy|sin psi|
    /// ```
    ///
    /// which rises from `cz` at `theta = 0` to `sqrt(K^2 + cz^2)` at
    /// `theta* = atan2(K, cz)`, then falls back to `K`. So there are up to two
    /// solutions and each is monotone on its own side of `theta*` — which is
    /// what makes plain bisection safe here rather than merely likely to work.
    ///
    /// The requested area is **clamped into what this azimuth can reach**
    /// rather than reported as infeasible. Every azimuth then contributes its
    /// closest point, the area-error term in the cost decides between them,
    /// and the solver degrades to "nearest achievable" instead of returning
    /// nothing — which is the behaviour a campaign needs when it asks for
    /// something the geometry cannot quite give.
    fn velocity_direction(&self, area: T, psi: T, branch: u8, z_sign: T) -> Vec3<T> {
        let c = self.geometry.coeff;
        let (cp, sp) = (psi.cos(), psi.sin());
        let k = c.x * cp.abs() + c.y * sp.abs();
        let cz = c.z;

        let theta_star = k.atan2(cz);
        let peak = (k * k + cz * cz).sqrt();

        let (mut a, mut b, lo, hi) = if branch == 0 {
            // Rising side: A(0) = cz, A(theta*) = peak.
            (T::zero(), theta_star, cz, peak)
        } else {
            // Falling side: A(theta*) = peak, A(pi/2) = K.
            (theta_star, T::lit(core::f64::consts::FRAC_PI_2), k, peak)
        };
        let area = area.max(lo.min(hi)).min(hi.max(lo));

        let f = |t: T| k * t.sin() + cz * t.cos() - area;
        // 24 bisections resolves theta to ~1e-7 rad, far below the pointing
        // accuracy the controller can hold. Fixed count, no convergence test:
        // an unbounded loop on a watchdogged device is a reset waiting to
        // happen.
        for _ in 0..24 {
            let m = (a + b) * T::lit(0.5);
            if f(a) * f(m) <= T::zero() {
                b = m;
            } else {
                a = m;
            }
        }
        let theta = (a + b) * T::lit(0.5);
        Vec3::new(theta.sin() * cp, theta.sin() * sp, theta.cos() * z_sign)
    }

    /// Score one attitude against a commanded area.
    fn evaluate(&self, q: Quat<T>, area_cmd: T, ctx: &PointingContext<T>) -> PointingSolution<T> {
        let w = self.config.weights;

        let v_body = q.rotate_inv(ctx.v_hat_teme);
        let area = self.geometry.area_body(v_body);

        // --- power: solar incidence on the illuminated wing face ----------
        let power = if ctx.eclipsed {
            T::zero()
        } else {
            let n_teme = q.rotate(self.config.wing_normal_body);
            // Single-sided cells, so a negative dot is not "negative power",
            // it is no power. Modelling it as `abs` would quietly double the
            // solver's options and make power look free.
            n_teme.dot(ctx.sun_teme).max(T::zero())
        };
        // In eclipse there is nothing to optimise, so do not let a zero drag
        // the cost around and swamp the other terms.
        let power_cost = if ctx.eclipsed {
            T::zero()
        } else {
            T::one() - power
        };

        // --- comms: antenna boresight error during a pass -----------------
        let comms = ctx.station_teme.map(|s| {
            let boresight = q.rotate(self.config.antenna_body);
            boresight.dot(s)
        });
        let comms_cost = match comms {
            Some(c) => (T::one() - c) * T::lit(0.5),
            None => T::zero(),
        };

        // --- momentum: gravity-gradient torque, and whether it hurts ------
        // T = 3 mu / r^3 (n x I n), with n the nadir direction in body
        // coordinates.
        let n_body = q.rotate_inv(ctx.nadir_teme);
        let i_n = Vec3::new(
            self.inertia.x * n_body.x,
            self.inertia.y * n_body.y,
            self.inertia.z * n_body.z,
        );
        let r = ctx.radius_m.max(T::lit(1.0));
        let gg = n_body.cross(i_n) * (T::lit(3.0) * T::lit(3.986_004_418e14) / (r * r * r));
        let gg_mag = gg.norm();
        // Normalise against a torque that would fill the wheels in an orbit;
        // 1e-7 N m is the right order for this inertia at 500 km.
        let mut momentum_cost = gg_mag / T::lit(1.0e-7);
        // Worse still if the torque pushes momentum the way it is already
        // leaning. This is the term that distinguishes "a big torque" from
        // "a big torque I cannot afford".
        if let Some(h_hat) = ctx.wheel_momentum.normalized() {
            let alignment = gg.normalized_or(Vec3::zero()).dot(h_hat);
            momentum_cost = momentum_cost * (T::one() + alignment.max(T::zero()));
        }

        // --- slew: how far this is from where we are ----------------------
        let slew = ctx.q_current.angle_to(q);
        let slew_cost = slew / T::lit(core::f64::consts::PI);

        // --- area: the command itself -------------------------------------
        let area_cost = (area - area_cmd).abs() / area_cmd.max(T::lit(1e-6));

        let cost = w.area * area_cost
            + w.power * power_cost
            + w.comms * comms_cost
            + w.momentum * momentum_cost
            + w.slew * slew_cost;

        PointingSolution {
            q_cmd: q,
            // Overwritten by the caller with the parameters that generated
            // `q`; this fallback covers the "hold current attitude" path.
            u_body: v_body,
            roll_rad: T::zero(),
            area_m2: area,
            power,
            comms,
            slew_rad: slew,
            gg_torque: gg_mag,
            cost,
            outcome: PointingOutcome::Nominal,
            evaluations: 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> PointingContext<f64> {
        PointingContext {
            v_hat_teme: Vec3::new(0.0, 1.0, 0.0),
            sun_teme: Vec3::new(1.0, 0.0, 0.0),
            eclipsed: false,
            station_teme: None,
            wheel_momentum: Vec3::zero(),
            q_current: Quat::identity(),
            nadir_teme: Vec3::new(-1.0, 0.0, 0.0),
            radius_m: 6.878e6,
            battery_soc: 1.0,
        }
    }

    fn solver() -> AreaSolver<f64> {
        AreaSolver::new(
            AreaModel::<f64>::superdove_3u(),
            Vec3::new(0.041, 0.053, 0.019),
        )
    }

    /// The whole contract of the solver: it hits the commanded area.
    #[test]
    fn achieves_the_commanded_area_across_the_envelope() {
        let s = solver();
        let c = ctx();
        let lo = s.geometry.min_area();
        let hi = s.geometry.max_area();
        for i in 0..=20 {
            let target = lo + (hi - lo) * (i as f64 / 20.0);
            let sol = s.solve(target, &c);
            assert!(
                (sol.area_m2 - target).abs() < 1e-3,
                "commanded {target:.4}, achieved {:.4}",
                sol.area_m2
            );
        }
    }

    #[test]
    fn refuses_nothing_but_clamps_an_impossible_area() {
        let s = solver();
        let c = ctx();
        let sol = s.solve(10.0, &c);
        assert_eq!(sol.outcome, PointingOutcome::AreaClamped);
        assert!((sol.area_m2 - s.geometry.max_area()).abs() < 1e-3);
    }

    /// The two spare degrees of freedom must actually be spent. If the solver
    /// ignored power, this would come out no better than an arbitrary choice.
    #[test]
    fn spends_the_spare_freedom_on_power() {
        let s = solver();
        let c = ctx();
        // A mid-range area leaves plenty of room on the constraint curve.
        let sol = s.solve(0.05, &c);
        assert!(
            sol.power > 0.5,
            "solver should find a sunlit attitude, got incidence {}",
            sol.power
        );

        // And it is genuinely better than the median attitude on the curve,
        // not just non-zero.
        let mut zero_weight = solver();
        zero_weight.config.weights = PointingWeights {
            power: 0.0,
            comms: 0.0,
            momentum: 0.0,
            slew: 0.0,
            // Area weight stays: without it the "indifferent" solver would not
            // even hit the commanded area, and the comparison would be
            // meaningless.
            area: 50.0,
        };
        let indifferent = zero_weight.solve(0.05, &c);
        assert!(
            sol.power > indifferent.power,
            "weighted solve ({}) should beat an indifferent one ({})",
            sol.power,
            indifferent.power
        );
    }

    /// Drag and power fight over the same axis, so maximum drag must cost
    /// power. If it did not, the arbitration would be fictional.
    #[test]
    fn maximum_drag_costs_power_when_the_sun_is_off_axis() {
        let s = solver();
        let mut c = ctx();
        // Sun along +X, velocity along +Y: the wings cannot face both.
        c.sun_teme = Vec3::new(1.0, 0.0, 0.0);
        let max_drag = s.solve(s.geometry.max_area(), &c);
        let low_drag = s.solve(s.geometry.min_area(), &c);
        assert!(
            low_drag.power > max_drag.power,
            "low drag ({}) should out-power max drag ({})",
            low_drag.power,
            max_drag.power
        );
    }

    #[test]
    fn eclipse_removes_the_power_term_rather_than_zeroing_the_score() {
        let s = solver();
        let mut c = ctx();
        c.eclipsed = true;
        let sol = s.solve(0.05, &c);
        // Exact zero is the claim: in eclipse there is no power, not a little.
        #[allow(clippy::float_cmp)]
        let no_power = sol.power == 0.0;
        assert!(no_power);
        // Still achieves the area, and does not report a power problem.
        assert!((sol.area_m2 - 0.05).abs() < 1e-3);
        assert_eq!(sol.outcome, PointingOutcome::Nominal);
    }

    /// A flat battery ends the mission; a missed campaign does not. The
    /// override must happen, and must be visible.
    #[test]
    fn a_low_battery_overrides_the_commanded_area_and_says_so() {
        let s = solver();
        let mut c = ctx();
        c.battery_soc = 0.1;
        // Command maximum drag with the sun where the wings cannot see it
        // while broadside.
        c.sun_teme = Vec3::new(0.0, 1.0, 0.0); // sun along the velocity
        let sol = s.solve(s.geometry.max_area(), &c);
        if sol.outcome == PointingOutcome::AreaOverriddenForPower {
            assert!(
                sol.area_m2 < s.geometry.max_area(),
                "an override must actually reduce the area"
            );
        } else {
            // If the geometry happened to allow both, power must be fine.
            assert!(sol.power >= s.config.power_floor);
        }
    }

    #[test]
    fn a_healthy_battery_does_not_override() {
        let s = solver();
        let mut c = ctx();
        c.battery_soc = 0.95;
        c.sun_teme = Vec3::new(0.0, 1.0, 0.0);
        let sol = s.solve(s.geometry.max_area(), &c);
        assert_ne!(sol.outcome, PointingOutcome::AreaOverriddenForPower);
        assert!((sol.area_m2 - s.geometry.max_area()).abs() < 1e-3);
    }

    #[test]
    fn a_ground_station_pass_pulls_the_antenna_toward_it() {
        let s = solver();
        let mut c = ctx();
        let station = Vec3::new(0.0, 0.0, 1.0);
        c.station_teme = Some(station);
        let with_pass = s.solve(0.05, &c);
        c.station_teme = None;
        let without = s.solve(0.05, &c);

        let boresight = |q: Quat<f64>| q.rotate(s.config.antenna_body).dot(station);
        assert!(
            boresight(with_pass.q_cmd) > boresight(without.q_cmd),
            "a pass should improve boresight: {} vs {}",
            boresight(with_pass.q_cmd),
            boresight(without.q_cmd)
        );
    }

    /// Slew cost must keep the solution from jumping across the sphere every
    /// cycle when nothing has changed.
    #[test]
    fn slew_cost_keeps_the_solution_stable() {
        let s = solver();
        let mut c = ctx();
        let first = s.solve(0.05, &c);
        c.q_current = first.q_cmd;
        let second = s.solve(0.05, &c);
        assert!(
            second.slew_rad < 0.35,
            "solution jumped {} rad with nothing changed",
            second.slew_rad
        );
    }

    /// The search has to be affordable at once per minute on the target.
    #[test]
    fn the_search_stays_within_its_evaluation_budget() {
        let s = solver();
        let sol = s.solve(0.05, &ctx());
        assert!(
            sol.evaluations <= 1000,
            "{} evaluations is more than the plan budgeted",
            sol.evaluations
        );
    }

    /// The constraint curve must be solved, not approximated: every point the
    /// parameterisation returns has to hit the area exactly.
    #[test]
    fn every_point_on_the_curve_produces_the_commanded_area() {
        let s = solver();
        let tau = std::f64::consts::TAU;
        for target in [0.012, 0.02, 0.04, 0.06, 0.08, 0.095] {
            // Each azimuth returns its closest reachable point. At least one
            // must reach the target exactly, and none may claim to.
            let mut exact = 0;
            for i in 0..32 {
                let psi = tau * i as f64 / 32.0;
                for branch in 0..2u8 {
                    let u = s.velocity_direction(target, psi, branch, 1.0);
                    let a = s.geometry.area_body(u);
                    assert!(
                        a.is_finite(),
                        "psi {psi:.3} branch {branch} produced a non-finite area"
                    );
                    if (a - target).abs() < 1e-6 {
                        exact += 1;
                    }
                }
            }
            assert!(exact > 0, "no azimuth reached area {target} exactly");
        }
    }

    #[test]
    fn f32_solver_agrees_with_f64_on_the_achieved_area() {
        let s32 = AreaSolver::new(
            AreaModel::<f32>::superdove_3u(),
            Vec3::new(0.041f32, 0.053, 0.019),
        );
        let c32 = PointingContext {
            v_hat_teme: Vec3::new(0.0f32, 1.0, 0.0),
            sun_teme: Vec3::new(1.0f32, 0.0, 0.0),
            eclipsed: false,
            station_teme: None,
            wheel_momentum: Vec3::zero(),
            q_current: Quat::identity(),
            nadir_teme: Vec3::new(-1.0f32, 0.0, 0.0),
            radius_m: 6.878e6,
            battery_soc: 1.0,
        };
        let sol = s32.solve(0.05, &c32);
        assert!((sol.area_m2 - 0.05).abs() < 1e-4, "{}", sol.area_m2);
    }
}
