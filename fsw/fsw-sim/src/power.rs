//! Battery and power budget.
//!
//! Exists so the pointing solver's power term has consequences. Without a
//! battery that can actually run down, "prefer sunlit attitudes" is a
//! preference nobody has to honour, and the phase 3 requirement that power be
//! able to *override* the drag command cannot be demonstrated at all.
//!
//! Deliberately simple: one bus voltage, a constant housekeeping load, and
//! generation proportional to solar incidence. The interesting behaviour is
//! not in the electrical detail, it is in the coupling — the wings carry both
//! the drag area and the solar cells, so a high-drag attitude is usually a
//! low-power one, and a third of every orbit is eclipse regardless.

/// Battery and array parameters. Class-typical for a 3U with deployed wings,
/// and assumed like every other vehicle property here.
#[derive(Debug, Clone, Copy)]
pub struct PowerModel {
    /// Usable battery energy, watt-hours.
    pub capacity_wh: f64,
    /// Peak array output at normal incidence, watts.
    pub array_peak_w: f64,
    /// Constant housekeeping load, watts.
    pub base_load_w: f64,
    /// Additional load while the wheels are being driven hard, watts.
    pub actuator_load_w: f64,
    /// Round-trip charge efficiency.
    pub charge_efficiency: f64,
}

impl Default for PowerModel {
    fn default() -> Self {
        Self {
            // 2 x 18650 cells, roughly.
            capacity_wh: 20.0,
            // Two 0.0325 m^2 wings at ~28% cells, ~1360 W/m^2.
            array_peak_w: 16.0,
            base_load_w: 4.5,
            actuator_load_w: 1.5,
            charge_efficiency: 0.92,
        }
    }
}

/// Battery state.
#[derive(Debug, Clone, Copy)]
pub struct Battery {
    pub model: PowerModel,
    /// Stored energy, watt-hours.
    pub energy_wh: f64,
    /// Lowest state of charge seen, for reporting.
    pub min_soc: f64,
}

impl Battery {
    /// Start at a given state of charge, `0..1`.
    pub fn new(model: PowerModel, soc: f64) -> Self {
        let soc = soc.clamp(0.0, 1.0);
        Self {
            energy_wh: model.capacity_wh * soc,
            min_soc: soc,
            model,
        }
    }

    pub fn soc(&self) -> f64 {
        (self.energy_wh / self.model.capacity_wh).clamp(0.0, 1.0)
    }

    /// Advance by `dt` seconds.
    ///
    /// `solar_incidence` is the cosine of the angle between the illuminated
    /// wing face and the sun, already clamped at zero and already zero in
    /// eclipse — the same quantity the pointing solver optimises, so the
    /// solver's preference and the battery's reality cannot drift apart.
    pub fn update(&mut self, solar_incidence: f64, actuators_busy: bool, dt: f64) {
        let generated = self.model.array_peak_w * solar_incidence.clamp(0.0, 1.0);
        let load = self.model.base_load_w
            + if actuators_busy {
                self.model.actuator_load_w
            } else {
                0.0
            };
        let net_w = if generated > load {
            (generated - load) * self.model.charge_efficiency
        } else {
            generated - load
        };
        self.energy_wh += net_w * dt / 3600.0;
        self.energy_wh = self.energy_wh.clamp(0.0, self.model.capacity_wh);
        self.min_soc = self.min_soc.min(self.soc());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sunlight_charges_and_eclipse_discharges() {
        let mut b = Battery::new(PowerModel::default(), 0.5);
        let start = b.soc();
        for _ in 0..3600 {
            b.update(1.0, false, 1.0);
        }
        assert!(b.soc() > start, "an hour of full sun should charge");

        let charged = b.soc();
        for _ in 0..3600 {
            b.update(0.0, false, 1.0);
        }
        assert!(b.soc() < charged, "an hour of eclipse should discharge");
    }

    /// The number that makes the arbitration bite: a poorly pointed vehicle
    /// loses charge even in daylight.
    #[test]
    fn a_badly_pointed_vehicle_discharges_in_sunlight() {
        let m = PowerModel::default();
        // Incidence below load/peak = 4.5/16 = 0.28 is a net drain.
        let mut b = Battery::new(m, 0.5);
        let start = b.soc();
        for _ in 0..3600 {
            b.update(0.15, false, 1.0);
        }
        assert!(
            b.soc() < start,
            "15% incidence generates 2.4 W against a 4.5 W load"
        );
    }

    #[test]
    fn state_of_charge_stays_in_range() {
        let mut b = Battery::new(PowerModel::default(), 0.99);
        for _ in 0..100_000 {
            b.update(1.0, false, 1.0);
        }
        assert!(b.soc() <= 1.0);
        for _ in 0..500_000 {
            b.update(0.0, true, 1.0);
        }
        assert!(b.soc() >= 0.0);
        assert!(b.min_soc <= 0.01);
    }
}
