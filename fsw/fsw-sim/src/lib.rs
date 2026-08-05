//! Host-side physics simulator for the flight software.
//!
//! `std`, `f64`, and free to be slow — none of this ever runs on the MCU. Its
//! job is to be the truth the flight software is graded against.
//!
//! # The split
//!
//! Everything in `fsw-core` is flight code and runs in `f32` by default here,
//! because that is what the target's FPU offers. Everything in this crate is
//! `f64` truth. The boundary is [`Simulation::step`], which converts.
//!
//! That boundary is also where Gate B will be measured: running the same
//! scenario with the flight computer instantiated as `f32` and as `f64` and
//! differencing the trajectories isolates precision from every other variable.

pub mod atmosphere;
pub mod campaign_run;
pub mod dynamics;
pub mod faults;
pub mod generated;
pub mod hil;
pub mod orbit;
pub mod power;
pub mod rng;
pub mod scenario;
pub mod sensors;
pub mod telemetry;

pub use campaign_run::{CampaignReport, CampaignSample, CampaignScenario};
pub use dynamics::{AttitudeState, EnvironmentSample, VehicleModel};
pub use orbit::Orbit;
pub use power::{Battery, PowerModel};
pub use scenario::{Sample, Scenario, ScenarioReport};
pub use sensors::SensorSuite;
