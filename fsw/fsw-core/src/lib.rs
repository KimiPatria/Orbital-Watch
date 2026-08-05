//! Flight software core: attitude, estimation, control, and campaign logic.
//!
//! # What belongs here
//!
//! Everything that decides what the spacecraft should do, and nothing that
//! knows how to talk to hardware. No `std`, no `alloc`, no peripheral types.
//!
//! This crate compiling for **both** `thumbv7em-none-eabihf` and the host is
//! load-bearing rather than stylistic. It is what lets a 72-hour campaign run
//! natively in seconds during development and run on the emulated MCU for
//! acceptance, with any divergence between the two being a *finding* rather
//! than an ambiguity. If a hardware type ever leaks in here, that comparison
//! quietly stops being possible. CI builds both targets to keep it honest.
//!
//! # Conventions
//!
//! Frames, quaternion ordering, and rotation direction are defined once in
//! [`attitude`] and referred to from everywhere else. Read that module first.
//!
//! # Precision
//!
//! Algorithms are generic over [`real::Real`], implemented for `f32` (flight,
//! the FPU's only native precision) and `f64` (host reference). Gate B runs
//! the same source in both and characterises the divergence.

#![no_std]
#![forbid(unsafe_code)]
#![deny(clippy::float_cmp)]

pub mod attitude;
pub mod campaign;
pub mod conjunction;
pub mod control;
pub mod environment;
pub mod generated;
pub mod geometry;
pub mod linalg;
pub mod mekf;
pub mod modes;
pub mod pointing;
pub mod propagate;
pub mod real;
pub mod uncertainty;

pub use attitude::Quat;
pub use control::{
    AttitudeController, BDotDetumble, ControlOutput, MassProperties, TorquerInterleave,
    TorquerLimits, TorquerPhase, WheelLimits,
};
pub use geometry::{AreaModel, Ballistics};
pub use linalg::{Mat3, Vec3};
pub use mekf::{Mekf, MekfConfig};
pub use real::Real;

/// `std` is available under `cfg(test)` on the host so tests can use
/// `proptest` and floating-point formatting. Flight builds never see it.
#[cfg(test)]
extern crate std;
