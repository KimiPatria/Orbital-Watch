//! Firmware support code shared by the `fsw-app` binaries.
//!
//! Unsafe is permitted in this crate where the HAL requires it, and every use
//! must carry a justifying comment. There is none at present.

#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]

pub mod instrument;
pub mod uart;
pub mod workload;
