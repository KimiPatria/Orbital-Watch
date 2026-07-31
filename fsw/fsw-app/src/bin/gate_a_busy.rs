//! GATE A, case 2: compute-saturated.
//!
//! The same control-cycle arithmetic as `gate-a-loop`, but the CPU never
//! sleeps. Renode has no idle period to skip, so this measures raw emulation
//! throughput: how fast the host can execute STM32F4 instructions.
//!
//! That is the number that bounds the worst case. If phase 3's pointing solver
//! turns out to want a few hundred cost evaluations per commanded area, the
//! control cycle stops being 0.1% duty and starts approaching this figure.

#![no_std]
#![no_main]

use core::sync::atomic::{AtomicU32, Ordering};
use cortex_m_rt::entry;
use fsw_app::workload::{control_cycle, CycleState};
use panic_halt as _;
// Linked for its interrupt vector table only. `cortex-m-rt`'s `device`
// feature makes the vectors the device crate's responsibility, and without
// this the image fails to link with "the interrupt vectors are missing".
use stm32f4xx_hal as _;

/// Completed control cycles. Read out of RAM by the Renode harness through
/// the ELF symbol table, which avoids putting UART cost inside the
/// measurement.
#[no_mangle]
pub static GATE_A_CYCLES: AtomicU32 = AtomicU32::new(0);

/// Bit pattern of the last checksum. Proves the FPU produced a real result
/// rather than the optimiser deleting the arithmetic.
#[no_mangle]
pub static GATE_A_CHECKSUM: AtomicU32 = AtomicU32::new(0);

#[entry]
fn main() -> ! {
    let mut state = CycleState::default();
    let mut t = 0.0f32;
    loop {
        let sum = control_cycle(&mut state, t);
        t += 0.1;
        GATE_A_CHECKSUM.store(sum.to_bits(), Ordering::Relaxed);
        GATE_A_CYCLES.fetch_add(1, Ordering::Relaxed);
    }
}
