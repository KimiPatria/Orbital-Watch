//! GATE A, case 1: a realistic 10 Hz control loop.
//!
//! RTIC schedules one control cycle every 100 ms and the CPU sits in `WFI`
//! between them. This is the shape phase 2's HIL firmware will have, and the
//! idle behaviour is the whole reason long campaigns might be affordable:
//! a blocked or sleeping core lets Renode jump its virtual clock straight to
//! the next scheduled event instead of emulating millions of idle cycles.
//!
//! Measured against `gate-a-busy`, the pair brackets the real answer.
//!
//! # Why there is no RCC configuration
//!
//! `stm32f4xx-hal`'s `rcc.cfgr...freeze()` spins waiting for PLL lock. Renode
//! models the RCC registers but the emulated CPU's speed comes from the
//! platform's `PerformanceInMips`, not from the PLL, so configuring clocks
//! here would risk a hang while changing nothing about the measurement. The
//! SysTick rate is instead declared to RTIC directly and matched by
//! `systickFrequency` in `platforms/fsw_stm32f407.repl` -- if those two ever
//! disagree, the loop runs at the wrong rate in virtual time and every Gate A
//! number is silently wrong.

#![no_std]
#![no_main]

use core::sync::atomic::AtomicU32;
use panic_halt as _;

/// Completed control cycles, read out of RAM by the Renode harness.
#[no_mangle]
pub static GATE_A_CYCLES: AtomicU32 = AtomicU32::new(0);

/// Bit pattern of the last checksum, so the arithmetic cannot be optimised
/// away and the FPU result is observable from outside.
#[no_mangle]
pub static GATE_A_CHECKSUM: AtomicU32 = AtomicU32::new(0);

/// Must match `systickFrequency` in the platform description.
const SYSCLK_HZ: u32 = 168_000_000;

/// Control loop rate. The phase 1 plan commits to 10 Hz.
const CONTROL_PERIOD_MS: u32 = 100;

#[rtic::app(device = stm32f4xx_hal::pac, dispatchers = [SPI1])]
mod app {
    use super::{CONTROL_PERIOD_MS, GATE_A_CHECKSUM, GATE_A_CYCLES, SYSCLK_HZ};
    use core::sync::atomic::Ordering;
    use fsw_app::workload::{control_cycle, CycleState};
    use rtic_monotonics::fugit::ExtU32;
    use rtic_monotonics::systick::prelude::*;

    systick_monotonic!(Mono, 1_000);

    #[shared]
    struct Shared {}

    #[local]
    struct Local {
        state: CycleState,
        t: f32,
    }

    #[init]
    fn init(cx: init::Context) -> (Shared, Local) {
        Mono::start(cx.core.SYST, SYSCLK_HZ);
        control_loop::spawn().ok();
        (
            Shared {},
            Local {
                state: CycleState::default(),
                t: 0.0,
            },
        )
    }

    /// Sleeping rather than spinning is load-bearing, not politeness: `WFI` is
    /// what lets the emulator skip ahead.
    #[idle]
    fn idle(_: idle::Context) -> ! {
        loop {
            cortex_m::asm::wfi();
        }
    }

    #[task(local = [state, t], priority = 1)]
    async fn control_loop(cx: control_loop::Context) {
        let state = cx.local.state;
        let t = cx.local.t;
        loop {
            let sum = control_cycle(state, *t);
            *t += 0.1;
            GATE_A_CHECKSUM.store(sum.to_bits(), Ordering::Relaxed);
            GATE_A_CYCLES.fetch_add(1, Ordering::Relaxed);
            Mono::delay(CONTROL_PERIOD_MS.millis()).await;
        }
    }
}
