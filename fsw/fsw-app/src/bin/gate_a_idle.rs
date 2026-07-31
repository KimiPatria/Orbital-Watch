//! GATE A, control experiment: a CPU that does nothing at all.
//!
//! `WFI` in a loop with no interrupt source enabled. There is no work and no
//! wakeup, so if Renode fast-forwards its virtual clock past idle time this
//! should complete any `RunFor` duration almost instantly.
//!
//! It exists to separate two very different explanations for a slow run:
//! either the emulator is genuinely executing instructions, or it is pacing
//! itself against something. Without this control, a disappointing number from
//! `gate-a-loop` is unattributable -- and the whole point of Gate A is that
//! scheduling decisions downstream depend on knowing which it is.

#![no_std]
#![no_main]

use cortex_m_rt::entry;
use panic_halt as _;
use stm32f4xx_hal as _;

#[entry]
fn main() -> ! {
    loop {
        cortex_m::asm::wfi();
    }
}
