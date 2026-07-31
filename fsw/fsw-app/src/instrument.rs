//! Deadline margin and stack high-water.
//!
//! Instrumented from the start rather than added after something goes wrong,
//! because both of these answer questions that are impossible to reconstruct
//! after the fact: *how close was the control cycle to its deadline* and *how
//! close did the stack come to the bottom of RAM*.
//!
//! Neither costs anything meaningful. The cycle counter is a peripheral read;
//! the stack scan happens on demand, not per cycle.

use core::sync::atomic::{AtomicU32, Ordering};

/// Cortex-M DWT cycle counter.
///
/// Renode's stock STM32F4 platform does not instantiate a DWT, so
/// `platforms/fsw_stm32f407.repl` adds one. If it is ever absent the counter
/// reads a constant and [`CycleTimer::elapsed`] returns zero, which
/// [`deadline_margin_looks_plausible`] detects rather than silently reporting
/// a perfect deadline margin.
pub struct CycleTimer {
    start: u32,
}

impl CycleTimer {
    /// Enable the trace unit and the cycle counter. Idempotent.
    pub fn enable() {
        // SAFETY: DEMCR and DWT_CTRL are fixed architectural addresses on
        // every Cortex-M3 and above. Writing the trace-enable and
        // cycle-counter-enable bits has no effect on program state beyond
        // starting the counter.
        unsafe {
            const DEMCR: *mut u32 = 0xE000_EDFC as *mut u32;
            const DWT_CTRL: *mut u32 = 0xE000_1000 as *mut u32;
            const DWT_CYCCNT: *mut u32 = 0xE000_1004 as *mut u32;
            core::ptr::write_volatile(DEMCR, core::ptr::read_volatile(DEMCR) | (1 << 24));
            core::ptr::write_volatile(DWT_CYCCNT, 0);
            core::ptr::write_volatile(DWT_CTRL, core::ptr::read_volatile(DWT_CTRL) | 1);
        }
    }

    #[inline]
    pub fn now() -> u32 {
        // SAFETY: architectural address, read-only use.
        unsafe { core::ptr::read_volatile(0xE000_1004 as *const u32) }
    }

    #[inline]
    pub fn start() -> Self {
        Self { start: Self::now() }
    }

    /// Cycles since [`CycleTimer::start`], correct across the 32-bit wrap.
    #[inline]
    pub fn elapsed(&self) -> u32 {
        Self::now().wrapping_sub(self.start)
    }
}

/// Worst-case cycles observed for one control cycle's compute section.
///
/// Read out of RAM by the harness through the ELF symbol table.
#[no_mangle]
pub static FSW_WORST_CYCLE_CYCLES: AtomicU32 = AtomicU32::new(0);

/// Control cycles completed.
#[no_mangle]
pub static FSW_CYCLE_COUNT: AtomicU32 = AtomicU32::new(0);

/// Cycles in which the compute section exceeded its budget.
#[no_mangle]
pub static FSW_DEADLINE_MISSES: AtomicU32 = AtomicU32::new(0);

/// Peak stack usage in bytes, filled in by [`stack_high_water`].
#[no_mangle]
pub static FSW_STACK_HIGH_WATER: AtomicU32 = AtomicU32::new(0);

/// Cycle budget for one control period: 100 ms at 168 MHz.
pub const CYCLE_BUDGET: u32 = 16_800_000;

/// Record one cycle's compute cost.
pub fn record_cycle(cycles: u32) {
    FSW_CYCLE_COUNT.fetch_add(1, Ordering::Relaxed);
    FSW_WORST_CYCLE_CYCLES.fetch_max(cycles, Ordering::Relaxed);
    if cycles > CYCLE_BUDGET {
        FSW_DEADLINE_MISSES.fetch_add(1, Ordering::Relaxed);
    }
}

/// Did the cycle counter actually count?
///
/// A DWT that is absent or unimplemented reads back a constant, which would
/// otherwise present as a flawless zero-cycle control loop — the most
/// flattering possible result and an entirely fictional one.
pub fn cycle_counter_works() -> bool {
    let a = CycleTimer::now();
    for _ in 0..64 {
        core::hint::spin_loop();
    }
    CycleTimer::now() != a
}

const PAINT: u32 = 0xC0DE_FACE;

extern "C" {
    static mut __ebss: u32;
    static mut _stack_start: u32;
}

/// Fill unused stack with a known pattern.
///
/// Called once at the very start of `init`, while the call stack is still
/// shallow. Paints from the top of `.bss` up to a safe margin below the
/// current stack pointer; anything the stack later touches overwrites the
/// pattern, and [`stack_high_water`] finds the lowest surviving word.
///
/// # Safety
///
/// The caller must not hold references into the region between `__ebss` and
/// the current stack pointer. Nothing does: `.bss` ends below this and the
/// live stack is above it.
pub unsafe fn paint_stack() {
    let bottom = core::ptr::addr_of_mut!(__ebss) as usize;
    let sp = cortex_m::register::msp::read() as usize;
    // Leave headroom for this function's own frame and anything the compiler
    // spilled. 256 bytes is generous for a loop with three locals.
    let top = sp.saturating_sub(256);
    if top <= bottom {
        return;
    }
    // SAFETY: the region between the end of `.bss` and 256 bytes below the
    // current stack pointer is, by construction, neither live stack nor any
    // static. Writing it cannot alias anything the program can observe.
    unsafe {
        let mut p = bottom as *mut u32;
        let end = top as *mut u32;
        while p < end {
            core::ptr::write_volatile(p, PAINT);
            p = p.add(1);
        }
    }
}

/// Peak stack usage in bytes, by scanning for the lowest overwritten word.
///
/// Also stores the result in [`FSW_STACK_HIGH_WATER`].
pub fn stack_high_water() -> u32 {
    // SAFETY: reads only, of addresses inside the region `paint_stack`
    // established, using the same linker symbols.
    unsafe {
        let bottom = core::ptr::addr_of!(__ebss) as usize;
        let stack_top = core::ptr::addr_of!(_stack_start) as usize;
        let mut p = bottom as *const u32;
        let end = stack_top as *const u32;
        while p < end {
            if core::ptr::read_volatile(p) != PAINT {
                break;
            }
            p = p.add(1);
        }
        let used = stack_top.saturating_sub(p as usize) as u32;
        FSW_STACK_HIGH_WATER.store(used, Ordering::Relaxed);
        used
    }
}
