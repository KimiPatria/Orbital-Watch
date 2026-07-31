//! The flight software, running the phase 1 control loop over the HIL link.
//!
//! This is the same `fsw-core` code the host tests exercise — `FlightComputer`
//! is not reimplemented, reconfigured or trimmed here. That is the point of
//! phase 2: if a scenario behaves differently under emulation, the difference
//! is the CPU, not the program.
//!
//! # Structure
//!
//! RTIC, with the control loop as the only application task. It blocks on the
//! HIL link, so nothing else can usefully run at its priority; lower-priority
//! work (telemetry framing, watchdog servicing) arrives in phase 3, and the
//! dispatcher is already declared for it.
//!
//! # Time
//!
//! The firmware's clock is a counter it owns, advanced by exactly one control
//! period per completed exchange. It is never read from SysTick. See
//! `fsw_proto::hil` for why that matters — briefly, a timer-driven cadence
//! would let Renode's virtual clock advance during the blocking read, making
//! the schedule depend on host load.

#![no_std]
#![no_main]

use panic_halt as _;

use fsw_app::instrument::{self, CycleTimer};
use fsw_app::uart::Uart;
use fsw_core::attitude::Quat;
use fsw_core::linalg::Vec3;
use fsw_core::modes::FlightComputer;
use fsw_core::propagate::{flock_4g15_elements, Sgp4};
use fsw_proto::hil;

/// Control period, milliseconds. Matches `fsw_sim::scenario::CONTROL_DT`.
const CONTROL_PERIOD_MS: u64 = 100;

/// Mission epoch: the FLOCK 4G-15 TLE epoch, in Unix milliseconds. The
/// environment models need absolute time, and the propagator needs minutes
/// since this epoch.
const EPOCH_MS: u64 = 1_784_115_215_000;

/// Why the firmware stopped, or [`EXIT_RUNNING`] while it has not.
///
/// Read out of RAM by the harness through the ELF symbol table, so a clean
/// end-of-run is distinguishable from a hang — which, over a link with no
/// timeout, otherwise look identical from outside.
#[no_mangle]
pub static mut FSW_EXIT_REASON: u32 = EXIT_RUNNING;

const EXIT_RUNNING: u32 = 0;
const EXIT_END_OF_RUN: u32 = 1;
const EXIT_LOCKSTEP_BROKEN: u32 = 2;
const EXIT_BAD_FRAME: u32 = 3;
const EXIT_PROPAGATOR: u32 = 4;
const EXIT_NO_CYCLE_COUNTER: u32 = 5;

fn set_exit(reason: u32) {
    // SAFETY: single-threaded with respect to this static -- only the control
    // task writes it, and only once, immediately before halting.
    unsafe { core::ptr::write_volatile(core::ptr::addr_of_mut!(FSW_EXIT_REASON), reason) };
}

#[rtic::app(device = stm32f4xx_hal::pac, dispatchers = [SPI1])]
mod app {
    use super::*;
    use core::sync::atomic::Ordering;

    #[shared]
    struct Shared {}

    #[local]
    struct Local {
        uart: Uart,
    }

    #[init]
    fn init(cx: init::Context) -> (Shared, Local) {
        // Paint before anything grows the stack. Everything below this point
        // is what the high-water measurement will see.
        //
        // SAFETY: nothing holds references into the unused stack region; see
        // `instrument::paint_stack`.
        unsafe { instrument::paint_stack() };

        instrument::CycleTimer::enable();

        let dp = cx.device;
        let uart = Uart::new(dp.USART2, &dp.RCC);

        control_loop::spawn().ok();
        (Shared {}, Local { uart })
    }

    /// Nothing to do between exchanges: the control task blocks on the link.
    #[idle]
    fn idle(_: idle::Context) -> ! {
        loop {
            cortex_m::asm::wfi();
        }
    }

    /// Wakes the control task when a byte arrives.
    ///
    /// Does not read the byte — `Uart::read_byte` does that, and reading `DR`
    /// is what clears `RXNE`. This handler exists only to make the arrival an
    /// interrupt so the core can sleep instead of spinning, and it masks
    /// itself because a still-set `RXNE` would otherwise re-enter it forever.
    ///
    /// Priority is above the control task so the wake is taken promptly.
    #[task(binds = USART2, priority = 2)]
    fn on_uart_rx(_: on_uart_rx::Context) {
        // SAFETY: see `Uart::mask_rx_interrupt`. Single bit, and the only
        // other writer masks interrupts around its access.
        unsafe { Uart::mask_rx_interrupt() };
    }

    #[task(local = [uart], priority = 1)]
    async fn control_loop(cx: control_loop::Context) {
        let uart = cx.local.uart;

        // A dead cycle counter would report a flawless zero-cycle control loop
        // -- the most flattering possible result and entirely fictional. Refuse
        // to run rather than produce it.
        if !instrument::cycle_counter_works() {
            set_exit(EXIT_NO_CYCLE_COUNTER);
            return;
        }

        let Ok(propagator) = Sgp4::new(flock_4g15_elements::<f32>()) else {
            set_exit(EXIT_PROPAGATOR);
            return;
        };

        let mut fc = FlightComputer::<f32>::new();
        // Hold the inertial attitude the phase 1 pointing scenario commands.
        let q_cmd = Quat::identity();

        let mut query_buf = [0u8; hil::QUERY_BYTES];
        let mut reply_buf = [0u8; hil::REPLY_BYTES];

        // ---- time handshake ----------------------------------------------
        // The clock is the firmware's own counter, but a counter has to start
        // somewhere and only the ground knows where in the orbit this run
        // begins. Asking is the difference between computing reference vectors
        // for the right instant and the wrong one.
        let request = hil::Query {
            t_ms: 0,
            flags: hil::FLAG_TIME_REQUEST,
            ..Default::default()
        };
        let Ok(n) = request.encode(&mut query_buf) else {
            set_exit(EXIT_BAD_FRAME);
            return;
        };
        uart.write_all(&query_buf[..n]);
        uart.read_exact(&mut reply_buf);
        let Ok(time_reply) = hil::Reply::decode(&reply_buf) else {
            set_exit(EXIT_BAD_FRAME);
            return;
        };

        // The firmware's own clock, from here advanced only by this loop.
        let mut t_ms: u64 = time_reply.t_ms;

        // Prime the exchange: the simulator answers queries, so one has to go
        // out before any sensor data can come back. Actuators are zero because
        // nothing has been decided yet.
        let mut pending = hil::Query {
            t_ms,
            q_est: [1.0, 0.0, 0.0, 0.0],
            ..Default::default()
        };

        loop {
            // ---- exchange -------------------------------------------------
            let Ok(n) = pending.encode(&mut query_buf) else {
                set_exit(EXIT_BAD_FRAME);
                return;
            };
            uart.write_all(&query_buf[..n]);
            uart.read_exact(&mut reply_buf);

            let Ok(reply) = hil::Reply::decode(&reply_buf) else {
                set_exit(EXIT_BAD_FRAME);
                return;
            };
            if reply.t_ms != t_ms {
                // The simulator answered a different question from the one
                // asked. Continuing would silently apply sensor data from the
                // wrong instant.
                set_exit(EXIT_LOCKSTEP_BROKEN);
                return;
            }
            if reply.end_of_run() {
                set_exit(EXIT_END_OF_RUN);
                return;
            }

            // ---- compute (this is what the deadline budget covers) --------
            let timer = CycleTimer::start();

            // Onboard orbit knowledge: propagate from the uplinked elements
            // rather than being told where the vehicle is. The reference
            // vectors the estimator compares against are computed here, in
            // f32, on the flight side -- which is exactly the code path Gate B
            // characterises.
            let minutes = (t_ms.saturating_sub(EPOCH_MS)) as f32 / 60_000.0;
            let (mag_ref, sun_ref) = match propagator.propagate(minutes) {
                Ok(state) => (
                    fsw_core::environment::magnetic_field_teme::<f32>(state.position_m, t_ms),
                    fsw_core::environment::sun_unit_teme::<f32>(t_ms),
                ),
                Err(_) => {
                    set_exit(EXIT_PROPAGATOR);
                    return;
                }
            };

            let gyro = vec3_from(&reply.gyro);
            if reply.mag_valid() {
                // Stamp the sample with the instant it was actually taken, not
                // the start of the cycle.
                //
                // `offer_magnetometer` re-derives the interleave phase from
                // the timestamp and refuses anything outside the sampling
                // window. The cycle *starts* in the driving phase, so passing
                // `t_ms` gets every sample rejected — the estimator then runs
                // on gyro and sun alone, never takes a coarse fix, and sits
                // degrees off forever while reporting nothing wrong.
                let sample_t = t_ms + (fc.interleave.drive_ms + fc.interleave.settle_ms) as u64;
                fc.offer_magnetometer(vec3_from(&reply.mag_body), sample_t);
            }
            let sun_body = reply.sun_valid().then(|| vec3_from(&reply.sun_body));

            if !fc.has_coarse_fix() {
                if let Some(s) = sun_body {
                    // A coarse fix needs a magnetometer sample too; reuse the
                    // most recent valid one by offering the same vector the
                    // estimator will use.
                    if reply.mag_valid() {
                        fc.coarse_initialise(mag_ref, sun_ref, vec3_from(&reply.mag_body), s);
                    }
                }
            }

            let report = fc.step(
                t_ms,
                CONTROL_PERIOD_MS as f32 / 1000.0,
                gyro,
                mag_ref,
                sun_ref,
                sun_body,
                q_cmd,
            );

            instrument::record_cycle(timer.elapsed());

            // Stack high-water is scanned rather than tracked, so it is only
            // worth doing occasionally. Once a second is ample for a figure
            // that only ever rises.
            if instrument::FSW_CYCLE_COUNT.load(Ordering::Relaxed) % 10 == 0 {
                instrument::stack_high_water();
            }

            // ---- prepare the next exchange --------------------------------
            t_ms += CONTROL_PERIOD_MS;
            let q = fc.mekf.q;
            pending = hil::Query {
                t_ms,
                wheel_torque: vec3_to(report.control.wheel_torque),
                dipole: vec3_to(report.control.dipole),
                q_est: [q.w as f64, q.x as f64, q.y as f64, q.z as f64],
                attitude_sigma: report.attitude_sigma as f64,
                worst_cycle_cycles: instrument::FSW_WORST_CYCLE_CYCLES.load(Ordering::Relaxed),
                deadline_misses: instrument::FSW_DEADLINE_MISSES.load(Ordering::Relaxed),
                stack_high_water: instrument::FSW_STACK_HIGH_WATER.load(Ordering::Relaxed),
                mode: mode_code(report.mode),
                flags: 0,
            };

            // The simulator integrates the wheels, so the flight computer's
            // own belief about stored momentum is advanced from the torque it
            // commanded -- which is what a vehicle without tachometers does.
            fc.wheel_momentum = fc.wheel_momentum
                - report.control.wheel_torque * (CONTROL_PERIOD_MS as f32 / 1000.0);
        }
    }

    fn mode_code(m: fsw_core::modes::Mode) -> u8 {
        match m {
            fsw_core::modes::Mode::Detumble => 0,
            fsw_core::modes::Mode::Acquire => 1,
            fsw_core::modes::Mode::Nominal => 2,
        }
    }

    #[inline]
    fn vec3_from(v: &[f64; 3]) -> Vec3<f32> {
        Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32)
    }

    #[inline]
    fn vec3_to(v: Vec3<f32>) -> [f64; 3] {
        [v.x as f64, v.y as f64, v.z as f64]
    }
}
