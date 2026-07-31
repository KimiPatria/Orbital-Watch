//! Blocking USART2 driver, at the PAC level.
//!
//! # Why not `stm32f4xx-hal`'s `Serial`
//!
//! The HAL's serial constructor needs a `Clocks` token, and the only way to
//! get one is `rcc.cfgr…freeze()`, which spins waiting for a PLL lock that
//! Renode does not model. Phase 1 established this and worked around it by not
//! configuring clocks at all; the same constraint applies here.
//!
//! So this talks to the peripheral directly. It is about forty lines, it
//! cannot hang waiting for a clock tree, and the baud rate it programmes is
//! largely decorative under emulation anyway — Renode's `STM32_UART` model
//! moves bytes when they are written rather than timing them out at a symbol
//! rate.
//!
//! # Blocking is deliberate
//!
//! The HIL protocol is strict request/response and the firmware's clock is its
//! own counter, so there is nothing useful to do between sending a query and
//! receiving its reply. A blocking read is the honest expression of that, and
//! it is also what lets the emulator idle instead of spinning.

use stm32f4xx_hal::pac;

/// USART2 status register bits.
const SR_RXNE: u32 = 1 << 5;
const SR_TXE: u32 = 1 << 7;

/// A blocking handle on USART2.
///
/// Zero-sized: the peripheral is a fixed memory-mapped address and this type
/// exists to make ownership of it explicit rather than to hold anything.
pub struct Uart {
    _private: (),
}

impl Uart {
    /// Enable clocks and bring USART2 up for 8N1 transmit and receive.
    ///
    /// Takes the PAC singletons by value so the type system enforces that this
    /// happens once.
    pub fn new(usart: pac::USART2, rcc: &pac::RCC) -> Self {
        // Clock the peripheral. Renode's RCC model does gate peripheral
        // access, so skipping this gives a silently dead UART.
        rcc.apb1enr().modify(|_, w| w.usart2en().set_bit());
        rcc.ahb1enr().modify(|_, w| w.gpioaen().set_bit());

        // Baud divisor. Under emulation the value only has to be non-zero and
        // sane; 0x16 is 115200 at a 16 MHz PCLK1, which is what the reset
        // clock tree gives when RCC is left alone.
        //
        // SAFETY: BRR has no reserved bits in the range written and any
        // non-zero divisor is a legal configuration.
        usart.brr().write(|w| unsafe { w.bits(0x16) });

        // UE | TE | RE. No interrupts: every read here is polled.
        usart
            .cr1()
            .write(|w| w.ue().set_bit().te().set_bit().re().set_bit());

        // Drop the singleton; from here the peripheral is reached through the
        // fixed address. Holding it would force a lifetime on every caller for
        // no benefit, since there is exactly one Uart.
        core::mem::forget(usart);
        Self { _private: () }
    }

    /// SAFETY: `Uart::new` consumed the PAC singleton, so only one `Uart`
    /// exists and only it reaches this pointer.
    #[inline]
    fn regs(&self) -> &'static pac::usart1::RegisterBlock {
        unsafe { &*pac::USART2::ptr() }
    }

    #[inline]
    pub fn write_byte(&mut self, b: u8) {
        let r = self.regs();
        while r.sr().read().bits() & SR_TXE == 0 {}
        // SAFETY: DR's low 9 bits are the data register; a u8 always fits.
        r.dr().write(|w| unsafe { w.bits(b as u32) });
    }

    pub fn write_all(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_byte(b);
        }
    }

    /// Block until a byte arrives, **sleeping** rather than spinning.
    ///
    /// There is no timeout, and that is the point: under the HIL protocol a
    /// missing reply means the simulator has died, and continuing on stale
    /// sensor data would be far worse than stopping.
    ///
    /// # Why this sleeps, and why it matters enormously
    ///
    /// A spin loop is the obvious way to write this and it makes the emulated
    /// run unusably slow. Renode faithfully emulates every iteration of the
    /// spin, and with `AdvanceImmediately` the virtual clock races ahead while
    /// the host takes milliseconds of *wall* time to compute a reply — so the
    /// emulator executes millions of instructions per exchange, all of them
    /// waiting. Measured: 30 emulated seconds took minutes and pegged a core.
    ///
    /// `WFI` inverts that. A halted core costs the emulator nothing, and
    /// Renode advances straight to the next event.
    ///
    /// The `interrupt::free` is not decoration. Between testing `RXNE` and
    /// executing `WFI` the byte could arrive; the ISR would run, mask the
    /// interrupt, and leave nothing pending, and the `WFI` would then sleep
    /// forever. With interrupts masked the arrival stays *pending*, `WFI`
    /// returns immediately on a pending interrupt even though it cannot be
    /// taken, and the loop re-tests the flag.
    #[inline]
    pub fn read_byte(&mut self) -> u8 {
        let r = self.regs();
        loop {
            if r.sr().read().bits() & SR_RXNE != 0 {
                return r.dr().read().bits() as u8;
            }
            cortex_m::interrupt::free(|_| {
                if r.sr().read().bits() & SR_RXNE == 0 {
                    // Arm the receive interrupt; the ISR masks it again.
                    r.cr1().modify(|_, w| w.rxneie().set_bit());
                    cortex_m::asm::wfi();
                }
            });
        }
    }

    /// Mask the receive interrupt. Called by the USART2 ISR, whose only job is
    /// to stop a set `RXNE` from re-entering the handler forever — the data is
    /// read by [`Uart::read_byte`], and reading `DR` is what actually clears
    /// the flag.
    ///
    /// # Safety
    ///
    /// Reaches the peripheral without holding the `Uart`, because an ISR
    /// cannot. Writing `RXNEIE` is a single register bit and the only other
    /// writer is `read_byte`, which does so with interrupts masked.
    pub unsafe fn mask_rx_interrupt() {
        let r = unsafe { &*pac::USART2::ptr() };
        r.cr1().modify(|_, w| w.rxneie().clear_bit());
    }

    pub fn read_exact(&mut self, buf: &mut [u8]) {
        for slot in buf.iter_mut() {
            *slot = self.read_byte();
        }
    }
}
