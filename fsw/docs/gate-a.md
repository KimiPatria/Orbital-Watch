# Gate A — how fast does the emulator run?

**Question.** How many emulated seconds does one wall second buy? Every
scheduling decision downstream depends on it: whether a multi-day campaign can
be an acceptance test at all, how CI has to be sharded, and how long the demo
scenario should be.

**Answer.** For a realistic 10 Hz control loop, **16.2 emulated seconds per
wall second**. A 72-hour campaign costs about **4.4 wall-hours**. That fits
inside GitHub Actions' 6-hour job ceiling, but not with much room, so phase 4's
acceptance run should still be sharded.

Reproduce with:

```
cargo xtask gate-a
```

## The numbers

Renode 1.16.0, STM32F407 at `PerformanceInMips 168`, global quantum 10 ms,
`SetGlobalAdvanceImmediately true`. Measured over a 20-second virtual window
differenced against a 2-second one, so Renode's startup and ELF-load cost
cancels rather than being amortised into the answer.

| firmware | what it is | emulated-s / wall-s | 72 h campaign costs |
|---|---|---|---|
| `gate-a-idle` | `WFI` forever, no wakeup | unmeasurable (free) | negligible |
| `gate-a-loop` | 10 Hz control cycle, `WFI` between | **16.2** | **4.4 wall-h** |
| `gate-a-busy` | same arithmetic, CPU never idle | 0.68 | 107 wall-h |

`gate-a-loop` is the number that governs acceptance-test feasibility.
`gate-a-busy` bounds the worst case, and is the one to watch if phase 3's
pointing solver turns out to want hundreds of cost evaluations per commanded
area — at that point the control cycle stops being 0.14% duty and starts
walking toward the bottom row.

Per-cycle cost, from the busy case: **~23,500 instructions per control cycle**,
about 140 µs at 168 MHz, so **0.14% duty at 10 Hz**. There is an enormous
amount of headroom on the real part. The constraint is the emulator, not the
MCU.

## Three findings that change the design downstream

### 1. Renode does not fast-forward idle time by default

The phase 2 plan assumed that "a blocked firmware sits in `WFI` and Renode's
virtual clock jumps to the next event", and that this is what makes long
campaigns cheap. **That is false by default.** Measured with a firmware that
executes `WFI` in a loop with no interrupt source at all — a CPU doing
provably nothing:

| setting | emulated-s / wall-s |
|---|---|
| default | 1.00 |
| `SetGlobalAdvanceImmediately true` | 2.54 |

A completely halted CPU advancing at 1.0× real time means Renode is pacing its
virtual clock against the host clock, not running as fast as it can. Without
`SetGlobalAdvanceImmediately`, a 72-hour campaign takes 72 wall-hours no matter
how idle the firmware is, which would have made phase 4's acceptance test
impossible for a reason that has nothing to do with the flight software.

This is exactly the kind of assumption the gate exists to catch. Had it gone
unmeasured, the discovery would have arrived at the end of phase 4.

### 2. The global quantum is the dominant knob, and it has a sweet spot

Even with `AdvanceImmediately`, an idle CPU only reached 2.5×. The remaining
cost is per-quantum overhead: Renode synchronises its time sources every
quantum, and the default is small enough that the synchronisation dominates
when there are no instructions to execute.

`gate-a-loop`, varying only the quantum:

| quantum | emulated-s / wall-s |
|---|---|
| default | 2.13 |
| 1 ms | 8.45 |
| **10 ms** | **17.42** |
| 100 ms | 10.21 |

An 8× swing from one setting. 10 ms is the sweet spot and is what `xtask`
defaults to. The falloff at 100 ms is consistent with the quantum growing past
the 1 ms SysTick period, so each quantum has to execute a batch of real
instructions rather than skipping.

**Consequence for phase 2:** the quantum must be pinned in the harness, not
left to Renode's default, and it interacts with the monotonic tick rate. A
firmware that ticks SysTick faster forces a smaller useful quantum and gets
slower. That is a real design pressure on the RTIC monotonic configuration and
was not visible before measuring.

### 3. `libm`'s `sinf`/`cosf` drag in software-emulated `f64`

Disassembling the firmware confirms hard-float single-precision codegen — 156
`vmul.f32`, 70 `vadd.f32`, 8 `vdiv.f32`, and zero `.f64` VFP instructions,
which is correct for a single-precision FPU. But there are 35 calls to
`__aeabi_dmul` and 34 to `__adddf3`, and they come from exactly one place:

```
31  compiler_builtins::float::add::__adddf3
24  compiler_builtins::float::mul::__muldf3
16  libm::math::rem_pio2f::rem_pio2f      <- argument reduction
 9  libm::math::k_sinf::k_sinf
 8  libm::math::k_cosf::k_cosf
```

`libm`'s `sinf` and `cosf` use `f64` internally for argument reduction. On a
part with no double-precision FPU, that is software emulation at roughly
50–100× — inside code that is nominally `f32` throughout.

**Consequence for Gate B:** this is a hidden `f64` dependency in the middle of
the precision comparison. Any trigonometry on the control path — sun vectors,
magnetic field models, orbital position — pays it. Gate B must either account
for it or replace the transcendentals with genuinely single-precision
implementations, and it should not be discovered halfway through interpreting
divergence data.

It also means the ~23,500 instructions per control cycle above is inflated
relative to a cycle without trigonometry. The workload calls `sinf`/`cosf`
five times, which is representative of a real estimator, so the number is
reported as-is rather than tuned to look better.

## Method, and what it is not

The workload is a real MEKF-shaped control cycle, not a synthetic FLOP burn:
one 6-state covariance propagation (two 6×6 products), a 3-vector measurement
update with a 3×3 inverse, the multiplicative quaternion reset, and a
projected-area evaluation. Roughly 1,400 floating-point operations in the mix
an estimator actually produces. A tight multiply-accumulate loop would have
measured the FPU's best case and misled every decision downstream.

Cycle counts are read out of RAM through the ELF symbol table rather than
printed over UART, so no host I/O sits inside the measured region.

**`PerformanceInMips 168` is an assumption**, not a measurement. Renode's
figure is instructions per second; 168 assumes IPC ≈ 1 for a Cortex-M4 at
168 MHz, which is fair for straight-line FPU code and optimistic for anything
memory-bound. The ratios above scale inversely with it: halving it would double
`gate-a-busy`. It is stated here rather than buried in the script.

**What this does not measure.** Phase 2's HIL transport does not exist yet, so
the simulator's own cost is absent — the host-side physics runs in the same
wall-clock budget and will reduce these numbers. The lockstep protocol also
adds a round trip per control cycle. Treat 16.2 as an upper bound on the
realistic case, to be re-measured once the transport lands.

## Platform substitution

Renode's stock `platforms/cpus/stm32f4.repl` declares `cpuType: "cortex-m4"` —
an M4 with **no FPU** — and a SysTick frequency of 72 MHz, which is an
STM32F1-era number.

Both are overridden in `platforms/fsw_stm32f407.repl`: `cortex-m4f` and
168 MHz. The first matters because running Gate B against a CPU model without
an FPU would measure nothing at all. The second matters because if the
platform's SysTick frequency and the firmware's declared `SYSCLK_HZ` disagree,
nothing fails visibly — the control loop simply runs at the wrong rate in
virtual time and every timing result is silently scaled by the ratio.

`cpuType` was verified to be validated rather than ignored: a deliberately
bogus value is rejected with "Unknown CPU type", so `cortex-m4f` being accepted
means something.

## What to do with this

- **Phase 2 acceptance runs are affordable.** 72 virtual hours for ~4.4 wall
  hours, with the caveat above about the simulator's own cost.
- **Pin the quantum at 10 ms** in every harness. It is worth 8×.
- **Do not raise the SysTick tick rate** without re-measuring; it constrains
  the useful quantum.
- **No estimator optimisation is warranted.** At 0.14% duty the control cycle
  is nowhere near the constraint. The plan's instruction — that a poor number
  should shorten the demo scenario rather than trigger premature optimisation —
  does not need to be invoked.
- **Gate B has a prerequisite**: decide what to do about `libm`'s `f64`
  argument reduction before interpreting any divergence data.
