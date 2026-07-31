/* STM32F407VG.
 *
 * 1 MB flash, and 192 KB of RAM that is NOT one contiguous block:
 *
 *   0x20000000  128 KB  SRAM1 + SRAM2, contiguous, DMA-accessible
 *   0x10000000   64 KB  CCM, core-coupled, NOT reachable by DMA
 *
 * Only the 128 KB block is declared here. The CCM is deliberately left out
 * until something needs it: putting the stack or a DMA buffer there is a
 * silent failure that only shows up when a peripheral tries to reach it.
 * The project constitution says no heap, so the RAM budget is stack plus
 * statics, and 128 KB is ample for that.
 */
MEMORY
{
  FLASH : ORIGIN = 0x08000000, LENGTH = 1024K
  RAM   : ORIGIN = 0x20000000, LENGTH = 128K
}

/* Stack starts at the top of RAM and grows down. cortex-m-rt reads this. */
_stack_start = ORIGIN(RAM) + LENGTH(RAM);
