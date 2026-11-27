/* nRF51822 as found on the BBC micro:bit v1 (Cortex-M0); also the `microbit` machine of QEMU. */
MEMORY
{
  FLASH : ORIGIN = 0x00000000, LENGTH = 256K
  RAM   : ORIGIN = 0x20000000, LENGTH = 16K
}
