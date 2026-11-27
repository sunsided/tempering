#!/usr/bin/env sh
# Checks the firmware image of the embedded example.
#
#   check-firmware.sh elf    Build for thumbv6m-none-eabi and fail if the image contains an
#                            allocator, formatting code, the panic machinery or software
#                            floating point.
#   check-firmware.sh qemu   Run the golden run on an emulated Cortex-M0. The firmware exits
#                            with status 0 only if it reproduced the recorded outcome.
#
# Needs: rustup target add thumbv6m-none-eabi; rustup component add llvm-tools (elf);
# qemu-system-arm (qemu).
set -eu

TARGET=thumbv6m-none-eabi
MODE="${1:-elf}"

cd "$(dirname "$0")/../.."

check_elf() {
    cargo build --release --package embedded-fixed --target "$TARGET"

    elf="target/$TARGET/release/embedded-fixed"
    host="$(rustc --version --verbose | sed -n 's/^host: //p')"
    nm="$(rustc --print sysroot)/lib/rustlib/$host/bin/llvm-nm"
    symbols="$("$nm" --demangle "$elf")"

    # Guard against a vacuous pass: the image must contain the program.
    for required in ' Reset$' '__cortex_m_rt_main$'; do
        if ! printf '%s\n' "$symbols" | grep -Eq "$required"; then
            echo "error: expected symbol matching '$required' is missing from $elf" >&2
            exit 1
        fi
    done

    forbidden='__rust_alloc|__rust_dealloc|__rust_realloc|__rdl_|__rg_|GlobalAlloc|alloc::|core::fmt|core::panicking|rust_begin_unwind'

    if printf '%s\n' "$symbols" | grep -E "$forbidden"; then
        echo "error: the firmware contains allocator, formatting or panic symbols (listed above)" >&2
        exit 1
    fi

    # Energies are integers: no soft-float routine and no libm function may be linked.
    floating='__aeabi_[fd]|__aeabi_[a-z]+2[fd]|__[a-z]+[sd]f[23]|compiler_builtins::float|libm::'

    if printf '%s\n' "$symbols" | grep -E "$floating"; then
        echo "error: the firmware contains floating-point routines (listed above)" >&2
        exit 1
    fi

    echo "ok: no allocator, no core::fmt, no panic machinery and no floating point in $elf"
    "$(dirname "$nm")/llvm-size" "$elf"
}

run_qemu() {
    # A separate target directory keeps the semihosting build apart from the checked image.
    cargo build --release --package embedded-fixed --target "$TARGET" \
        --features semihosting --target-dir target/qemu

    timeout 60 qemu-system-arm \
        -machine microbit -cpu cortex-m0 -nographic \
        -semihosting-config enable=on,target=native \
        -kernel "target/qemu/$TARGET/release/embedded-fixed"

    echo "ok: the emulated Cortex-M0 reproduced the golden outcome"
}

case "$MODE" in
    elf) check_elf ;;
    qemu) run_qemu ;;
    *)
        echo "usage: $0 [elf|qemu]" >&2
        exit 2
        ;;
esac
