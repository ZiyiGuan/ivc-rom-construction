//! Builds the three guest programs (RISC-V ELFs) with the `succinct` toolchain, in one cargo
//! invocation from the guest workspace and its lock file (--locked), and makes them available to
//! `include_elf!("chain-every")`, `include_elf!("chain-step")` and `include_elf!("chain-agg")`.
use sp1_build::{build_program_with_args, BuildArgs};

fn main() {
    build_program_with_args(
        "../guest",
        BuildArgs {
            locked: true,
            packages: vec!["chain-every".into(), "chain-step".into(), "chain-agg".into()],
            ..Default::default()
        },
    );
}
