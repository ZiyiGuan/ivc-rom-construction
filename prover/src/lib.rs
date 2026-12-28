// Without the avx512 feature this crate has no unsafe code. With it, the
// only unsafe code is in simd/avx512.rs, which allows it for itself.
#![cfg_attr(not(feature = "avx512"), forbid(unsafe_code))]
#![cfg_attr(feature = "avx512", deny(unsafe_code))]
mod field;
pub use field::*;
pub mod gl;
mod ntt;
#[cfg(feature = "avx512")]
mod simd;
mod transcript;
pub use transcript::*;
#[derive(Clone, Debug)]
pub struct Switch {
    pub expansion: usize,
    pub radix: usize,
    pub u: usize,
}
#[derive(Clone, Debug)]
pub struct Plan {
    pub n: usize,
    pub g: usize,
    pub l: usize,
    pub b: usize,
    pub u: usize,
    pub layers: Vec<Switch>,
}
#[derive(Clone, Debug)]
pub struct Boundary {
    pub time: Vec<E>,
    pub theta: E,
    pub value: E,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claim {
    pub y: Vec<E>,
    pub value: E,
}

mod machine;
pub use machine::*;
pub mod auth;
pub mod open;
mod record;
pub use record::*;
pub mod batch;
mod local;
pub use local::*;
mod chain;
pub use chain::*;
mod fast;
mod joint;
pub use joint::JointSpan;
#[cfg(feature = "meter")]
pub mod meter;
mod pace;
mod bounded;
pub use bounded::set_work_counter;
pub use pace::Pace;
mod cut;
mod sections;
pub use cut::{
    shared_bytes, shared_prove, shared_prove_replayed, shared_verify, Cut, Front, FrontView, Kept,
    ReplayLift, ReplayedMember, SharedMember,
};
mod stretch;
pub(crate) use stretch::Stretch;
pub mod grind;
