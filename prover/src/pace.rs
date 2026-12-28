//! Cooperative pacing for packed proofs. These are work weights for a fixed
//! circuit, not a bound on CPU cycles. Only the caller of poll does work.
use std::future::{poll_fn, Future};
use std::task::{Context, Poll, Waker};

pub struct Pace {
    budget: usize,
    left: usize,
    // Ticks charged so far (a job whose tick count is only bounded pads
    // with charge to finish in its last poll).
    total: usize,
    // Ticks per charged unit: 1, except while the bounded-step provers
    // (Cut::with_bounded) weight a pass by its measured cost per unit.
    weight: usize,
}

impl Pace {
    pub fn new(budget: usize) -> Self {
        assert!(budget > 0);
        Self {
            budget,
            left: budget,
            total: 0,
            weight: 1,
        }
    }

    /// Ticks per unit for the following charges; returns the previous
    /// weight. Only the bounded-step provers set a weight other than 1.
    pub(crate) fn set_weight(&mut self, weight: usize) -> usize {
        assert!(weight > 0);
        std::mem::replace(&mut self.weight, weight)
    }

    /// Ticks charged so far.
    pub fn charged(&self) -> usize {
        self.total
    }

    /// Ticks per poll.
    pub(crate) fn budget(&self) -> usize {
        self.budget
    }

    /// Charge ticks (public form of charge, for drivers that pad a job to
    /// its last poll).
    pub async fn spend(&mut self, ticks: usize) {
        self.charge(ticks).await
    }

    pub(crate) fn unlimited() -> Self {
        Self::new(usize::MAX)
    }

    pub(crate) async fn charge(&mut self, ticks: usize) {
        let mut ticks = ticks.checked_mul(self.weight).expect("tick overflow");
        self.total = self.total.saturating_add(ticks);
        poll_fn(|_| {
            if ticks > self.left {
                ticks -= self.left;
                self.left = self.budget;
                Poll::Pending
            } else {
                self.left -= ticks;
                Poll::Ready(())
            }
        })
        .await
    }
}

// The forward pass visits every layer for one time step at a time. In
// reverse we process a layer across all time steps, including any packed
// block reconstruction. Reserve a separate allowance for each end.
pub(crate) const FORWARD: usize = 256;
pub(crate) const COMMIT: usize = 16;
pub(crate) const FINISH: usize = 16;
impl crate::Machine {
    pub fn packed_ticks(&self, n: usize) -> usize {
        n.checked_mul(FORWARD + COMMIT + self.depth() + FINISH)
            .unwrap()
    }
}

pub(crate) fn now<T>(task: impl Future<Output = T>) -> T {
    match std::pin::pin!(task).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(v) => v,
        Poll::Pending => panic!("unlimited proof suspended"),
    }
}
