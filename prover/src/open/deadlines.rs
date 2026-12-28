//! Dense prototype for a sequence of messages with distinct commitment
//! deadlines and one final linear query. Independent roots, shared block
//! sumcheck, one terminal polynomial, shared evaluation positions.
//! This module is separate from the endpoint protocol.
use super::*;

pub struct Deadlines {
    plans: Vec<Plan>,
    padded: Plan,
    cells: usize,
}

impl Deadlines {
    /// Each message contains `blocks` contiguous blocks of length `l`.
    /// `b` is the raw expansion and `u` the number of positions.
    pub fn new(count: usize, blocks: usize, l: usize, b: usize, u: usize) -> Self {
        assert!((1..=1 << 24).contains(&count));
        Self::with_blocks(&vec![blocks; count], l, b, u)
    }

    /// The list of block counts is public. Pad the concatenation with
    /// implicit zero blocks only at the final sumcheck.
    pub fn with_blocks(blocks: &[usize], l: usize, b: usize, u: usize) -> Self {
        assert!(!blocks.is_empty() && blocks.iter().all(|&h| h > 0));
        assert!(
            l.is_power_of_two()
                && l >= 2
                && b.is_power_of_two()
                && b >= 4
                && l <= (1usize << 32) / b
        );
        assert!((1..=(l * b).min(4096)).contains(&u));
        let total = blocks
            .iter()
            .try_fold(0usize, |a, &h| a.checked_add(h))
            .unwrap();
        assert!(total <= 1 << 24 && total <= (1usize << 40) / l);
        let shape = |n| Plan {
            n,
            g: l,
            l,
            b,
            u,
            layers: vec![],
        };
        // The block rounds use the zero-switch sampler of block_coin.
        quadpack_field(&shape(1));
        Self {
            plans: blocks.iter().copied().map(shape).collect(),
            padded: shape(total.next_power_of_two()),
            cells: total * l,
        }
    }

    pub fn proof_bytes(&self) -> usize {
        let a = &self.padded;
        let per = 32 + auth::siblings(a.l * a.b, a.u);
        self.plans.len() * per + 8 * a.u * (self.cells / a.l) + EXT_BYTES * (2 * lg(a.n) + a.l)
    }

    fn begin(&self, context: &[u8]) -> Coins {
        let a = &self.padded;
        let mut coins = Coins::new(b"short17-multiple-deadlines-v1");
        let mut shape = vec![a.l as u64, a.b as u64, a.u as u64, self.plans.len() as u64];
        shape.extend(self.plans.iter().map(|p| p.n as u64));
        coins.bind(1, &words(&shape));
        coins.bind(2, context);
        coins
    }

    fn root(coins: &mut Coins, root: Hash) -> E {
        coins.bind(3, &root);
        coins.scalar(0)
    }

    fn query(coins: &mut Coins, weights: &[E], target: E) {
        coins.bind(4, &fields(weights));
        coins.bind(5, &target.bytes());
    }

    /// `message(i, prior)` sees exactly the challenges of the preceding
    /// roots. The public query function returns weights in message order.
    /// Return the resulting scalar and a proof. A surrounding protocol
    /// must decide which scalar to accept and bind its statement in context.
    pub fn prove(
        &self,
        context: &[u8],
        mut message: impl FnMut(usize, &[E]) -> Vec<u64>,
        weights: impl FnOnce(&[E]) -> Vec<E>,
    ) -> (E, Vec<u8>) {
        let a = &self.padded;
        let mut coins = self.begin(context);
        let mut challenges = Vec::new();
        let mut data = Vec::with_capacity(a.n * a.l);
        let mut dst = Vec::with_capacity(self.proof_bytes());
        for (i, p) in self.plans.iter().enumerate() {
            let msg = message(i, &challenges);
            assert!(msg.len() == p.n * p.l && msg.iter().all(|&x| x < MOD));
            let root = commit(p, &msg);
            dst.extend(root);
            challenges.push(Self::root(&mut coins, root));
            data.extend(msg);
        }
        let mut w = weights(&challenges);
        assert_eq!(w.len(), self.cells);
        let target = local::weighted(&w, &data);
        Self::query(&mut coins, &w, target);
        data.resize(a.n * a.l, 0);
        w.resize(data.len(), E::ZERO);
        // Reuse the full joint prover through the terminal polynomial.
        // Only the raw openings are per-message. No concatenated root.
        let job = Pending::dense(a, &data, w, target, coins);
        assert!(job.phase == Phase::RawOpen);
        dst.extend(job.dst);
        let mut start = 0;
        for p in &self.plans {
            let end = start + p.n * p.l;
            write_open(&mut dst, original(p, &data[start..end], &job.raw_ids), 0);
            start = end;
        }
        assert_eq!(dst.len(), self.proof_bytes());
        (target, dst)
    }

    /// Return the root challenges only after checking the scalar, terminal
    /// polynomial and every authentication path. This dense verifier reads
    /// the entire query vector. No switch layer or wiring proof is used.
    pub fn verify(
        &self,
        context: &[u8],
        mut target: E,
        proof: &[u8],
        weights: impl FnOnce(&[E]) -> Vec<E>,
    ) -> Res<Vec<E>> {
        if proof.len() != self.proof_bytes() {
            return Err("deadline proof length");
        }
        let a = &self.padded;
        let mut coins = self.begin(context);
        let mut src = Reader::new(proof);
        let mut roots = Vec::new();
        let mut challenges = Vec::new();
        for _ in &self.plans {
            let root = src.hash()?;
            roots.push(root);
            challenges.push(Self::root(&mut coins, root));
        }
        let w = weights(&challenges);
        if w.len() != self.cells {
            return Err("deadline weight length");
        }
        Self::query(&mut coins, &w, target);
        let mut z = Vec::new();
        for _ in 0..lg(a.n) {
            let msg = coins.recv(&mut src, 105, 2)?;
            let x = block_coin(&coins, &z, true);
            target = ((x - E::ONE) * msg[1] + target - msg[0] - msg[0]) * x + msg[0];
            z.push(x);
        }
        let mix = basis(&z);
        let f = coins.recv(&mut src, tag(0, 4), a.l)?;
        // Zero-padded blocks have no contribution to the dual vector.
        let expected: E = w
            .chunks_exact(a.l)
            .zip(&mix)
            .map(|(v, &s)| s * dot(v, &f))
            .sum();
        if expected != target {
            return Err("deadline inner product");
        }
        let n = a.l * a.b;
        let ids = coins.positions(n, a.u);
        let omega = rootof(n);
        let mut residual: Vec<_> = ids
            .iter()
            .map(|&j| eval(&f, E::from(power(omega, j))))
            .collect();
        let mut start = 0;
        for (p, root) in self.plans.iter().zip(roots) {
            let end = start + p.n;
            let vals = read_values(
                p,
                &mix[start..end],
                root,
                0,
                n,
                &ids,
                E::ZERO,
                None,
                &mut src,
                Trees::default(),
            )?;
            for (r, v) in residual.iter_mut().zip(vals) {
                *r -= v;
            }
            start = end;
        }
        if src.left() != 0 || residual.iter().any(|&x| x != E::ZERO) {
            return Err("deadline evaluation");
        }
        Ok(challenges)
    }
}

// Deadlines uses the zero-switch block sampler: quartic field only.
#[cfg(all(test, not(feature = "cubic")))]
mod tests {
    use super::*;

    #[test]
    fn valid_authentication_does_not_replace_the_mixed_evaluation_check() {
        // Zero weights leave the entire terminal polynomial unconstrained
        // by the scalar equation. Commit to three real messages and feed
        // the dense sumcheck a different last message. Supply genuine
        // paths for every root at the resulting positions.
        let d = Deadlines::new(3, 1, 4, 4, 16);
        let rows = [vec![1; 4], vec![2; 4], vec![3; 4]];
        let mut dst = Vec::new();
        let mut coins = d.begin(b"mixed");
        for (p, row) in d.plans.iter().zip(&rows) {
            let root = commit(p, row);
            dst.extend(root);
            Deadlines::root(&mut coins, root);
        }
        Deadlines::query(&mut coins, &[E::ZERO; 12], E::ZERO);
        let mut fake = rows.concat();
        fake[8] += 1;
        fake.resize(16, 0);
        let job = Pending::dense(&d.padded, &fake, vec![E::ZERO; 16], E::ZERO, coins);
        dst.extend(job.dst);
        for (p, row) in d.plans.iter().zip(&rows) {
            write_open(&mut dst, original(p, row, &job.raw_ids), 0);
        }
        assert_eq!(
            d.verify(b"mixed", E::ZERO, &dst, |_| vec![E::ZERO; 12]),
            Err("deadline evaluation")
        );
    }
}
