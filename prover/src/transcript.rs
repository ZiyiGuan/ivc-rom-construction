//! Little-endian native proof frames. No proof field is reduced on input.
use crate::*;
use sha2::{Digest, Sha256};
pub type Hash = [u8; 32];
pub type Res<T> = Result<T, &'static str>;
pub(crate) const PROTOCOL: u64 = 0x01373154524f4853;
pub fn words(xs: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 8);
    for x in xs {
        out.extend(x.to_le_bytes())
    }
    out
}
pub fn fields(xs: &[E]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * EXT_BYTES);
    for x in xs {
        out.extend(x.bytes())
    }
    out
}
pub fn hash(data: &[u8]) -> Hash {
    #[cfg(feature = "meter")]
    crate::meter::count(&crate::meter::HASH);
    Sha256::digest(data).into()
}
pub fn digest(parts: &[&[u8]]) -> Hash {
    #[cfg(feature = "meter")]
    crate::meter::count(&crate::meter::HASH);
    let mut s = Sha256::new();
    for p in parts {
        s.update(p)
    }
    s.finalize().into()
}
pub struct Reader<'a> {
    pub data: &'a [u8],
    pub pos: usize,
}
impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    pub fn left(&self) -> usize {
        self.data.len() - self.pos
    }
    pub fn take(&mut self, n: usize) -> Res<&'a [u8]> {
        if n > self.left() {
            return Err("truncated proof");
        }
        let p = self.pos;
        self.pos += n;
        Ok(&self.data[p..self.pos])
    }
    pub fn hash(&mut self) -> Res<Hash> {
        Ok(self.take(32)?.try_into().unwrap())
    }
    pub fn scalar(&mut self) -> Res<u64> {
        let x = u64::from_le_bytes(self.take(8)?.try_into().unwrap());
        if x >= MOD {
            Err("noncanonical word")
        } else {
            Ok(x)
        }
    }
    /// DEG canonical little-endian words in polynomial order.
    pub fn ext(&mut self) -> Res<E> {
        let mut coeffs = [0; DEG];
        for x in &mut coeffs {
            *x = self.scalar()?;
        }
        Ok(E::from_coeffs(coeffs))
    }
    pub fn fields(&mut self, n: usize) -> Res<Vec<E>> {
        (0..n).map(|_| self.ext()).collect()
    }
    pub fn state(&mut self, n: usize) -> Res<Vec<u64>> {
        (0..n).map(|_| self.scalar()).collect()
    }
}
#[derive(Clone, Debug)]
pub struct Coins {
    pub state: Hash,
}
impl Coins {
    pub fn new(data: &[u8]) -> Self {
        Self {
            state: digest(&[&words(&[PROTOCOL, 1, data.len() as u64]), data]),
        }
    }
    pub fn bind(&mut self, tag: u64, data: &[u8]) {
        self.state = digest(&[
            &words(&[PROTOCOL, 2, tag, data.len() as u64]),
            &self.state,
            data,
        ])
    }
    pub fn expand(&self, role: u64, lane: usize, index: usize) -> Hash {
        // Roles 1 and 2 are the initializer and binding classes; an
        // expansion never shares their input layout.
        assert!(role >= 3, "expansion role {role} is reserved");
        digest(&[
            &words(&[PROTOCOL, role, lane as u64, index as u64]),
            &self.state,
        ])
    }
    pub fn bits(&self, lane: usize) -> Hash {
        self.expand(4, lane, 0)
    }
    pub fn scalar(&self, lane: usize) -> E {
        let mut x = [0u64; 8];
        for j in 0..2 {
            for (i, chunk) in self.expand(3, lane, j).chunks_exact(8).enumerate() {
                x[4 * j + i] = u64::from_le_bytes(chunk.try_into().unwrap());
            }
        }
        reduce_cells(x)
    }
    pub fn positions(&self, n: usize, u: usize) -> Vec<usize> {
        let pick = |i: usize, m: usize| {
            let a = self.expand(5, u, i);
            if m.is_power_of_two() {
                (u64::from_le_bytes(a[..8].try_into().unwrap()) as usize) & (m - 1)
            } else {
                a.chunks_exact(8).rev().fold(0u128, |r, b| {
                    ((r << 64) | u64::from_le_bytes(b.try_into().unwrap()) as u128) % (m as u128)
                }) as usize
            }
        };
        if u == 1 {
            return vec![pick(0, n)];
        }
        let cut = u.next_power_of_two();
        let h = cut / 2;
        let w = n / cut;
        let mut ids = Vec::with_capacity(u);
        for i in 0..h {
            let x = pick(i, 2 * w);
            ids.push(
                ((i * 2 + (x & 1)).reverse_bits() >> (usize::BITS as usize - lg(cut)))
                    | (x / 2 * cut),
            );
        }
        let mut rem: Vec<_> = (0..h).collect();
        for i in h..u {
            let x = pick(i, rem.len() * w);
            let parent = rem.swap_remove(x / w);
            ids.push(((ids[parent] & (cut - 1)) ^ h) | (x % w * cut));
        }
        ids
    }
    pub fn send(&mut self, dst: &mut Vec<u8>, tag: u64, msg: &[E]) {
        let start = dst.len();
        for x in msg {
            dst.extend(x.bytes())
        }
        self.bind(tag, &dst[start..]);
    }
    pub fn recv(&mut self, src: &mut Reader<'_>, tag: u64, n: usize) -> Res<Vec<E>> {
        let p = src.pos;
        let a = src.fields(n)?;
        self.bind(tag, &src.data[p..src.pos]);
        Ok(a)
    }
}
/// Two 256-bit cells as one little-endian 512-bit integer x (words in
/// x[0..8], least significant first), reduced modulo p^DEG: the element's
/// coefficients are the DEG lowest base-p digits of x.
pub(crate) fn reduce_cells(mut x: [u64; 8]) -> E {
    E::from_coeffs(std::array::from_fn(|_| {
        let mut r = 0u128;
        for digit in x.iter_mut().rev() {
            r = (r << 64) | *digit as u128;
            *digit = (r / MOD as u128) as u64;
            r %= MOD as u128;
        }
        r as u64
    }))
}
/// The installed prefix of the original SHA-256 call. The two variable
/// states finish the statement exactly as in the uninstalled protocol.
pub(crate) fn initial(header: &[u8], g: usize) -> Sha256 {
    let mut h = Sha256::new();
    h.update(words(&[PROTOCOL, 1, (header.len() + 16 * g) as u64]));
    h.update(header);
    h
}
/// Header version 6: the initializer input is the header, then the
/// 8-byte span start s, then the two padded states. Only the header prefix
/// is cached; s and both states finish the same single call.
pub(crate) fn initial_spans(header: &[u8], g: usize) -> Sha256 {
    let mut h = Sha256::new();
    h.update(words(&[PROTOCOL, 1, (header.len() + 8 + 16 * g) as u64]));
    h.update(header);
    h
}
/// Reserved frame word of claim queries, "SHORT17\x05".
pub const CLAIM: u64 = 0x05373154524f4853;
/// Binding tag of a claim digest in the joint transcript.
pub const T_CLAIM: u64 = 0x434C41494D000001;
/// Claim query c = H(LE64(CLAIM) || LE64(32) || sigma): a 48-byte input in
/// its own syntactic class. Nothing chains from its output.
pub fn claim(sigma: &Hash) -> Hash {
    let mut input = [0u8; 48];
    input[..8].copy_from_slice(&CLAIM.to_le_bytes());
    input[8..16].copy_from_slice(&32u64.to_le_bytes());
    input[16..].copy_from_slice(sigma);
    hash(&input)
}
