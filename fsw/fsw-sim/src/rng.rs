//! Deterministic noise.
//!
//! Hand-rolled rather than pulled from `rand` for one reason: a scenario that
//! fails must fail identically on every machine and every run, or the
//! native-versus-emulated comparison this whole project rests on becomes
//! "which run did you mean?". `rand`'s generators are reproducible given a
//! seed, but its distribution implementations are not contractually stable
//! across versions.
//!
//! PCG-XSH-RR, which is small, fast, and passes the statistical tests that
//! matter for sensor noise.

/// PCG32.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
    inc: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut r = Self {
            state: 0,
            inc: (seed << 1) | 1,
        };
        r.next_u32();
        r.state = r.state.wrapping_add(seed);
        r.next_u32();
        r
    }

    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Uniform in `[0, 1)`.
    pub fn uniform(&mut self) -> f64 {
        (self.next_u32() as f64) / (u32::MAX as f64 + 1.0)
    }

    /// Standard normal, Box-Muller.
    ///
    /// The polar form is rejected here in favour of the basic form because
    /// rejection sampling consumes a variable number of draws, which makes the
    /// stream position depend on the values drawn — and that makes a scenario's
    /// noise sequence change when an unrelated parameter changes.
    pub fn normal(&mut self) -> f64 {
        // Guard the log against exactly zero.
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Zero-mean normal with the given standard deviation.
    pub fn normal_scaled(&mut self, sigma: f64) -> f64 {
        self.normal() * sigma
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_gives_the_same_stream() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u32(), b.next_u32());
        }
    }

    #[test]
    fn different_seeds_diverge() {
        let mut a = Rng::new(1);
        let mut b = Rng::new(2);
        assert_ne!(a.next_u32(), b.next_u32());
    }

    #[test]
    fn normal_has_roughly_the_right_moments() {
        let mut r = Rng::new(7);
        let n = 200_000;
        let mut sum = 0.0;
        let mut sq = 0.0;
        for _ in 0..n {
            let x = r.normal();
            sum += x;
            sq += x * x;
        }
        let mean = sum / n as f64;
        let var = sq / n as f64 - mean * mean;
        assert!(mean.abs() < 0.02, "mean {mean}");
        assert!((var - 1.0).abs() < 0.03, "variance {var}");
    }
}
