//! Math on `L` worms at once. Plain loops the compiler turns into SIMD.
pub type F<const L: usize> = [f32; L];

#[inline(always)]
pub fn map<const L: usize>(f: impl Fn(usize) -> f32) -> F<L> {
    let mut o = [0.0; L];
    for l in 0..L {
        o[l] = f(l);
    }
    o
}

/// a * b + c. Only fused where the CPU has it, since the fallback is a slow library call.
#[inline(always)]
pub fn ma(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(target_arch = "aarch64") { a.mul_add(b, c) } else { a * b + c }
}

#[inline(always)]
pub fn sin_cos(x: f32) -> (f32, f32) {
    let q = (x * std::f32::consts::FRAC_2_PI).round_ties_even();
    let r = ma(q, -1.570_796_4, x);
    let r2 = r * r;
    let s = r * ma(r2, ma(r2, ma(r2, -1.951_529_6e-4, 8.332_161e-3), -0.166_666_55), 1.0);
    let c = ma(r2, ma(r2, ma(r2, ma(r2, 2.443_315_7e-5, -1.388_731_6e-3), 4.166_664_6e-2), -0.5), 1.0);
    let k = q as i32;
    let (a, b) = if k & 1 == 0 { (s, c) } else { (c, s) };
    (if k & 2 == 0 { a } else { -a }, if (k + 1) & 2 == 0 { b } else { -b })
}

#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let x = x.clamp(-80.0, 80.0) * std::f32::consts::LOG2_E;
    let q = x.round_ties_even();
    let r = (x - q) * std::f32::consts::LN_2;
    let p = ma(r, ma(r, ma(r, ma(r, ma(r, 8.333_333e-3, 4.166_666_7e-2), 0.166_666_67), 0.5), 1.0), 1.0);
    p * f32::from_bits((((q as i32) + 127) << 23) as u32)
}

/// Transmitter release for a membrane level: 0 at rest far below, 1 far above, 0.5 at 0.
#[inline(always)]
pub fn release(x: f32) -> f32 {
    0.5 + 0.5 * x / (1.0 + x.abs())
}

#[derive(Clone)]
pub struct Noise<const L: usize>([u32; L]);

impl<const L: usize> Noise<L> {
    pub fn new(seed: u32) -> Self {
        let mut s = [0; L];
        let mut h = seed ^ 0x9e37_79b9;
        for v in &mut s {
            for _ in 0..3 {
                h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d).wrapping_add(0x9e37_79b9);
                h ^= h >> 12;
            }
            *v = h | 1;
        }
        Self(s)
    }

    /// Picks up where another stream stood, one state per lane.
    pub fn of(state: [u32; L]) -> Self {
        Self(state)
    }

    /// Uniform in [-1, 1).
    #[inline(always)]
    pub fn next(&mut self) -> F<L> {
        let mut o = [0.0; L];
        for l in 0..L {
            let mut v = self.0[l];
            v ^= v << 13;
            v ^= v >> 17;
            v ^= v << 5;
            self.0[l] = v;
            o[l] = (v as i32) as f32 * (1.0 / 2_147_483_648.0);
        }
        o
    }
}
