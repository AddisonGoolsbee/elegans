//! The brain step run backwards, and the way from slopes of its weights to slopes of the genes.
use super::*;

/// Slope of the loss along every weight of a `Brain`, kept apart for each worm.
pub struct Slopes<const L: usize> {
    input: Vec<[F<L>; 2]>,
    bias: Vec<F<L>>,
    hold: Vec<F<L>>,
    fatigue: Vec<F<L>>,
    rest: Vec<F<L>>,
    rate: Vec<F<L>>,
    jitter: Vec<F<L>>,
    decay: Vec<F<L>>,
    muscle: Vec<[F<L>; 2]>,
    organ: Vec<F<L>>,
    organ_bias: [F<L>; 3],
    mood: Vec<[F<L>; 2]>,
    sense: Vec<F<L>>,
    feel: Vec<F<L>>,
    pub adapt: [F<L>; 3],
}

impl<const L: usize> Slopes<L> {
    pub fn new(b: &Brain) -> Self {
        let z = [0.0; L];
        let n = vec![z; NEURONS];
        Self {
            input: vec![[z; 2]; b.input.len()],
            bias: n.clone(),
            hold: n.clone(),
            fatigue: n.clone(),
            rest: n.clone(),
            rate: n.clone(),
            jitter: n.clone(),
            decay: n,
            muscle: vec![[z; 2]; b.muscle.len()],
            organ: vec![z; b.organ.len()],
            organ_bias: [z; 3],
            mood: vec![[z; 2]; b.mood.len()],
            sense: vec![z; b.sense.len()],
            feel: vec![z; b.feel.len()],
            adapt: [z; 3],
        }
    }
}

/// How the loss changes with each part of the mind's state.
#[derive(Clone)]
pub struct Want<const L: usize> {
    pub level: [F<L>; NEURONS],
    pub muscle: [F<L>; MUSCLES],
    pub organ: [F<L>; 3],
    pub chemical: [F<L>; POOLS.next_power_of_two()],
    mood: [F<L>; NEURONS],
    tired: [F<L>; NEURONS],
}

impl<const L: usize> Default for Want<L> {
    fn default() -> Self {
        let z = [0.0; L];
        Self {
            level: [z; NEURONS],
            muscle: [z; MUSCLES],
            organ: [z; 3],
            chemical: [z; POOLS.next_power_of_two()],
            mood: [z; NEURONS],
            tired: [z; NEURONS],
        }
    }
}

impl<const L: usize> Mind<L> {
    pub fn tired(&self) -> [F<L>; NEURONS] {
        *self.tired
    }
}

pub struct View<'a, const L: usize> {
    pub tired: &'a [F<L>; NEURONS],
    pub level: &'a [F<L>; NEURONS],
    pub muscle: &'a [F<L>; MUSCLES],
    pub organ: &'a [F<L>; 3],
    pub chemical: &'a [F<L>; POOLS.next_power_of_two()],
}

/// Signals change little in 10 ms, so weights only look at every fourth step.
const LOOK_EVERY: u32 = 4;

#[inline(always)]
fn spread<const L: usize, const N: usize>(
    edges: &[[(u32, f32); 2]], slope: &mut [[F<L>; 2]], want: &F<L>, from: &[F<L>; N], out: &mut [F<L>; N], look: bool,
) {
    const { assert!(N.is_power_of_two()) };
    let want = *want;
    for &(j, w) in edges.as_flattened() {
        let out = &mut out[j as usize % N];
        for l in 0..L {
            out[l] = ma(w, want[l], out[l]);
        }
    }
    if look {
        let want: F<L> = map(|l| LOOK_EVERY as f32 * want[l]);
        for (&(j, _), s) in edges.as_flattened().iter().zip(slope.as_flattened_mut()) {
            let from = &from[j as usize % N];
            for l in 0..L {
                s[l] = ma(want[l], from[l], s[l]);
            }
        }
    }
}

impl<const L: usize> Want<L> {
    /// Adds what the loss wants of the pull and tension at each joint to the muscles that make them.
    pub fn pull(&mut self, pull: &[F<L>; JOINTS], tension: &[F<L>; JOINTS]) {
        for i in 0..JOINTS {
            for l in 0..L {
                let (p, t) = (0.5 * pull[i][l], 0.25 * tension[i][l]);
                self.muscle[i][l] += t + p;
                self.muscle[24 + i][l] += t + p;
                if i < 23 {
                    self.muscle[48 + i][l] += t - p;
                    self.muscle[71 + i][l] += t - p;
                } else {
                    self.muscle[71 + i][l] += 2.0 * (t - p);
                }
            }
        }
    }

    /// One step back. Returns what the loss wants of the senses and of the curvature they came with.
    #[inline(always)]
    pub fn back(
        &mut self, b: &Brain, was: &View<L>, now: &View<L>, senses: &[F<L>; SENSES], curvature: &[F<L>; JOINTS],
        noise: &mut Noise<L>, tick: u32, slopes: &mut Slopes<L>,
    ) -> ([F<L>; SENSES], [F<L>; JOINTS]) {
        let look = tick % LOOK_EVERY == 0;
        let mut from = [[0.0f32; L]; 2 * SLOTS];
        let mut out = [[0.0f32; L]; 2 * SLOTS];
        for i in 0..NEURONS {
            from[i] = map(|l| release(was.level[i][l]));
            from[SLOTS + i] = was.level[i];
        }
        for m in 0..MUSCLES {
            let a = DT / MUSCLE_TAU;
            let want: F<L> = map(|l| {
                let goal = was.muscle[m][l] + (now.muscle[m][l] - was.muscle[m][l]) / a;
                if (1e-4..1.0 - 1e-4).contains(&goal) { a * self.muscle[m][l] } else { 0.0 }
            });
            let r = b.muscle_start[m] as usize..b.muscle_start[m + 1] as usize;
            spread(&b.muscle[r.clone()], &mut slopes.muscle[r], &want, &from, &mut out, look);
            for l in 0..L {
                self.muscle[m][l] *= 1.0 - a;
            }
        }
        let mut work = [[0.0f32; L]; 3];
        for &(i, o, w) in &b.organ {
            for l in 0..L {
                work[o as usize][l] += w * (from[i as usize][l] - 0.5);
            }
        }
        for o in 0..3 {
            let a = DT / 0.3;
            for l in 0..L {
                let x = 2.0 * (work[o][l] + b.organ_bias[o]);
                work[o][l] = a * self.organ[o][l] / (1.0 + x.abs()).powi(2);
                slopes.organ_bias[o][l] += work[o][l];
                self.organ[o][l] *= 1.0 - a;
            }
        }
        for (e, &(i, o, w)) in b.organ.iter().enumerate() {
            for l in 0..L {
                out[i as usize][l] += w * work[o as usize][l];
                slopes.organ[e][l] += work[o as usize][l] * (from[i as usize][l] - 0.5);
            }
        }

        let mut drive = [[0.0f32; L]; NEURONS];
        for i in 0..NEURONS {
            let n = noise.next();
            // Read once out here, or the compiler won't turn the loop into SIMD.
            let (rate, decay, jitter) = (b.rate[i], b.decay[i], b.jitter[i]);
            let (hold, fatigue, rest) = (b.hold[i], b.fatigue[i], b.rest[i]);
            let (level, old, new, fire, spare) = (self.level[i], was.level[i], now.level[i], from[i], was.tired[i]);
            let (tired, mood, d) = (&mut self.tired[i], &mut self.mood[i], &mut drive[i]);
            let [bias_s, hold_s, rate_s, decay_s] = [&mut slopes.bias, &mut slopes.hold, &mut slopes.rate, &mut slopes.decay].map(|s| &mut s[i]);
            let [jitter_s, fatigue_s, rest_s] = [&mut slopes.jitter, &mut slopes.fatigue, &mut slopes.rest].map(|s| &mut s[i]);
            let [out_fire, out_level] = out.get_disjoint_mut([i, SLOTS + i]).unwrap();
            for l in 0..L {
                let grown = (new[l] - jitter * n[l]) / decay;
                let t = tired[l];
                d[l] = level[l] * decay * rate;
                mood[l] += d[l];
                bias_s[l] += d[l];
                hold_s[l] += d[l] * fire[l];
                rate_s[l] += level[l] * decay * ((grown - old[l]) / rate);
                decay_s[l] += level[l] * grown;
                jitter_s[l] += level[l] * n[l];
                fatigue_s[l] -= d[l] * (spare[l] - 0.5);
                rest_s[l] += t * (fire[l] - spare[l]);
                tired[l] = t * (1.0 - rest) - fatigue * d[l];
                out_fire[l] += hold * d[l] + rest * t;
                out_level[l] += level[l] * decay;
            }
            let r = b.input_start[i] as usize..b.input_start[i + 1] as usize;
            spread(&b.input[r.clone()], &mut slopes.input[r], &drive[i], &from, &mut out, look);
        }
        if tick % MOOD_EVERY == 0 {
            for i in 0..NEURONS {
                let r = b.mood_start[i] as usize..b.mood_start[i + 1] as usize;
                spread(&b.mood[r.clone()], &mut slopes.mood[r], &self.mood[i], now.chemical, &mut self.chemical, tick % (MOOD_EVERY * LOOK_EVERY) == 0);
            }
            self.mood = [[0.0; L]; NEURONS];
            let mut pool = [[0.0f32; L]; POOLS];
            for m in 0..POOLS {
                let a = DT * MOOD_EVERY as f32 / if m < AMINES { AMINE_TAU } else { PEPTIDE_TAU };
                pool[m] = map(|l| a * self.chemical[m][l]);
                for l in 0..L {
                    self.chemical[m][l] *= 1.0 - a;
                }
            }
            for &(m, i, w) in &b.amine_from {
                for l in 0..L {
                    out[i as usize][l] += w * pool[m as usize][l];
                }
            }
        }
        let mut sense = [[0.0f32; L]; SENSES];
        for (e, &(s, i, w)) in b.sense.iter().enumerate() {
            for l in 0..L {
                sense[s as usize][l] += w * drive[i as usize][l];
                slopes.sense[e][l] += drive[i as usize][l] * senses[s as usize][l];
            }
        }
        let mut bend = [[0.0f32; L]; JOINTS];
        for (e, &(i, lo, hi, w)) in b.feel.iter().enumerate() {
            for j in lo as usize..=hi as usize {
                for l in 0..L {
                    bend[j][l] += w * drive[i as usize][l];
                    slopes.feel[e][l] += drive[i as usize][l] * curvature[j][l];
                }
            }
        }
        for i in 0..NEURONS {
            for l in 0..L {
                let x = 1.0 + was.level[i][l].abs();
                self.level[i][l] = out[SLOTS + i][l] + out[i][l] * 0.5 / (x * x);
            }
        }
        (sense, bend)
    }
}

impl Anatomy {
    /// Slopes along the genes from slopes along the weights `compile` made of them.
    pub fn gene_slopes<const L: usize>(&self, g: &[f32], b: &Brain, s: &Slopes<L>) -> Vec<F<L>> {
        let at = self.at;
        let mut out = vec![[0.0f32; L]; at.len];
        let mut add = |k: usize, w: f32, d: &F<L>| {
            for l in 0..L {
                out[k][l] += w * d[l];
            }
        };
        let grow = |v: f32| if (-4.0..3.0).contains(&v) { v.exp() } else { 0.0 };
        let next = |used: &mut Vec<usize>, start: &[u32], i: usize| {
            used[i] += 1;
            (start[i] as usize + (used[i] - 1) / 2, (used[i] - 1) % 2)
        };
        let mut used = vec![0; NEURONS];
        for (k, e) in self.data.chemical.iter().enumerate() {
            let (n, h) = next(&mut used, &b.input_start, e.1);
            let p = at.synapse + self.pair[k];
            add(p, self.share[k] * if e.3 == 0.0 { 1.0 } else { e.3 * grow(g[p]) }, &s.input[n][h]);
        }
        for (k, e) in self.data.gap.iter().enumerate() {
            let p = at.gap + self.gap_pair[k];
            let w = self.gap_share[k] * grow(g[p]);
            for i in [e.0, e.1] {
                let (n, h) = next(&mut used, &b.input_start, i);
                add(p, w, &s.input[n][h]);
                add(p, -w * b.rate[i] * b.decay[i] * b.decay[i], &s.decay[i]);
            }
        }
        for i in 0..NEURONS {
            let c = self.class[i];
            add(at.bias + c, 1.0, &s.bias[i]);
            add(at.hold + c, 1.0, &s.hold[i]);
            add(at.hold + c, -0.5, &s.bias[i]);
            // Passed on below zero too, so a tireless neuron can learn to tire.
            add(at.fatigue + c, 1.0, &s.fatigue[i]);
            if (-2.0..3.5).contains(&g[at.rest + c]) {
                add(at.rest + c, -b.rest[i], &s.rest[i]);
            }
            if (-1.2..3.0).contains(&g[at.tau + c]) {
                add(at.tau + c, -b.rate[i], &s.rate[i]);
                add(at.tau + c, -0.5 * b.jitter[i], &s.jitter[i]);
                add(at.tau + c, b.decay[i] * (1.0 - b.decay[i]), &s.decay[i]);
            }
        }
        let mut used = vec![0; MUSCLES];
        for (k, e) in self.data.neuromuscular.iter().enumerate() {
            let (n, h) = next(&mut used, &b.muscle_start, e.1);
            let p = at.muscle + self.class[e.0];
            add(p, self.muscle_share[k] * e.3 * grow(g[p]), &s.muscle[n][h]);
        }
        for o in 0..ORGANS.len() {
            add(at.organ_bias + o, 1.0, &s.organ_bias[o]);
        }
        let live = |p: usize| if (-4.0..3.0).contains(&g[p]) { 1.0 } else { 0.0 };
        for (e, (i, organ, _)) in self.data.organs.iter().enumerate() {
            let o = ORGANS.iter().position(|x| x == organ).unwrap();
            let p = at.organ + self.class[*i] * ORGANS.len() + o;
            add(p, b.organ[e].2 * live(p), &s.organ[e]);
        }
        let mut used = vec![0; NEURONS];
        for (k, a) in self.data.amines.iter().enumerate() {
            let p = at.amine + k;
            for &i in &a.to {
                let (n, h) = next(&mut used, &b.mood_start, i);
                add(p, b.mood[n][h].1 * live(p), &s.mood[n][h]);
            }
        }
        for (k, a) in self.data.peptides.iter().enumerate() {
            for &i in &a.to {
                let (n, h) = next(&mut used, &b.mood_start, i);
                add(at.peptide + k, 1.0, &s.mood[n][h]);
            }
        }
        for (e, x) in b.sense.iter().enumerate() {
            let p = at.sense + x.0 as usize;
            add(p, x.2 * live(p), &s.sense[e]);
        }
        let mut e = 0;
        for (k, (dorsal, ventral, _, _)) in FEEL.iter().enumerate() {
            for n in self.neurons.iter().filter(|n| n.row.is_some()) {
                let side = match &n.name {
                    x if x.starts_with(dorsal) => 1.0,
                    x if x.starts_with(ventral) => -1.0,
                    _ => continue,
                };
                let (_, lo, hi, _) = b.feel[e];
                add(at.feel + k, side / (8.0 * (hi - lo + 1) as f32), &s.feel[e]);
                e += 1;
            }
        }
        assert_eq!(e, b.feel.len());
        for i in 0..3 {
            let p = at.adapt + i;
            add(p, if (-2.0..2.0).contains(&g[p]) { -b.adapt[i] } else { 0.0 }, &s.adapt[i]);
        }
        out
    }
}
