//! All 302 neurons with their published wiring. Evolution sets strengths, never connections.
use crate::body::JOINTS;
use crate::lanes::{F, Noise, ma, map, release};
use crate::life::KNOWN;
use serde::Deserialize;
use std::collections::HashMap;

#[cfg(not(target_arch = "wasm32"))]
pub mod learn;

pub const NEURONS: usize = 302;
/// Neuron arrays are padded to a power of two so a masked index never needs a bounds check.
const SLOTS: usize = 512;
pub const MUSCLES: usize = 95;
pub const DT: f32 = 0.01;

/// Total input a neuron gets from all its synapses at strength 1.
const DRIVE: f32 = 6.0;
const COUPLING: f32 = 1.0;
/// Gives an isolated neuron a standard deviation of about 0.2.
const NOISE: f32 = 0.5;
const MUSCLE_DRIVE: f32 = 3.0;
const MUSCLE_TONE: f32 = 0.3;
const MUSCLE_TAU: f32 = 0.1;
const AMINE_TAU: f32 = 2.0;
const PEPTIDE_TAU: f32 = 10.0;
/// Chemicals drift slowly, so their effect is refreshed every few steps.
const MOOD_EVERY: u32 = 10;

#[derive(Deserialize)]
struct Data {
    version: u32,
    neurons: Vec<Neuron>,
    muscles: Vec<String>,
    chemical: Vec<(usize, usize, f32, f32)>,
    gap: Vec<(usize, usize, f32)>,
    neuromuscular: Vec<(usize, usize, f32, f32)>,
    organs: Vec<(usize, String, f32)>,
    amines: Vec<Amine>,
    peptides: Vec<Amine>,
}

#[derive(Deserialize, Clone)]
pub struct Neuron {
    pub name: String,
    pub class: String,
    pub transmitter: String,
    pub kind: String,
    pub row: Option<f32>,
}

#[derive(Deserialize)]
struct Amine {
    amine: String,
    receptor: String,
    from: Vec<usize>,
    to: Vec<usize>,
}

/// What the world can tell the worm, and which neurons it tells.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub enum Sense {
    SaltUp,
    SaltDown,
    OdorUp,
    OdorDown,
    FoodSmell,
    Repellent,
    TailRepellent,
    Warming,
    Oxygen,
    OxygenDrop,
    Nose,
    FrontTouch,
    BackTouch,
    Lawn,
    Swallow,
    Stretch,
    GutClock,
    Hunger,
    Fed,
}
pub const SENSES: usize = 19;

/// Senses switched on so far.
pub const AWAKE: [Sense; 7] = [
    Sense::SaltUp,
    Sense::SaltDown,
    Sense::Stretch,
    Sense::Repellent,
    Sense::TailRepellent,
    Sense::FrontTouch,
    Sense::BackTouch,
];

const RECEPTORS: [(Sense, &[&str]); SENSES] = [
    (Sense::SaltUp, &["ASEL"]),
    (Sense::SaltDown, &["ASER"]),
    (Sense::OdorUp, &["AWAL", "AWAR"]),
    (Sense::OdorDown, &["AWCL", "AWCR"]),
    (Sense::FoodSmell, &["ASIL", "ASIR", "ASJL", "ASJR", "ASKL", "ASKR", "ASGL", "ASGR", "ADFL", "ADFR"]),
    (Sense::Repellent, &["ASHL", "ASHR", "ADLL", "ADLR", "AWBL", "AWBR"]),
    (Sense::TailRepellent, &["PHAL", "PHAR", "PHBL", "PHBR"]),
    (Sense::Warming, &["AFDL", "AFDR"]),
    (Sense::Oxygen, &["URXL", "URXR", "AQR", "PQR"]),
    (Sense::OxygenDrop, &["BAGL", "BAGR"]),
    (
        Sense::Nose,
        &[
            "FLPL", "FLPR", "OLQDL", "OLQDR", "OLQVL", "OLQVR", "IL1L", "IL1R", "IL1DL", "IL1DR", "IL1VL",
            "IL1VR", "ASHL", "ASHR",
        ],
    ),
    (Sense::FrontTouch, &["ALML", "ALMR", "AVM"]),
    (Sense::BackTouch, &["PLML", "PLMR"]),
    (Sense::Lawn, &["CEPDL", "CEPDR", "CEPVL", "CEPVR", "ADEL", "ADER", "PDEL", "PDER"]),
    (Sense::Swallow, &["NSML", "NSMR"]),
    (Sense::Stretch, &["DVA", "PVDL", "PVDR"]),
    (Sense::GutClock, &["AVL", "DVB"]),
    // RIC releases octopamine in starved worms. ASI signals that the worm is full.
    (Sense::Hunger, &["RICL", "RICR"]),
    (Sense::Fed, &["ASIL", "ASIR"]),
];

/// Motor neurons that feel the body bend: dorsal and ventral name prefixes, joints they feel
/// relative to their own row, starting gain.
const FEEL: [(&str, &str, Reach, f32); 7] = [
    ("DB", "VB", Reach::Ahead, 3.0),
    ("DA", "VA", Reach::Behind, 3.0),
    ("AS", "-", Reach::Behind, 1.0),
    ("SMDD", "SMDV", Reach::Head, -3.0),
    ("RMDD", "RMDV", Reach::Head, -3.0),
    ("SMBD", "SMBV", Reach::Head, -1.0),
    ("RMED", "RMEV", Reach::Head, 0.0),
];

#[derive(Clone, Copy)]
enum Reach {
    Ahead,
    Behind,
    Head,
}
const REACH: f32 = 6.0;

/// Known action of each amine receptor.
fn receptor_sign(r: &str) -> f32 {
    match r {
        "dop-1" | "dop-4" | "ser-1" | "ser-5" | "ser-7" | "ser-3" | "ser-6" => 1.0,
        "dop-2" | "dop-3" | "lgc-53" | "mod-1" | "ser-4" | "lgc-55" | "ser-2" | "tyra-2" | "tyra-3" | "octr-1" => -1.0,
        _ => panic!("no sign for {r}"),
    }
}

/// Chemicals that spread through the body instead of crossing a synapse.
/// Amines some real worms can't make. All three kinds crawl as fast as others on a plate without food (Sawin et al. 2000).
pub const MUTANTS: [&[&str]; 3] = [&["dopamine"], &["serotonin"], &["dopamine", "serotonin"]];
pub const POOLS: usize = 19;
pub const CHEMICALS: [&str; POOLS] = [
    "dopamine", "serotonin", "tyramine", "octopamine", "pdf-1", "pdf-2", "flp-1", "flp-4", "flp-5", "flp-10",
    "flp-13", "flp-15", "flp-17", "flp-18", "flp-21", "nlp-1", "nlp-12", "nlp-24", "ntc-1",
];
const AMINES: usize = 4;
pub const ORGANS: [&str; 3] = ["pharynx", "vulva", "gut"];

/// The fixed anatomy, plus where each adjustable number lives in the genome.
pub struct Anatomy {
    pub neurons: Vec<Neuron>,
    pub muscles: Vec<String>,
    data: Data,
    class: Vec<usize>,
    pub classes: Vec<String>,
    pair: Vec<usize>,
    gap_pair: Vec<usize>,
    share: Vec<f32>,
    gap_share: Vec<f32>,
    muscle_share: Vec<f32>,
    pub at: Offsets,
    pub start: Vec<f32>,
    pub scale: Vec<f32>,
}

macro_rules! offsets {
    ($($part:ident)*) => {
        /// Where each part of the genome starts.
        #[derive(Clone, Copy, Debug)]
        pub struct Offsets {
            $(pub $part: usize,)*
            pub len: usize,
        }

        impl Offsets {
            fn starts(&self) -> Vec<(&'static str, usize)> {
                vec![$((stringify!($part), self.$part)),*]
            }
        }
    };
}

offsets! { synapse gap muscle organ organ_bias bias tau hold fatigue rest amine peptide sense feel adapt }

fn number<K: std::hash::Hash + Eq>(keys: impl Iterator<Item = K>) -> (Vec<usize>, usize) {
    let mut seen = HashMap::new();
    let ids = keys
        .map(|k| {
            let n = seen.len();
            *seen.entry(k).or_insert(n)
        })
        .collect();
    (ids, seen.len())
}

impl Default for Anatomy {
    fn default() -> Self {
        Self::load()
    }
}

impl Anatomy {
    pub fn load() -> Self {
        let mut data: Data = serde_json::from_str(include_str!("../data/brain.json")).unwrap();
        data.chemical.sort_by_key(|e| (e.1, e.0));
        let neurons = data.neurons.clone();
        assert_eq!((neurons.len(), data.muscles.len()), (NEURONS, MUSCLES));
        let (class, n_class) = number(neurons.iter().map(|n| n.class.clone()));
        let mut classes = vec![String::new(); n_class];
        for (n, &c) in neurons.iter().zip(&class) {
            classes[c] = n.class.clone();
        }
        let (pair, pairs) = number(data.chemical.iter().map(|e| (class[e.0], class[e.1])));
        let (gap_pair, gap_pairs) =
            number(data.gap.iter().map(|e| (class[e.0].min(class[e.1]), class[e.0].max(class[e.1]))));

        let mut total = [0.0f32; NEURONS];
        data.chemical.iter().for_each(|e| total[e.1] += e.2);
        let share: Vec<f32> = data.chemical.iter().map(|e| DRIVE * e.2 / total[e.1].max(20.0)).collect();
        let mut gaps = [0.0f32; NEURONS];
        data.gap.iter().for_each(|e| {
            gaps[e.0] += e.2;
            gaps[e.1] += e.2;
        });
        let gap_share = data.gap.iter().map(|e| COUPLING * e.2 / (gaps[e.0] * gaps[e.1]).sqrt().max(10.0)).collect();
        let mut onto = [0.0f32; MUSCLES];
        data.neuromuscular.iter().for_each(|e| onto[e.1] += e.2);
        let muscle_share = data.neuromuscular.iter().map(|e| MUSCLE_DRIVE * e.2 / onto[e.1].max(1.0)).collect();

        let mut n = 0;
        let mut take = |k: usize| {
            n += k;
            n - k
        };
        let at = Offsets {
            synapse: take(pairs),
            gap: take(gap_pairs),
            muscle: take(n_class),
            organ: take(n_class * ORGANS.len()),
            organ_bias: take(ORGANS.len()),
            bias: take(n_class),
            tau: take(n_class),
            hold: take(n_class),
            fatigue: take(n_class),
            rest: take(n_class),
            amine: take(data.amines.len()),
            peptide: take(data.peptides.len()),
            sense: take(SENSES),
            feel: take(FEEL.len()),
            adapt: take(3),
            len: 0,
        };
        let at = Offsets { len: n, ..at };

        let mut a = Self {
            neurons,
            muscles: data.muscles.clone(),
            data,
            class,
            classes,
            pair,
            gap_pair,
            share,
            gap_share,
            muscle_share,
            at,
            start: vec![0.0; at.len],
            scale: vec![1.0; at.len],
        };
        a.set_start();
        a
    }

    /// Which wiring the genes belong to. The same number of genes can mean different things.
    pub fn wiring(&self) -> u32 {
        self.data.version
    }

    /// Genome sections by name, so saved worms survive new parts being added.
    pub fn sections(&self) -> Vec<(&'static str, std::ops::Range<usize>)> {
        let starts = self.at.starts();
        let ends = starts.iter().skip(1).map(|s| s.1).chain([self.at.len]);
        starts.iter().zip(ends).map(|(s, e)| (s.0, s.1..e)).collect()
    }

    pub fn class_id(&self, name: &str) -> usize {
        self.classes.iter().position(|c| c == name).unwrap_or_else(|| panic!("no class {name}"))
    }

    /// Genes for the synapses and gap junctions between two classes.
    pub fn link_genes(&self, from: &str, to: &str) -> Vec<usize> {
        let (f, t) = (self.class_id(from), self.class_id(to));
        let mut v: Vec<usize> = self.data.chemical.iter().zip(&self.pair)
            .filter(|(e, _)| (self.class[e.0], self.class[e.1]) == (f, t))
            .map(|(_, p)| self.at.synapse + p)
            .collect();
        v.dedup();
        v
    }

    pub fn amine_genes(&self, amine: &str) -> Vec<usize> {
        self.data.amines.iter().enumerate().filter(|(_, x)| x.amine == amine).map(|(k, _)| self.at.amine + k).collect()
    }

    /// The same brain in a worm that makes none of these amines.
    pub fn without(&self, g: &[f32], gone: &[&str]) -> Vec<f32> {
        let mut out = g.to_vec();
        gone.iter().flat_map(|x| self.amine_genes(x)).for_each(|i| out[i] = f32::NEG_INFINITY);
        out
    }

    /// The same brain at rest, with amines only `share` as strong: what they add at their usual `level` goes into
    /// each neuron's own bias instead.
    pub fn fold_amines(&self, g: &[f32], level: &[f32], share: f32) -> Vec<f32> {
        let mut out = g.to_vec();
        for (k, x) in self.data.amines.iter().enumerate() {
            let m = CHEMICALS.iter().position(|c| *c == x.amine).unwrap();
            let w = receptor_sign(&x.receptor) * g[self.at.amine + k].clamp(-4.0, 3.0).exp() * 0.5;
            for &i in &x.to {
                let c = self.class[i];
                out[self.at.bias + c] += (1.0 - share) * w * level[m] / self.class.iter().filter(|o| **o == c).count() as f32;
            }
            out[self.at.amine + k] = (g[self.at.amine + k] + share.ln()).max(-4.0);
        }
        out
    }

    pub fn gap_genes(&self, x: &str, y: &str) -> Vec<usize> {
        let (x, y) = (self.class_id(x), self.class_id(y));
        let mut v: Vec<usize> = self.data.gap.iter().zip(&self.gap_pair)
            .filter(|(e, _)| [(x, y), (y, x)].contains(&(self.class[e.0], self.class[e.1])))
            .map(|(_, p)| self.at.gap + p)
            .collect();
        v.sort();
        v.dedup();
        v
    }

    pub fn neuron(&self, name: &str) -> usize {
        self.neurons.iter().position(|n| n.name == name).unwrap_or_else(|| panic!("no neuron {name}"))
    }

    /// How far training may take each gene. Past these, `compile` would ignore it.
    pub fn limits(&self) -> Vec<[f32; 2]> {
        let mut out = vec![[f32::NEG_INFINITY, f32::INFINITY]; self.at.len];
        for (part, span) in self.sections() {
            let limit = match part {
                "gap" | "muscle" | "organ" | "amine" => [-4.0, 3.0],
                "tau" => [-1.2, 3.0],
                "rest" => [-2.0, 3.5],
                "adapt" => [-2.0, 2.0],
                "fatigue" => [0.0, f32::INFINITY],
                // Training would rather deafen a worm than teach it a hard response. Real receptor cells respond strongly.
                "sense" => [0.0, 3.0],
                _ => continue,
            };
            out[span].fill(limit);
        }
        for (k, _) in self.data.chemical.iter().enumerate().filter(|(_, e)| e.3 != 0.0) {
            out[self.at.synapse + self.pair[k]] = [-4.0, 3.0];
        }
        // Real touch neurons answer a touch fully.
        for s in [Sense::FrontTouch, Sense::BackTouch] {
            out[self.at.sense + s as usize] = [3.0, 3.0];
        }
        out
    }

    /// Starting point for evolution: every neuron sits mid-range, stretch feedback in place.
    fn set_start(&mut self) {
        for (i, f) in FEEL.iter().enumerate() {
            self.start[self.at.feel + i] = f.3;
        }
        for c in ["SMD", "RMD", "DB", "VB", "DA", "VA"] {
            let c = self.class_id(c);
            self.start[self.at.hold + c] = 3.0;
        }
        for (c, v) in [
            ("SMD", 1.0), ("RMD", 1.0), ("DB", 1.0), ("VB", 1.0), ("DD", 0.0), ("VD", 0.0), ("DA", -1.0),
            ("VA", -1.0), ("AS", -1.0), ("SAB", -2.0), ("SMB", -1.0), ("SIA", -2.0), ("SIB", -2.0), ("VC", -2.0),
            ("RME", -1.0), ("SAA", -2.0), ("URA", -2.0), ("IL1", -2.0),
        ] {
            let c = self.class_id(c);
            self.start[self.at.muscle + c] = v;
        }
        for (c, v) in [("AVB", 1.5), ("AVA", -1.5)] {
            let c = self.class_id(c);
            self.start[self.at.bias + c] = v;
        }
        for (o, n) in [(self.at.hold, self.classes.len()), (self.at.feel, FEEL.len()), (self.at.bias, self.classes.len())] {
            self.scale[o..o + n].fill(1.5);
        }
    }

    /// Neurons that feel the body bend: which line of `FEEL` they follow, first and last joint they
    /// feel, and 1 for dorsal or -1 for ventral.
    fn feelers(&self) -> Vec<(usize, usize, u32, u32, f32)> {
        let mut out = vec![];
        for (k, (dorsal, ventral, reach, _)) in FEEL.iter().enumerate() {
            for (i, n) in self.neurons.iter().enumerate() {
                let side = match &n.name {
                    x if x.starts_with(dorsal) => 1.0,
                    x if x.starts_with(ventral) => -1.0,
                    _ => continue,
                };
                let Some(row) = n.row.map(|r| r - 1.0) else { continue };
                let (lo, hi) = match reach {
                    Reach::Ahead => (row - REACH, row - 1.0),
                    Reach::Behind => (row + 1.0, row + REACH),
                    Reach::Head => (0.0, 4.0),
                };
                let lo = lo.round().clamp(0.0, JOINTS as f32 - 1.0) as u32;
                let hi = hi.round().clamp(lo as f32, JOINTS as f32 - 1.0) as u32;
                out.push((k, i, lo, hi, side));
            }
        }
        out
    }

    pub fn members(&self, class: &str) -> Vec<usize> {
        let v: Vec<usize> = (0..self.neurons.len()).filter(|&i| self.neurons[i].class == class).collect();
        assert!(!v.is_empty(), "no class {class}");
        v
    }

    pub fn compile(&self, g: &[f32]) -> Brain {
        assert_eq!(g.len(), self.at.len);
        let at = self.at;
        let grow = |v: f32| v.clamp(-4.0, 3.0).exp();
        let mut b = Brain { known: KNOWN.iter().map(|k| self.members(k.0)).collect(), ..Brain::default() };
        let mut expected = [0.0f32; NEURONS];
        let mut inputs = vec![vec![]; NEURONS];
        for (k, e) in self.data.chemical.iter().enumerate() {
            let p = g[at.synapse + self.pair[k]];
            let w = self.share[k] * if e.3 == 0.0 { p } else { e.3 * grow(p) };
            expected[e.1] += 0.5 * self.share[k] * e.3;
            inputs[e.1].push((e.0 as u32, w));
        }
        let mut leak = [0.0f32; NEURONS];
        for (k, e) in self.data.gap.iter().enumerate() {
            let w = self.gap_share[k] * grow(g[at.gap + self.gap_pair[k]]);
            for (i, j) in [(e.0, e.1), (e.1, e.0)] {
                inputs[i].push(((SLOTS + j) as u32, w));
                leak[i] += w;
            }
        }
        (b.input_start, b.input) = runs(&inputs);

        for i in 0..NEURONS {
            let c = self.class[i];
            let hold = g[at.hold + c];
            let rate = DT / (0.1 * g[at.tau + c].clamp(-1.2, 3.0).exp());
            b.bias.push(g[at.bias + c] - expected[i] - 0.5 * hold);
            b.hold.push(hold);
            b.fatigue.push(g[at.fatigue + c].max(0.0));
            b.rest.push(DT / g[at.rest + c].clamp(-2.0, 3.5).exp());
            b.rate.push(rate);
            b.jitter.push(NOISE * rate.sqrt());
            b.decay.push(1.0 / (1.0 + rate * (1.0 + leak[i])));
        }

        b.muscle_bias = vec![MUSCLE_TONE; MUSCLES];
        let mut onto = vec![vec![]; MUSCLES];
        for (k, e) in self.data.neuromuscular.iter().enumerate() {
            b.muscle_bias[e.1] -= 0.5 * e.3 * self.muscle_share[k];
            let w = self.muscle_share[k] * e.3 * grow(g[at.muscle + self.class[e.0]]);
            onto[e.1].push((e.0 as u32, w));
        }
        (b.muscle_start, b.muscle) = runs(&onto);
        for o in 0..ORGANS.len() {
            b.organ_bias[o] = g[at.organ_bias + o];
        }
        for (i, organ, w) in &self.data.organs {
            let o = ORGANS.iter().position(|x| x == organ).unwrap();
            let total: f32 = self.data.organs.iter().filter(|e| e.1 == *organ).map(|e| e.2).sum();
            let w = 8.0 * w / total * grow(g[at.organ + self.class[*i] * ORGANS.len() + o]);
            b.organ.push((*i as u32, o as u32, w));
        }
        let amines = self.data.amines.iter().enumerate().map(|(k, a)| {
            (a, receptor_sign(&a.receptor) * if g[at.amine + k] == f32::NEG_INFINITY { 0.0 } else { 0.5 * grow(g[at.amine + k]) })
        });
        // Whether each peptide excites or inhibits is mostly unknown, so these start at zero.
        let peptides = self.data.peptides.iter().enumerate().map(|(k, a)| (a, g[at.peptide + k]));
        let mut moved = vec![vec![]; NEURONS];
        for (a, w) in amines.chain(peptides) {
            let m = CHEMICALS.iter().position(|x| *x == a.amine).unwrap() as u32;
            a.to.iter().for_each(|&i| moved[i].push((m, w)));
            if !b.amine_from.iter().any(|f| f.0 == m) {
                a.from.iter().for_each(|&i| b.amine_from.push((m, i as u32, 1.0 / a.from.len() as f32)));
            }
        }
        (b.mood_start, b.mood) = runs(&moved);
        for (s, cells) in RECEPTORS.into_iter().filter(|r| AWAKE.contains(&r.0)) {
            for c in cells {
                b.sense.push((s as u32, self.neuron(c) as u32, 4.0 * grow(g[at.sense + s as usize])));
            }
        }
        for (k, i, lo, hi, side) in self.feelers() {
            b.feel.push((i as u32, lo, hi, side * g[at.feel + k] / (8.0 * (hi - lo + 1) as f32)));
        }
        for i in 0..3 {
            b.adapt[i] = DT / (2.0 * g[at.adapt + i].clamp(-2.0, 2.0).exp());
        }
        b
    }
}

/// Lists laid end to end, and where each starts, in pairs. Odd lists end in a weightless entry.
fn runs(lists: &[Vec<(u32, f32)>]) -> (Vec<u32>, Vec<[(u32, f32); 2]>) {
    let (mut start, mut all) = (vec![0], vec![]);
    for l in lists {
        all.extend(l.chunks(2).map(|c| [c[0], c.get(1).copied().unwrap_or((0, 0.0))]));
        start.push(all.len() as u32);
    }
    (start, all)
}

/// One genome, flattened for speed.
#[derive(Default, Clone)]
pub struct Brain {
    input_start: Vec<u32>,
    input: Vec<[(u32, f32); 2]>,
    bias: Vec<f32>,
    hold: Vec<f32>,
    /// How much steady firing wears a neuron down, and how fast.
    fatigue: Vec<f32>,
    rest: Vec<f32>,
    rate: Vec<f32>,
    jitter: Vec<f32>,
    decay: Vec<f32>,
    muscle_start: Vec<u32>,
    muscle: Vec<[(u32, f32); 2]>,
    muscle_bias: Vec<f32>,
    organ: Vec<(u32, u32, f32)>,
    organ_bias: [f32; 3],
    amine_from: Vec<(u32, u32, f32)>,
    mood_start: Vec<u32>,
    mood: Vec<[(u32, f32); 2]>,
    sense: Vec<(u32, u32, f32)>,
    /// Neurons of each class in `KNOWN`.
    pub known: Vec<Vec<usize>>,
    feel: Vec<(u32, u32, u32, f32)>,
    /// Per-step adaptation of salt, smell and temperature sense.
    pub adapt: [f32; 3],
}

impl Brain {
    /// Neurons that feel touch.
    pub fn touch_cells(&self) -> Vec<usize> {
        let touch = [Sense::FrontTouch as u32, Sense::BackTouch as u32];
        self.sense.iter().filter(|s| touch.contains(&s.0)).map(|s| s.1 as usize).collect()
    }

    /// The same brain with some senses cut off.
    pub fn numb(&self, senses: &[Sense]) -> Self {
        let mut b = self.clone();
        b.sense.retain(|s| !senses.iter().any(|x| *x as u32 == s.0));
        b
    }
}

#[derive(Clone)]
pub struct Mind<const L: usize> {
    pub level: [F<L>; SLOTS],
    /// Output of each neuron, then the level each had, so one list can name both.
    pub fire: [F<L>; 2 * SLOTS],
    pub muscle: [F<L>; MUSCLES],
    pub organ: [F<L>; 3],
    /// Outside current into single neurons, like optogenetics.
    pub inject: Vec<(usize, F<L>)>,
    pub tired: Box<[F<L>; NEURONS]>,
    /// Level of each chemical in `CHEMICALS`.
    pub chemical: [F<L>; POOLS.next_power_of_two()],
    mood: Box<[F<L>; NEURONS]>,
    tick: u32,
    /// Zero silences a neuron.
    pub alive: [f32; NEURONS],
}

impl<const L: usize> Default for Mind<L> {
    fn default() -> Self {
        Self {
            level: [[0.0; L]; SLOTS],
            fire: [[0.0; L]; 2 * SLOTS],
            muscle: [[0.0; L]; MUSCLES],
            organ: [[0.0; L]; 3],
            inject: vec![],
            tired: Box::new([[0.5; L]; NEURONS]),
            chemical: [[0.0; L]; POOLS.next_power_of_two()],
            mood: Box::new([[0.0; L]; NEURONS]),
            tick: 0,
            alive: [1.0; NEURONS],
        }
    }
}

/// Adds up weighted inputs. Two running sums keep the CPU from waiting on each addition.
#[inline(always)]
fn gather<const L: usize, const N: usize>(pairs: &[[(u32, f32); 2]], from: &[F<L>; N], out: &mut F<L>) {
    const { assert!(N.is_power_of_two()) };
    let mut a = *out;
    let mut c = [0.0f32; L];
    for &[(i, u), (j, w)] in pairs {
        let (f, g) = (&from[i as usize % N], &from[j as usize % N]);
        for l in 0..L {
            a[l] = ma(u, f[l], a[l]);
        }
        for l in 0..L {
            c[l] = ma(w, g[l], c[l]);
        }
    }
    *out = map(|l| a[l] + c[l]);
}

impl<const L: usize> Mind<L> {
    pub fn step(&mut self, b: &Brain, senses: &[F<L>; SENSES], curvature: &[F<L>; JOINTS], noise: &mut Noise<L>) {
        for i in 0..NEURONS {
            let level = self.level[i];
            self.fire[i] = map(|l| self.alive[i] * release(level[l]));
            self.fire[SLOTS + i] = map(|l| self.alive[i] * level[l]);
        }
        let maimed = self.alive.contains(&0.0);
        let mut drive = [[0.0f32; L]; NEURONS];
        for &(s, i, w) in &b.sense {
            for l in 0..L {
                drive[i as usize][l] = ma(w, senses[s as usize][l], drive[i as usize][l]);
            }
        }
        for (i, x) in &self.inject {
            for l in 0..L {
                drive[*i][l] += x[l];
            }
        }
        for &(i, lo, hi, w) in &b.feel {
            for c in &curvature[lo as usize..=hi as usize] {
                for l in 0..L {
                    drive[i as usize][l] = ma(w, c[l], drive[i as usize][l]);
                }
            }
        }
        if self.tick % MOOD_EVERY == 0 {
            self.refresh_mood(b);
        }
        self.tick += 1;

        for i in 0..NEURONS {
            let mut v = drive[i];
            gather(&b.input[b.input_start[i] as usize..b.input_start[i + 1] as usize], &self.fire, &mut v);
            let n = noise.next();
            // Read once out here, or the compiler won't turn the loop into SIMD.
            let (mood, fire, was) = (self.mood[i], self.fire[i], self.fire[SLOTS + i]);
            let (tired, level) = (&mut self.tired[i], &mut self.level[i]);
            let (bias, hold, fatigue, rest) = (b.bias[i], b.hold[i], b.fatigue[i], b.rest[i]);
            let (rate, mut decay, jitter) = (b.rate[i], b.decay[i], b.jitter[i]);
            if maimed {
                // A gap junction to a dead neuron carries nothing, so it must not leak either.
                let lost: f32 = b.input[b.input_start[i] as usize..b.input_start[i + 1] as usize]
                    .as_flattened()
                    .iter()
                    .filter(|e| e.0 as usize >= SLOTS && self.alive.get(e.0 as usize - SLOTS) == Some(&0.0))
                    .map(|e| e.1)
                    .sum();
                decay = 1.0 / (1.0 / decay - rate * lost);
            }
            for l in 0..L {
                let x = v[l] + mood[l] + bias + hold * fire[l] - fatigue * (tired[l] - 0.5);
                tired[l] += rest * (fire[l] - tired[l]);
                level[l] = (was[l] + rate * x) * decay + jitter * n[l];
            }
        }

        for m in 0..MUSCLES {
            let mut pull = [b.muscle_bias[m]; L];
            gather(&b.muscle[b.muscle_start[m] as usize..b.muscle_start[m + 1] as usize], &self.fire, &mut pull);
            for l in 0..L {
                let want = pull[l].clamp(0.0, 1.0);
                self.muscle[m][l] += DT / MUSCLE_TAU * (want - self.muscle[m][l]);
            }
        }
        let mut work = [[0.0f32; L]; 3];
        for &(i, o, w) in &b.organ {
            for l in 0..L {
                work[o as usize][l] = ma(w, self.fire[i as usize][l] - 0.5, work[o as usize][l]);
            }
        }
        for o in 0..3 {
            for l in 0..L {
                let want = release(2.0 * (work[o][l] + b.organ_bias[o]));
                self.organ[o][l] += DT / 0.3 * (want - self.organ[o][l]);
            }
        }
    }

    fn refresh_mood(&mut self, b: &Brain) {
        let mut pool = [[0.0f32; L]; POOLS];
        for &(m, i, w) in &b.amine_from {
            for l in 0..L {
                pool[m as usize][l] = ma(w, self.fire[i as usize][l], pool[m as usize][l]);
            }
        }
        for m in 0..POOLS {
            let tau = if m < AMINES { AMINE_TAU } else { PEPTIDE_TAU };
            for l in 0..L {
                self.chemical[m][l] += DT * MOOD_EVERY as f32 / tau * (pool[m][l] - self.chemical[m][l]);
            }
        }
        for i in 0..NEURONS {
            let mut v = [0.0; L];
            gather(&b.mood[b.mood_start[i] as usize..b.mood_start[i + 1] as usize], &self.chemical, &mut v);
            self.mood[i] = v;
        }
    }

    /// Dorsal minus ventral pull at each joint, and the mean of the two.
    pub fn pull(&self) -> ([F<L>; JOINTS], [F<L>; JOINTS]) {
        let m = &self.muscle;
        let dorsal = |i: usize, l: usize| 0.5 * (m[i][l] + m[24 + i][l]);
        let ventral = |i: usize, l: usize| if i < 23 { 0.5 * (m[48 + i][l] + m[71 + i][l]) } else { m[71 + i][l] };
        (
            std::array::from_fn(|i| map(|l| dorsal(i, l) - ventral(i, l))),
            std::array::from_fn(|i| map(|l| 0.5 * (dorsal(i, l) + ventral(i, l)))),
        )
    }
}
