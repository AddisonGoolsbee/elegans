//! What the web page calls. One worm, one dish, plain numbers in shared memory.
use crate::body::{AGAR, LINKS, WATER};
use crate::brain::{Anatomy, Brain, DT, MUSCLES, NEURONS, POOLS, SENSES};
use crate::dish::Dish;
use crate::worm::{HOME, Worm};
use std::rc::Rc;

const PATCHES: usize = 6;
/// Spread of a drop as it soaks in, mm^2/s. About that of table salt in water.
const SOAK: f32 = 1.5e-3;

/// Seconds one worm needs to finish a square mm of thick lawn. A guess, about six hours.
const LAWN_LASTS: f32 = 20_000.0;

#[derive(Clone, Copy)]
struct Drop {
    amount: f32,
    age: f32,
    sharp: f32,
}

#[derive(Clone)]
pub struct Stage {
    anatomy: Rc<Anatomy>,
    brain: Brain,
    genes: Vec<f32>,
    dish: Dish<1, PATCHES>,
    drops: [[Drop; PATCHES]; 2],
    next: [usize; 3],
    worm: Worm<1>,
    poke: [f32; 2],
    out: Vec<f32>,
    around: Vec<f32>,
}

/// Layout of `out`, in order.
pub const OUT: usize = 4 + 2 * (LINKS + 1) + LINKS - 1 + NEURONS + MUSCLES + SENSES + POOLS + 3;

fn drops() -> [Drop; PATCHES] {
    std::array::from_fn(|_| Drop { amount: 0.0, age: 0.0, sharp: 1.0 })
}

/// A brain starts with every cell silent and lurches as it wakes, so it gets 3 s before anyone looks.
fn settle(s: &mut Stage) {
    (0..300).for_each(|_| s.worm.step(&s.brain, &s.dish));
    s.worm.time = 0.0;
}

/// Whether this worm has a sense switched on, numbered as in `Sense`.
#[unsafe(no_mangle)]
pub extern "C" fn sense_awake(sense: u32) -> u32 {
    crate::brain::AWAKE.iter().any(|s| *s as u32 == sense) as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn stage_new(seed: u32) -> *mut Stage {
    let anatomy = Anatomy::load();
    let genes = anatomy.start.clone();
    let brain = anatomy.compile(&genes);
    let dish = Dish::blank();
    let worm = Worm::new([0.0], [0.0], [0.5], &dish, seed);
    let s = Stage {
        genes,
        anatomy: Rc::new(anatomy),
        brain,
        dish,
        drops: [drops(), drops()],
        next: [0; 3],
        worm,
        poke: [0.0; 2],
        out: vec![0.0; OUT],
        around: vec![0.0; 4 + 8 * PATCHES],
    };
    Box::into_raw(Box::new(s))
}

/// A second dish in exactly the same state, to see what would have happened otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn stage_copy(s: &Stage) -> *mut Stage {
    Box::into_raw(Box::new(s.clone()))
}

/// # Safety
/// `s` must come from `stage_new` or `stage_copy` and not be used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stage_free(s: *mut Stage) {
    drop(unsafe { Box::from_raw(s) });
}

/// Where to write a genome before calling `stage_think`.
#[unsafe(no_mangle)]
pub extern "C" fn stage_genes(s: &mut Stage) -> *mut f32 {
    s.genes.as_mut_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn stage_gene_count(s: &Stage) -> usize {
    s.genes.len()
}

#[unsafe(no_mangle)]
pub extern "C" fn stage_think(s: &mut Stage) {
    s.brain = s.anatomy.compile(&s.genes);
}

#[unsafe(no_mangle)]
pub extern "C" fn stage_reset(s: &mut Stage, seed: u32) {
    let alive = s.worm.mind.alive;
    let hunger = s.worm.hunger;
    let inject = std::mem::take(&mut s.worm.mind.inject);
    s.worm = Worm::new([0.0], [0.0], [0.5], &s.dish, seed);
    s.worm.mind.alive = alive;
    s.worm.hunger = hunger;
    s.worm.mind.inject = inject;
    settle(s);
}

/// Kinds: 0 food, 1 salt, 2 repellent. The oldest patch goes when there are too many.
#[unsafe(no_mangle)]
pub extern "C" fn stage_place(s: &mut Stage, kind: u32, x: f32, y: f32) {
    let k = kind as usize;
    let i = s.next[k] % PATCHES;
    s.next[k] += 1;
    if k == 0 {
        let w = &mut s.dish.lawn[i];
        (w.x, w.y, w.radius, w.density) = ([x], [y], [1.2], [0.9]);
        return;
    }
    let (b, peak, sigma) = if k == 1 { (&mut s.dish.salt[i], 60.0, 2.0) } else { (&mut s.dish.repellent[i], 1.0, 0.7) };
    (b.x, b.y) = ([x], [y]);
    s.drops[k - 1][i] = Drop { amount: peak * sigma * sigma, age: 0.0, sharp: sigma * sigma };
}

#[unsafe(no_mangle)]
pub extern "C" fn stage_clear(s: &mut Stage) {
    s.dish = Dish { drag: s.dish.drag, warmth: s.dish.warmth, warmth_slope: s.dish.warmth_slope, ..Dish::blank() };
    s.drops = [drops(), drops()];
}

/// Sides: 0 head, 1 tail.
#[unsafe(no_mangle)]
pub extern "C" fn stage_poke(s: &mut Stage, side: u32) {
    s.poke[side as usize] = 0.5;
}

#[unsafe(no_mangle)]
pub extern "C" fn stage_flood(s: &mut Stage, on: u32) {
    let d = if on == 1 { WATER } else { AGAR };
    s.dish.drag = [[d.along], [d.across]];
}

/// Warmer to the right by `slope` degrees C per mm.
#[unsafe(no_mangle)]
pub extern "C" fn stage_heat(s: &mut Stage, slope: f32) {
    let x = s.worm.body.head[0][0];
    s.dish.warmth = [if slope > 0.0 { HOME + 2.0 - slope * x } else { HOME }];
    s.dish.warmth_slope = [[slope], [0.0]];
}

#[unsafe(no_mangle)]
pub extern "C" fn stage_alive(s: &mut Stage, neuron: u32, on: u32) {
    s.worm.mind.alive[neuron as usize] = on as f32;
}

/// Steady current into one neuron, 0 to stop.
#[unsafe(no_mangle)]
pub extern "C" fn stage_drive(s: &mut Stage, neuron: u32, current: f32) {
    let list = &mut s.worm.mind.inject;
    list.retain(|x| x.0 != neuron as usize);
    if current != 0.0 {
        list.push((neuron as usize, [current]));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn stage_hunger(s: &mut Stage, h: f32) {
    s.worm.hunger = [h];
}

#[unsafe(no_mangle)]
pub extern "C" fn stage_step(s: &mut Stage, n: u32) {
    for _ in 0..n {
        for (kind, blobs) in [&mut s.dish.salt, &mut s.dish.repellent].into_iter().enumerate() {
            for (b, d) in blobs.iter_mut().zip(&mut s.drops[kind]) {
                d.age += DT;
                let sigma2 = d.sharp + 2.0 * SOAK * d.age;
                b.peak = [d.amount / sigma2];
                b.tight = [0.5 / sigma2];
            }
        }
        for side in 0..2 {
            s.worm.poke[side] = [if s.poke[side] > 0.0 { 1.0 } else { 0.0 }];
            s.poke[side] -= DT;
        }
        let was = s.worm.eaten[0];
        s.worm.step(&s.brain, &s.dish);
        let bite = (s.worm.eaten[0] - was) / 5.0;
        let [x, y] = [s.worm.body.head[0][0], s.worm.body.head[1][0]];
        for w in &mut s.dish.lawn {
            if (x - w.x[0]).hypot(y - w.y[0]) < w.radius[0] {
                let area = std::f32::consts::PI * w.radius[0] * w.radius[0];
                w.density[0] = (w.density[0] - bite / (LAWN_LASTS * area)).max(0.0);
            }
        }
    }
}

/// Salt at the nose and the level it is used to in mM, repellent at the nose and tail, then x, y, peak and
/// sigma of each salt drop and each repellent drop as they stand after soaking in.
#[unsafe(no_mangle)]
pub extern "C" fn stage_around(s: &mut Stage) -> *const f32 {
    let (w, d) = (&s.worm, &s.dish);
    let [x, y] = &w.body.head;
    let [tx, ty] = w.body.tail();
    let mut o = vec![d.salt_at(x, y)[0], w.used_to[0][0], d.repellent_at(x, y)[0], d.repellent_at(&tx, &ty)[0]];
    for b in d.salt.iter().chain(&d.repellent) {
        o.extend([b.x[0], b.y[0], b.peak[0], (0.5 / b.tight[0]).sqrt()]);
    }
    s.around.copy_from_slice(&o);
    s.around.as_ptr()
}

/// time, speed, hunger, eaten; body points head to tail; curvature; neurons; muscles; senses;
/// chemicals; throat, vulva, gut.
#[unsafe(no_mangle)]
pub extern "C" fn stage_look(s: &mut Stage) -> *const f32 {
    let w = &s.worm;
    let mut o = Vec::with_capacity(OUT);
    o.extend([w.time, w.body.speed[0], w.hunger[0], w.eaten[0]]);
    let (mut x, mut y) = (w.body.head[0][0], w.body.head[1][0]);
    o.extend([x, y]);
    for i in 0..LINKS {
        x -= crate::body::LINK * w.body.cos[i][0];
        y -= crate::body::LINK * w.body.sin[i][0];
        o.extend([x, y]);
    }
    o.extend(w.body.curvature.iter().map(|c| c[0]));
    o.extend(w.mind.fire[..NEURONS].iter().map(|c| c[0]));
    o.extend(w.mind.muscle.iter().map(|c| c[0]));
    o.extend(w.senses.iter().map(|c| c[0]));
    o.extend(w.mind.chemical[..POOLS].iter().map(|c| c[0]));
    o.extend(w.mind.organ.iter().map(|c| c[0]));
    s.out.copy_from_slice(&o);
    s.out.as_ptr()
}
