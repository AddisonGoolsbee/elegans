//! Experiments on a finished worm, set up like the published ones.
use crate::body::JOINTS;
use crate::brain::{Anatomy, Brain, DT};
use crate::life::LANES;
use crate::dish::Dish;
use crate::worm::Worm;
use rayon::prelude::*;

#[derive(Clone, Copy, Default, Debug)]
pub struct Gait {
    /// mm/s while moving that way, thresholds as in Roberts et al. 2016.
    pub forward: f32,
    pub reverse: f32,
    /// Strides per second.
    pub hz: f32,
    pub forward_share: f32,
    pub reverse_share: f32,
    /// Seconds a forward or reverse bout lasts.
    pub forward_bout: f32,
    pub reverse_bout: f32,
    /// Root mean square curvature, per mm.
    pub bend: f32,
    /// Average speed whichever way, mm/s.
    pub pace: f32,
}

const MOVING: f32 = 0.05;

pub fn gait(b: &Brain, dish: &Dish<LANES, 1>, dead: &[usize], hunger: f32, seconds: f32, batches: u32) -> Gait {
    let runs: Vec<[f32; 11]> = (0..batches)
        .into_par_iter()
        .map(|s| {
            let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], dish, 9_000 + s);
            dead.iter().for_each(|&i| w.mind.alive[i] = 0.0);
            let mut slow = [0.0f32; LANES];
            let mut lean = [0.0f32; LANES];
            let mut bent = [false; LANES];
            let mut state = [0i32; LANES];
            // forward sum, count, bouts; reverse sum, count, bouts; strides; bend; pace; steps
            let mut t = [0.0f32; 11];
            for k in 0..(seconds / DT) as usize {
                w.hunger = [hunger; LANES];
                w.step(b, dish);
                for l in 0..LANES {
                    slow[l] += DT / 0.5 * (w.body.speed[l] - slow[l]);
                    let c = w.body.curvature[12][l];
                    lean[l] += DT / 3.0 * (c - lean[l]);
                    if k < 1000 {
                        continue;
                    }
                    if !bent[l] && c - lean[l] > 1.0 {
                        bent[l] = true;
                        t[6] += 1.0;
                    } else if c - lean[l] < -1.0 {
                        bent[l] = false;
                    }
                    let now = if slow[l] > MOVING { 1 } else if slow[l] < -MOVING { -1 } else { 0 };
                    if now != 0 {
                        let o = if now == 1 { 0 } else { 3 };
                        t[o] += slow[l];
                        t[o + 1] += 1.0;
                        if state[l] != now {
                            t[o + 2] += 1.0;
                            state[l] = now;
                        }
                    }
                    t[7] += w.body.curvature.iter().map(|c| c[l] * c[l]).sum::<f32>() / JOINTS as f32;
                    t[8] += slow[l].abs();
                    t[9] += 1.0;
                }
            }
            t
        })
        .collect();
    let mut t = [0.0f32; 11];
    runs.iter().for_each(|r| (0..11).for_each(|i| t[i] += r[i]));
    let per = |a: f32, b: f32| if b > 0.0 { a / b } else { 0.0 };
    Gait {
        forward: per(t[0], t[1]),
        reverse: per(t[3], t[4]),
        hz: per(t[6], t[9] * DT),
        forward_share: per(t[1], t[9]),
        reverse_share: per(t[4], t[9]),
        forward_bout: per(t[1] * DT, t[2]),
        reverse_bout: per(t[4] * DT, t[5]),
        bend: per(t[7], t[9]).sqrt(),
        pace: per(t[8], t[9]),
    }
}

/// Roberts et al. 2016, table 3: stride rate, forward and reverse speed, control then ablated.
/// Never used in training.
pub const ABLATIONS: [(&str, [f32; 2], [f32; 2], [f32; 2]); 5] = [
    ("AVB", [0.355, 0.230], [0.236, 0.109], [0.327, 0.302]),
    ("PVC", [0.283, 0.290], [0.187, 0.192], [0.253, 0.248]),
    ("AVD", [0.270, 0.236], [0.173, 0.141], [0.243, 0.229]),
    ("AVA", [0.302, 0.254], [0.195, 0.155], [0.293, 0.069]),
    ("AVE", [0.264, 0.256], [0.165, 0.160], [0.235, 0.211]),
];

pub fn class_members(a: &Anatomy, class: &str) -> Vec<usize> {
    let v: Vec<usize> = (0..a.neurons.len()).filter(|&i| a.neurons[i].class == class).collect();
    assert!(!v.is_empty(), "no class {class}");
    v
}

pub fn report(a: &Anatomy, genes: &[f32]) {
    let b = a.compile(genes);
    let agar = crate::life::plate_of(false);
    let show = |n: &str, g: &Gait| {
        println!(
            "{n:22} {:.2} Hz  fwd {:.3}  rev {:.3} mm/s  time fwd {:2.0}% rev {:2.0}%  bouts {:.1}s / {:.1}s  bend {:.1}/mm",
            g.hz, g.forward, -g.reverse, 100.0 * g.forward_share, 100.0 * g.reverse_share, g.forward_bout,
            g.reverse_bout, g.bend
        )
    };
    let normal = gait(&b, &agar, &[], 0.5, 70.0, 8);
    println!("Bare agar");
    show("simulated", &normal);
    println!("{:22} 0.31 Hz  fwd 0.191  rev 0.270 mm/s  time fwd 76% rev 16%  bouts 5.3s / 1.9s", "real (Roberts 2016)");
    let water = gait(&b, &crate::life::plate_of(true), &[], 0.5, 70.0, 8);
    show("in water (never seen)", &water);
    println!("{:22} about 2 Hz (Boyle 2012)", "real");

    println!("\nKilling neurons: change from normal, simulated against real");
    for (class, hz, fwd, rev) in ABLATIONS {
        let g = gait(&b, &agar, &class_members(a, class), 0.5, 70.0, 8);
        let pc = |x: f32, y: f32| 100.0 * (x / y.max(1e-6) - 1.0);
        println!(
            "{class}  stride rate {:+4.0}% / {:+4.0}%   forward {:+4.0}% / {:+4.0}%   reverse {:+4.0}% / {:+4.0}%",
            pc(g.hz, normal.hz), pc(hz[1], hz[0]), pc(g.forward, normal.forward), pc(fwd[1], fwd[0]),
            pc(g.reverse.abs(), normal.reverse.abs()), pc(rev[1], rev[0])
        );
    }

    println!("\nSpeed on food next to off it (Sawin 2000: full worms slow through dopamine, starved ones more, through serotonin)");
    let mut lawn = crate::life::plate_of(false);
    lawn.lawn[0].radius = [20.0; LANES];
    lawn.lawn[0].density = [0.9; LANES];
    let dopamine: Vec<usize> = ["CEP", "ADE", "PDE"].iter().flat_map(|c| class_members(a, c)).collect();
    let serotonin: Vec<usize> = ["NSM", "ADF", "HSN"].iter().flat_map(|c| class_members(a, c)).collect();
    for (name, dead) in [("intact", vec![]), ("no dopamine cells", dopamine), ("no serotonin cells", serotonin)] {
        let ratio = |h: f32| gait(&b, &lawn, &dead, h, 50.0, 4).pace / gait(&b, &agar, &dead, h, 50.0, 4).pace.max(1e-6);
        println!("{name:20} full {:.2}  starved {:.2}", ratio(0.0), ratio(1.0));
    }
}
