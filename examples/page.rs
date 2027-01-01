//! What a drop of repellent does on the web page, next to a twin that got none.
use rayon::prelude::*;
use worm::body::LINKS;
use worm::brain::Anatomy;
use worm::evolve::Genome;
use worm::web::*;

const WORMS: u32 = 32;

/// Speed, and the worm's points head to tail.
fn look(s: *mut Stage) -> (f32, Vec<[f32; 2]>) {
    let o = unsafe { std::slice::from_raw_parts(stage_look(&mut *s), OUT) };
    (o[1], (0..=LINKS).map(|i| [o[4 + 2 * i], o[5 + 2 * i]]).collect())
}

fn main() {
    let a = Anatomy::load();
    for path in std::env::args().skip(1) {
        let genes = Genome::read(&a, path.as_ref()).genes;
        println!("{path}\n{:>46} {:>12} {:>12} {:>12} {:>12} {:>9} {:>9}", "", "back in 5 s", "(untouched)", "speed, 5 s", "(untouched)", "off 20 s", "(unt.)");
        for (salt, old, wait) in [(false, 0, 30), (true, 0, 300), (false, 1, 300), (false, 3, 300), (false, 5, 600)] {
            for place in ["ahead", "nose", "middle"] {
                let rows: Vec<[f32; 7]> = (0..WORMS).into_par_iter().map(|seed| unsafe {
                    let s = stage_new(seed);
                    std::slice::from_raw_parts_mut(stage_genes(&mut *s), genes.len()).copy_from_slice(&genes);
                    stage_think(&mut *s);
                    stage_reset(&mut *s, seed);
                    let t = seed as f32 * 2.4;
                    if salt {
                        stage_place(&mut *s, 1, 2.2 * t.cos(), 2.2 * t.sin());
                    }
                    // Earlier drops, each put on the worm.
                    for _ in 0..old {
                        let p = look(s).1[LINKS / 2];
                        stage_place(&mut *s, 2, p[0], p[1]);
                        stage_step(&mut *s, 100 * wait / old);
                    }
                    if old == 0 {
                        stage_step(&mut *s, wait * 100);
                    }
                    let (_, p) = look(s);
                    let (h, n) = (p[0], p[4]);
                    let long = (h[0] - n[0]).hypot(h[1] - n[1]);
                    let at = match place {
                        "ahead" => [h[0] + 1.2 * (h[0] - n[0]) / long, h[1] + 1.2 * (h[1] - n[1]) / long],
                        "nose" => h,
                        _ => p[LINKS / 2],
                    };
                    let around = std::slice::from_raw_parts(stage_around(&mut *s), 4).to_vec();
                    let twin = stage_copy(&*s);
                    stage_place(&mut *s, 2, at[0], at[1]);
                    let [hit, calm] = [s, twin].map(|s| {
                        let (mut back, mut speed) = (0, 0.0);
                        for k in 0..200 {
                            stage_step(&mut *s, 10);
                            if k < 50 {
                                let v = look(s).0;
                                back += (v < -0.05) as u32;
                                speed += v / 50.0;
                            }
                        }
                        let q = look(s).1[LINKS / 2];
                        stage_free(s);
                        ((back > 5) as u8 as f32, speed, (q[0] - at[0]).hypot(q[1] - at[1]))
                    });
                    [hit.0, calm.0, hit.1, calm.1, hit.2, calm.2, around[2]]
                }).collect();
                let m = |i: usize| rows.iter().map(|r| r[i]).sum::<f32>() / WORMS as f32;
                let name = format!("{place}, {} salt, {old} old drops, {wait} s, {:.2} at nose", if salt { "with" } else { "no" }, m(6));
                println!("{name:>46} {:>11.0}% {:>11.0}% {:>12.2} {:>12.2} {:>9.2} {:>9.2}", 100.0 * m(0), 100.0 * m(1), m(2), m(3), m(4), m(5));
            }
        }
    }
}
