//! Whether a second drop of repellent on the worm works while it is still in the first, as on the page,
//! and what its nose and the neurons that taste repellent feel meanwhile.
use rayon::prelude::*;
use worm::body::LINKS;
use worm::brain::Anatomy;
use worm::evolve::Genome;
use worm::web::*;

const WORMS: u32 = 48;
/// Where the middle of its body is in what `stage_look` gives.
const MID: usize = 4 + 2 * (LINKS / 2);

fn look(s: *mut Stage) -> Vec<f32> {
    unsafe { std::slice::from_raw_parts(stage_look(&mut *s), OUT) }.to_vec()
}

fn main() {
    let a = Anatomy::load();
    for path in std::env::args().skip(1) {
        let genes = Genome::read(&a, path.as_ref()).genes;
        println!("{path}\n{:>6} {:>12} {:>12} {:>12} {:>12} {:>12}", "gap, s", "backs up", "(untouched)", "nose before", "nose after", "mm off 30 s");
        for gap in [4, 6, 9, 12, 16, 20, 30] {
            let rows: Vec<[f32; 5]> = (0..WORMS).into_par_iter().map(|seed| unsafe {
                let s = stage_new(seed);
                std::slice::from_raw_parts_mut(stage_genes(&mut *s), genes.len()).copy_from_slice(&genes);
                stage_think(&mut *s);
                stage_reset(&mut *s, seed);
                let drop = |s: *mut Stage| {
                    let o = look(s);
                    stage_place(&mut *s, 2, o[MID], o[MID + 1]);
                };
                stage_step(&mut *s, 2000);
                drop(s);
                let o = look(s);
                let at = [o[MID], o[MID + 1]];
                stage_step(&mut *s, gap * 100);
                let before = std::slice::from_raw_parts(stage_around(&mut *s), 4)[2];
                let twin = stage_copy(&*s);
                drop(s);
                stage_step(&mut *s, 1);
                let after = std::slice::from_raw_parts(stage_around(&mut *s), 4)[2];
                stage_step(&mut *twin, 1);
                let [hit, calm] = [s, twin].map(|s| {
                    let mut back = 0;
                    for _ in 0..40 {
                        stage_step(&mut *s, 10);
                        back += (look(s)[1] < -0.05) as u32;
                    }
                    stage_step(&mut *s, 2600);
                    let o = look(s);
                    stage_free(s);
                    ((back > 5) as u8 as f32, (o[MID] - at[0]).hypot(o[MID + 1] - at[1]))
                });
                [hit.0, calm.0, before, after, hit.1]
            }).collect();
            let m = |i: usize| rows.iter().map(|r| r[i]).sum::<f32>() / WORMS as f32;
            println!("{gap:>6} {:>11.0}% {:>11.0}% {:>12.2} {:>12.2} {:>12.2}", 100.0 * m(0), 100.0 * m(1), m(2), m(3), m(4));
        }
    }
}
