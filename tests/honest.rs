use worm::brain::{Anatomy, Sense::*};
use worm::evolve::{Genome, examine};
use worm::lab::class_members;
use worm::life::{LANES, Lesson, Score, Task, live, plate_of, setup};
use worm::worm::Worm;

#[test]
fn numb_worm_finds_no_salt() {
    let a = Anatomy::load();
    let g = Genome::read(&a, "models/worm.json".as_ref());
    let b = a.compile(&g.genes).numb(&[SaltUp, SaltDown]);
    let mean = (0..12)
        .map(|s| live(&b, &setup(5_000 + s), 60.0).salt)
        .sum::<f32>()
        / 12.0;
    assert!(mean < 0.1, "{mean}");
}

#[test]
fn still_worm_earns_nothing() {
    let a = Anatomy::load();
    let mut g = Genome::start(&a).genes;
    a.sections()
        .iter()
        .filter(|s| s.0 == "muscle")
        .for_each(|s| g[s.1.clone()].fill(-4.0));
    let s: Score = examine(&a, &g, Lesson::All, 0..2, 30.0);
    assert!(s.shape < 0.05, "{s:?}");
}

#[test]
fn dead_taste_cells_taste_nothing() {
    let a = Anatomy::load();
    let b = a.compile(&Genome::start(&a).genes);
    let nose = |peak: f32| {
        let mut d = plate_of(false);
        d.salt[0].x = [2.0; LANES];
        d.salt[0].tight = [0.1; LANES];
        d.salt[0].peak = [peak; LANES];
        let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &d, 1);
        class_members(&a, "ASEL")
            .into_iter()
            .chain(class_members(&a, "ASER"))
            .for_each(|i| w.mind.alive[i] = 0.0);
        (0..1000).for_each(|_| w.step(&b, &d));
        w.body.head
    };
    assert_eq!(nose(0.0), nose(80.0));
}

#[test]
fn drops_land_where_the_lesson_says() {
    for seed in [1, 2] {
        let s = setup(seed);
        let mut seen = [[false; LANES]; 2];
        for k in 0..4000 {
            let drip = s.drip(k);
            (0..2).for_each(|e| (0..LANES).for_each(|l| seen[e][l] |= drip[e][l] > 0.0));
        }
        for l in 0..LANES {
            assert_eq!(
                seen[0][l],
                matches!(s.task(l), Task::Drop | Task::Tail | Task::Both | Task::Rear)
            );
            assert_eq!(seen[1][l], s.task(l) == Task::Tail);
        }
    }
}

#[test]
fn salt_fades_only_where_the_lesson_says() {
    let s = setup(1);
    for l in 0..LANES {
        let least = (0..4000)
            .map(|k| s.salt(k)[l] / s.dish.salt_base[l])
            .fold(1.0, f32::min);
        assert_eq!(least < 0.9, s.task(l) == Task::Fade, "{least}");
    }
}
