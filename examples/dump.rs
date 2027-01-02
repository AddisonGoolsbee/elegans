//! Runs of the simulator, step by step, for the JAX copy in `train/` to match.
//! Writes `<name>.bin` (little-endian f32) and `<name>.json` (where each array sits) into the given folder.
use worm::brain::{Anatomy, Mind, MUSCLES, NEURONS, SENSES};
use worm::body::JOINTS;
use worm::evolve::Genome;
use worm::lanes::Noise;
use worm::life::learn::{Aim, study};
use worm::life::{Asks, DROPS, LANES, Score, Setup, TERMS, Way, live, setup};
use worm::worm::Worm;

type Lanes = [f32; LANES];

#[derive(Default)]
struct Out {
    data: Vec<f32>,
    index: Vec<String>,
}

impl Out {
    fn put(&mut self, name: &str, shape: &[usize], v: impl IntoIterator<Item = f32>) {
        let at = self.data.len();
        self.data.extend(v);
        assert_eq!(self.data.len() - at, shape.iter().product::<usize>(), "{name}");
        self.index.push(format!("{:?}: {{\"shape\": {:?}, \"at\": {at}}}", name, shape));
    }

    fn rows(&mut self, name: &str, rows: &[Vec<Lanes>]) {
        self.put(name, &[rows.len(), rows[0].len(), LANES], rows.iter().flatten().flatten().copied());
    }

    fn save(self, dir: &str, name: &str) {
        let bytes: Vec<u8> = self.data.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(format!("{dir}/{name}.bin"), bytes).unwrap();
        std::fs::write(format!("{dir}/{name}.json"), format!("{{{}}}", self.index.join(", "))).unwrap();
    }
}

fn brain(a: &Anatomy, genes: &[f32], dir: &str) {
    const STEPS: usize = 300;
    let b = a.compile(genes);
    let mut m = Mind::<LANES>::default();
    let mut noise = Noise::<LANES>::new(7);
    let mut o = Out::default();
    let mut draws = vec![];
    let mut probe = noise.clone();
    for _ in 0..3 * NEURONS {
        draws.push(probe.next());
    }
    o.put("draws", &[3 * NEURONS, LANES], draws.iter().flatten().copied());
    let (mut senses, mut bends, mut level, mut muscle, mut chemical, mut organ, mut tired) =
        (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    for k in 0..STEPS {
        let t = k as f32;
        let s: [Lanes; SENSES] = std::array::from_fn(|i| std::array::from_fn(|l| 0.8 * (0.01 * t * (i + 1) as f32 + l as f32).sin()));
        let c: [Lanes; JOINTS] = std::array::from_fn(|j| std::array::from_fn(|l| 5.0 * (0.05 * t + 0.3 * j as f32 + l as f32).sin()));
        m.step(&b, &s, &c, &mut noise);
        senses.push(s.to_vec());
        bends.push(c.to_vec());
        level.push(m.level[..NEURONS].to_vec());
        muscle.push(m.muscle.to_vec());
        chemical.push(m.chemical[..19].to_vec());
        organ.push(m.organ.to_vec());
        tired.push(m.tired.to_vec());
    }
    o.rows("senses", &senses);
    o.rows("curvature", &bends);
    o.rows("level", &level);
    o.rows("muscle", &muscle);
    o.rows("chemical", &chemical);
    o.rows("organ", &organ);
    o.rows("tired", &tired);
    o.save(dir, "brain");
}

fn life(a: &Anatomy, genes: &[f32], seed: u32, seconds: f32, slopes: bool, dir: &str, name: &str) {
    let set: Setup = setup(seed);
    let b = a.compile(genes);
    let steps = (seconds / 0.01) as usize;
    let mut o = Out::default();
    let d = &set.dish;
    o.put("seed", &[1], [seed as f32]);
    o.put("task", &[LANES], (0..LANES).map(|l| set.task(l) as usize as f32));
    o.put("heading", &[LANES], set.heading);
    o.put("start", &[LANES], set.start);
    o.put("drag", &[2, LANES], d.drag.iter().flatten().copied());
    o.put("wall", &[1], [d.wall]);
    let blob = |x: &worm::dish::Blob<LANES>| [x.x, x.y, x.peak, x.tight];
    o.put("salt", &[4, LANES], blob(&d.salt[0]).iter().flatten().copied());
    let w = &d.lawn[0];
    o.put("lawn", &[4, LANES], [w.x, w.y, w.radius, w.density].iter().flatten().copied());
    o.put("warmth", &[3, LANES], [d.warmth, d.warmth_slope[0], d.warmth_slope[1]].iter().flatten().copied());
    o.put("salt_base0", &[LANES], d.salt_base);

    let mut dish = set.dish.clone();
    let mut worm = Worm::new([0.0; LANES], [0.0; LANES], set.heading, &set.dish, seed);
    let mut asks = Asks::default();
    let (mut fallen, mut bad) = (vec![], vec![]);
    let (mut drip, mut salt, mut poke) = (vec![], vec![], vec![]);
    let (mut center, mut head, mut angle, mut bend, mut speed) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut level, mut muscle, mut senses, mut hunger) = (vec![], vec![], vec![], vec![]);
    let span = 200..200 + (steps - 200) / 1089 * 1089;
    for k in 0..steps {
        dish.drip = set.drip(k);
        dish.salt_base = set.salt(k);
        worm.poke = set.touch(k);
        set.rain(k, &worm.body.head, &worm.body.center, &mut fallen);
        set.puddles(k, &fallen, &mut dish);
        bad.push(dish.repellent.iter().flat_map(blob).collect::<Vec<Lanes>>());
        worm.step(&b, &dish);
        if span.contains(&k) && (k - span.start) % 363 == 0 {
            asks.next(&set, &worm.body.center);
        }
        drip.push(dish.drip.to_vec());
        salt.push(vec![dish.salt_base]);
        poke.push(worm.poke.to_vec());
        center.push(worm.body.center.to_vec());
        head.push(worm.body.head.to_vec());
        angle.push(worm.body.angle.to_vec());
        bend.push(worm.body.curvature.to_vec());
        speed.push(vec![worm.body.speed]);
        level.push(worm.mind.level[..NEURONS].to_vec());
        muscle.push(worm.mind.muscle[..MUSCLES].to_vec());
        senses.push(worm.senses.to_vec());
        hunger.push(vec![worm.hunger]);
    }
    for (n, r) in [("drip", &drip), ("salt_base", &salt), ("poke", &poke), ("center", &center), ("head", &head)] {
        o.rows(n, r);
    }
    for (n, r) in [("angle", &angle), ("curvature", &bend), ("speed", &speed), ("level", &level), ("muscle", &muscle)] {
        o.rows(n, r);
    }
    o.rows("senses", &senses);
    o.rows("hunger", &hunger);
    o.rows("repellent", &bad);
    o.put("drops", &[1], [DROPS as f32]);
    let code = |w: &Option<Way>| match w {
        Some(Way::Ahead) => 0.0,
        Some(Way::Back) => 1.0,
        None => 2.0,
    };
    o.put("way", &[asks.way.len(), LANES], asks.way.iter().flatten().map(code));
    o.put("span", &[2], [span.start as f32, span.end as f32]);
    o.put("score", &[TERMS], live(&b, &set, seconds).values());
    if slopes {
        for (t, name) in Score::names().iter().enumerate().filter(|(_, n)| ["shape", "salt", "clean"].contains(n)) {
            let price: [f32; TERMS] = std::array::from_fn(|i| if i == t { 1.0 } else { 0.0 });
            let s = study(a, genes, &set, seconds, &Aim { price, keep: 1.0 }).0;
            o.put(&format!("slope_{name}"), &[s.len(), LANES], s.iter().flatten().copied());
        }
    }
    o.save(dir, name);
}

fn main() {
    let dir = std::env::args().nth(1).expect("folder to write into");
    std::fs::create_dir_all(&dir).unwrap();
    let a = Anatomy::load();
    let real = Genome::read(&a, "models/worm.json".as_ref()).genes;
    let mut test = Genome::read(&a, "tests/brain.json".as_ref()).genes;
    test.iter_mut().zip(a.limits()).for_each(|(g, [lo, hi])| *g = g.max(lo + 0.05).min(hi - 0.05));
    let mut o = Out::default();
    o.put("worm", &[real.len()], real.iter().copied());
    o.put("test", &[test.len()], test.iter().copied());
    o.save(&dir, "genes");
    brain(&a, &real, &dir);
    life(&a, &real, 1, 40.0, false, &dir, "life_worm_1");
    life(&a, &real, 2, 40.0, false, &dir, "life_worm_2");
    for seed in [1, 2, 4] {
        life(&a, &test, seed, 14.0, true, &dir, &format!("life_test_{seed}"));
    }
}
