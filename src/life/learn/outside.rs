//! A life forwards and backwards for a loss kept elsewhere: the loss reads what the worms did after each
//! step and says how it changes with each part of that. Takes as given what `study` does.
use super::*;

/// Parts of the worms after each step a loss can read and give slopes along, and how wide each is.
pub const PARTS: [(&str, usize); 8] = [
    ("level", NEURONS),
    ("muscle", MUSCLES),
    ("center", 2),
    ("head", 2),
    ("angle", LINKS),
    ("curvature", JOINTS),
    ("speed", 1),
    ("senses", SENSES),
];

/// One part of the worms, by its place in `PARTS`.
pub fn part(w: &Worm<LANES>, p: usize) -> &[Lanes] {
    match p {
        0 => &w.mind.level[..NEURONS],
        1 => &w.mind.muscle,
        2 => &w.body.center,
        3 => &w.body.head,
        4 => &w.body.angle,
        5 => &w.body.curvature,
        6 => std::slice::from_ref(&w.body.speed),
        7 => &w.senses,
        _ => panic!("no part {p}"),
    }
}

/// Slopes of the loss along the parts of the worms after one step.
pub struct Wants {
    level: [Lanes; NEURONS],
    muscle: [Lanes; MUSCLES],
    center: [Lanes; 2],
    head: [Lanes; 2],
    angle: [Lanes; LINKS],
    curvature: [Lanes; JOINTS],
    speed: Lanes,
    senses: [Lanes; SENSES],
}

impl Wants {
    fn new() -> Self {
        let z = [0.0; LANES];
        Self {
            level: [z; NEURONS],
            muscle: [z; MUSCLES],
            center: [z; 2],
            head: [z; 2],
            angle: [z; LINKS],
            curvature: [z; JOINTS],
            speed: z,
            senses: [z; SENSES],
        }
    }

    pub fn part(&mut self, p: usize) -> &mut [Lanes] {
        match p {
            0 => &mut self.level,
            1 => &mut self.muscle,
            2 => &mut self.center,
            3 => &mut self.head,
            4 => &mut self.angle,
            5 => &mut self.curvature,
            6 => std::slice::from_mut(&mut self.speed),
            7 => &mut self.senses,
            _ => panic!("no part {p}"),
        }
    }
}

/// What the way back needs of a life: the worms every `chunk` steps, and where drops fell.
pub struct Run {
    marks: Vec<Worm<LANES>>,
    fallen: Fallen,
    steps: usize,
    chunk: usize,
    /// Steps the scores of `life.rs` count, and what each worm was asked to do in each window of them.
    pub span: std::ops::Range<usize>,
    pub way: Vec<[Option<Way>; LANES]>,
}

/// Lives a life, showing `see` the worms after each step.
pub fn run(b: &Brain, set: &Setup, steps: usize, chunk: usize, mut see: impl FnMut(usize, &Worm<LANES>)) -> Run {
    assert!(chunk > 0);
    let span = scored(steps);
    let (mut marks, mut asks, mut far) = (vec![], Asks::default(), 0.0f32);
    let (_, fallen) = tape(b, set, steps, |k, w| {
        far = (0..LANES).map(|l| w.body.center[0][l].hypot(w.body.center[1][l])).fold(far, f32::max);
        if k % chunk == 0 && k < steps {
            marks.push(w.clone());
        }
        let Some(k) = k.checked_sub(1) else { return };
        if span.contains(&k) && (k - span.start) % WINDOW == 0 {
            asks.next(set, &w.body.center);
        }
        see(k, w);
    });
    assert!(far < set.dish.wall - 1.0, "slopes know nothing of the wall");
    Run { marks, fallen, steps, chunk, span, way: asks.way }
}

/// Runs a life backwards. `want` fills in the loss's slopes along the worms after a step, from the last
/// step to the first. Each chunk of the life is lived again on the way.
pub fn back(b: &Brain, set: &Setup, run: &Run, keep: f32, mut want: impl FnMut(usize, &mut Wants)) -> Slopes<LANES> {
    let z = [0.0f32; LANES];
    let stiff = joint_stiffness();
    let mut slopes = Slopes::new(b);
    let mut mind = Want::<LANES>::default();
    let mut body = body::Want { angle: [z; LINKS], center: [z; 2] };
    let mut rest = Rest { used_to: [z; 3], oxygen_was: z };
    let mut wants = Box::new(Wants::new());
    let mut d = set.dish.clone();
    let mut shots = Vec::with_capacity(run.chunk + 1);
    for (s, mark) in run.marks.iter().enumerate().rev() {
        let (start, end) = (s * run.chunk, ((s + 1) * run.chunk).min(run.steps));
        let mut w = mark.clone();
        shots.clear();
        shots.push(Shot::of(&w));
        for k in start..end {
            d.drip = set.drip(k);
            d.salt_base = set.salt(k);
            w.poke = set.touch(k);
            set.puddles(k, &run.fallen, &mut d);
            w.step(b, &d);
            shots.push(Shot::of(&w));
        }
        for k in (start..end).rev() {
            let (was, now) = (&shots[k - start], &shots[k - start + 1]);
            d.salt_base = set.salt(k);
            set.puddles(k, &run.fallen, &mut d);
            *wants = Wants::new();
            want(k, &mut wants);
            for i in 0..NEURONS {
                (0..LANES).for_each(|l| mind.level[i][l] += wants.level[i][l]);
            }
            for i in 0..MUSCLES {
                (0..LANES).for_each(|l| mind.muscle[i][l] += wants.muscle[i][l]);
            }
            hang(now, &wants.head, &[z; 2], &mut body);
            for a in 0..2 {
                (0..LANES).for_each(|l| body.center[a][l] += wants.center[a][l]);
            }
            for i in 0..LINKS {
                (0..LANES).for_each(|l| body.angle[i][l] += wants.angle[i][l]);
            }
            unbend(&wants.curvature, &mut body.angle);
            let (pull, tension) = body::back(&was.pose(), &now.pose(), &now.tension, &d.drag, &stiff, DT, &mut body, &wants.speed);
            mind.pull(&pull, &tension);
            let (mut senses, felt) = mind.back(
                b, &was.view(), &now.view(), &now.senses, &was.curvature, &mut was.noise.clone(), k as u32, &mut slopes,
            );
            for i in 0..SENSES {
                (0..LANES).for_each(|l| senses[i][l] += wants.senses[i][l]);
            }
            unbend(&felt, &mut body.angle);
            sense_back(b, was, &d, &senses, &mut rest, &mut body, &mut mind, &mut slopes);
            fade(keep, &mut mind, &mut body);
        }
    }
    slopes
}
