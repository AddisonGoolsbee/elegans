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

/// What can happen to a worm at a step of a life of `setup`.
pub const EVENTS: [&str; 7] = ["nose drop", "tail drop", "front touch", "rear touch", "fade", "rise", "rain"];

/// When things happened in a life of `setup`, as `drip`, `touch`, `salt` and `rain` make them: lane, step and
/// which of `EVENTS`, by step. A drop that builds up is listed where it starts, at nothing. Nothing that began
/// before the life is listed.
pub fn events(set: &Setup, run: &Run) -> Vec<(usize, usize, usize)> {
    let mut out = vec![];
    let times = |first: isize, period: Option<usize>| {
        let every = period.map_or(isize::MAX, |p| p as isize);
        (0..).map(move |j: isize| first.saturating_add(j.saturating_mul(every))).take_while(|&k| k < run.steps as isize).filter(|&k| k >= 0)
    };
    for l in 0..LANES {
        let (strong, long, first) = set.drop[l];
        let task = set.task(l);
        let period = set.gap[l].checked_mul(WINDOW);
        let at = (SETTLE_STEPS + first * WINDOW) as isize;
        let (tail, late) = set.tail[l];
        let mut put = |k: isize, e: usize| out.push((l, k as usize, e));
        if set.soaks[l] {
            for k in times(at - DELAY as isize, period).filter(|_| strong > 0.0) {
                put(k, 0);
                if tail > 0.0 {
                    put(k, 1);
                }
            }
        } else {
            let wait = if set.lead[l] > 0 { WINDOW - set.lead[l] } else { 0 } as isize;
            let start = at + wait - DELAY as isize;
            let nose: Vec<isize> = match () {
                _ if strong == 0.0 || matches!(task, Task::Front | Task::Rear) => vec![],
                _ if long == usize::MAX => vec![if first == 0 { 0 } else { start }],
                _ => times(start, period).collect(),
            };
            nose.iter().for_each(|&k| put(k, 0));
            if tail > 0.0 {
                if set.soaked[l] {
                    nose.iter().for_each(|&k| put(k, 1));
                } else {
                    times(start + (late * WINDOW) as isize, None).for_each(|k| put(k, 1));
                }
            }
        }
        let touch = match task {
            Task::Front => Some(2),
            Task::Rear => Some(3),
            _ => None,
        };
        if let Some(e) = touch.filter(|_| long > 0) {
            times(at - DELAY as isize, Some(set.gap[l].min(1000) * WINDOW)).for_each(|k| put(k, e));
        }
        if set.fade[l] != 0.0 {
            times(at - FADING as isize, period).for_each(|k| put(k, 4));
        } else if set.jump[l].0 != 1.0 {
            set.jump[l].1.iter().filter(|&&k| k < run.steps).for_each(|&k| put(k as isize, 5));
        }
    }
    for (k, at) in &run.fallen {
        (0..LANES).filter(|&l| at[0][l].is_finite()).for_each(|l| out.push((l, *k, 6)));
    }
    out.sort_by_key(|&(l, k, _)| (k, l));
    out
}

/// How many drops of repellent a life of `setup` can have on its plate at once.
pub fn plate_drops(set: &Setup) -> usize {
    if set.lanes(Task::Rain).next().is_some() {
        return DROPS;
    }
    set.dish.repellent.iter().rposition(|r| r.peak.iter().any(|&p| p != 0.0)).map_or(0, |i| i + 1)
}

/// The repellent on the plate at each step of a life of `setup`.
pub fn plate(set: &Setup, run: &Run, mut see: impl FnMut(usize, &[Blob<LANES>; DROPS])) {
    let mut d = set.dish.clone();
    for k in 0..run.steps {
        set.puddles(k, &run.fallen, &mut d);
        see(k, &d.repellent);
    }
}

/// What the worms meet at each step: a dish from `setup`, or one given from outside.
trait World {
    fn dish(&self) -> &Dish<LANES, DROPS>;
    fn deal(&self, k: usize, d: &mut Dish<LANES, DROPS>, poke: &mut [Lanes; 2]);
}

struct Dealt<'a> {
    set: &'a Setup,
    fallen: &'a Fallen,
}

impl World for Dealt<'_> {
    fn dish(&self) -> &Dish<LANES, DROPS> {
        &self.set.dish
    }

    fn deal(&self, k: usize, d: &mut Dish<LANES, DROPS>, poke: &mut [Lanes; 2]) {
        d.drip = self.set.drip(k);
        d.salt_base = self.set.salt(k);
        *poke = self.set.touch(k);
        self.set.puddles(k, self.fallen, d);
    }
}

/// A dish and what happens in it, step by step, from outside: 16 worms.
pub struct Given {
    /// Drag, drops of salt and the wall. Its background salt is the first step's.
    pub dish: Dish<LANES, DROPS>,
    pub heading: Lanes,
    /// Where each worm's noise starts.
    pub noise: [u32; LANES],
    pub drip: Vec<[Lanes; 2]>,
    pub poke: Vec<[Lanes; 2]>,
    pub salt_base: Vec<Lanes>,
    /// Repellent on the plate at each step, `blobs` drops a step.
    pub repellent: Vec<Blob<LANES>>,
    pub blobs: usize,
}

impl World for Given {
    fn dish(&self) -> &Dish<LANES, DROPS> {
        &self.dish
    }

    fn deal(&self, k: usize, d: &mut Dish<LANES, DROPS>, poke: &mut [Lanes; 2]) {
        d.drip = self.drip[k];
        d.salt_base = self.salt_base[k];
        *poke = self.poke[k];
        d.repellent[..self.blobs].copy_from_slice(&self.repellent[k * self.blobs..][..self.blobs]);
    }
}

/// Lives a given life, showing `see` the worms after each step.
pub fn run_given(b: &Brain, g: &Given, chunk: usize, mut see: impl FnMut(usize, &Worm<LANES>)) -> Run {
    assert!(chunk > 0 && g.blobs <= DROPS);
    let steps = g.salt_base.len();
    assert!(g.drip.len() == steps && g.poke.len() == steps && g.repellent.len() == steps * g.blobs);
    let mut d = g.dish.clone();
    d.salt_base = g.salt_base[0];
    let mut w = Worm::new([0.0; LANES], [0.0; LANES], g.heading, &d, 0);
    w.noise = Noise::of(g.noise);
    let (mut marks, mut far) = (vec![], 0.0f32);
    for k in 0..steps {
        far = (0..LANES).map(|l| w.body.center[0][l].hypot(w.body.center[1][l])).fold(far, f32::max);
        if k % chunk == 0 {
            marks.push(w.clone());
        }
        g.deal(k, &mut d, &mut w.poke);
        w.step(b, &d);
        see(k, &w);
    }
    far = (0..LANES).map(|l| w.body.center[0][l].hypot(w.body.center[1][l])).fold(far, f32::max);
    assert!(far < g.dish.wall - 1.0, "slopes know nothing of the wall");
    Run { marks, fallen: vec![], steps, chunk, span: 0..0, way: vec![] }
}

/// Runs a life backwards. `want` fills in the loss's slopes along the worms after a step, from the last
/// step to the first. Each chunk of the life is lived again on the way.
pub fn back(b: &Brain, set: &Setup, run: &Run, keep: f32, want: impl FnMut(usize, &mut Wants)) -> Slopes<LANES> {
    back_in(b, &Dealt { set, fallen: &run.fallen }, run, keep, want)
}

/// The same for a given life.
pub fn back_given(b: &Brain, g: &Given, run: &Run, keep: f32, want: impl FnMut(usize, &mut Wants)) -> Slopes<LANES> {
    back_in(b, g, run, keep, want)
}

fn back_in(b: &Brain, world: &impl World, run: &Run, keep: f32, mut want: impl FnMut(usize, &mut Wants)) -> Slopes<LANES> {
    let z = [0.0f32; LANES];
    let stiff = joint_stiffness();
    let mut slopes = Slopes::new(b);
    let mut mind = Want::<LANES>::default();
    let mut body = body::Want { angle: [z; LINKS], center: [z; 2] };
    let mut rest = Rest { used_to: [z; 3], oxygen_was: z };
    let mut wants = Box::new(Wants::new());
    let mut d = world.dish().clone();
    let mut poke = [z; 2];
    let mut shots = Vec::with_capacity(run.chunk + 1);
    for (s, mark) in run.marks.iter().enumerate().rev() {
        let (start, end) = (s * run.chunk, ((s + 1) * run.chunk).min(run.steps));
        let mut w = mark.clone();
        shots.clear();
        shots.push(Shot::of(&w));
        for k in start..end {
            world.deal(k, &mut d, &mut w.poke);
            w.step(b, &d);
            shots.push(Shot::of(&w));
        }
        for k in (start..end).rev() {
            let (was, now) = (&shots[k - start], &shots[k - start + 1]);
            world.deal(k, &mut d, &mut poke);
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
