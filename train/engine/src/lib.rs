//! The Rust worm for Python: lives run forwards with what a loss reads handed out as arrays, then backwards
//! with the loss's slopes along those arrays, giving slopes along the genes.
use numpy::{PyArray1, PyArray2, PyArrayDyn, PyArrayMethods, PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::sync::OnceLock;
use worm::brain::{Anatomy, Brain, DT};
use worm::evolve::Genome;
use worm::dish::{Blob, Dish};
use worm::life::learn::outside::{self, EVENTS, Given, PARTS, Run};
use worm::life::learn::{Aim, study as rust_study};
use worm::life::{DROPS, LANES, Score, Setup, TERMS, Way, live, setup};

type Lanes = [f32; LANES];

fn anatomy() -> &'static Anatomy {
    static A: OnceLock<Anatomy> = OnceLock::new();
    A.get_or_init(Anatomy::load)
}

fn genes_of(genes: &PyReadonlyArray1<f32>) -> PyResult<Vec<f32>> {
    let g = genes.as_slice()?.to_vec();
    if g.len() != anatomy().at.len {
        return Err(PyValueError::new_err(format!("{} genes, the anatomy has {}", g.len(), anatomy().at.len)));
    }
    Ok(g)
}

/// Sums slopes over worms and groups, in f64.
fn total(per_group: Vec<Vec<Lanes>>) -> Vec<f32> {
    let mut out = vec![0.0f64; anatomy().at.len];
    for g in &per_group {
        for (o, s) in out.iter_mut().zip(g) {
            *o += s.iter().map(|&x| x as f64).sum::<f64>();
        }
    }
    out.into_iter().map(|x| x as f32).collect()
}

/// A part kept from a life: its place in `PARTS`, and which of its columns.
struct Kept {
    part: usize,
    columns: Vec<usize>,
}

fn kept_of(keep: &[String], neurons: &Option<Vec<usize>>) -> PyResult<Vec<Kept>> {
    let mut kept = vec![];
    for name in keep {
        let part = PARTS.iter().position(|p| p.0 == name).ok_or_else(|| PyValueError::new_err(format!("no part called {name}")))?;
        let columns = match (neurons, name.as_str()) {
            (Some(n), "level") => n.clone(),
            _ => (0..PARTS[part].1).collect(),
        };
        if let Some(c) = columns.iter().find(|&&c| c >= PARTS[part].1) {
            return Err(PyValueError::new_err(format!("{name} has no column {c}")));
        }
        kept.push(Kept { part, columns });
    }
    Ok(kept)
}

/// Writes one step of a part for 16 worms into their rows of [worms, steps, width], all columns or those picked.
fn put(out: &mut [f32], steps: usize, k: usize, src: &[Lanes], columns: Option<&[usize]>) {
    let width = columns.map_or(src.len(), |c| c.len());
    for l in 0..LANES {
        let row = &mut out[(l * steps + k) * width..][..width];
        match columns {
            Some(c) => row.iter_mut().zip(c).for_each(|(o, &c)| *o = src[c][l]),
            None => row.iter_mut().zip(src).for_each(|(o, s)| *o = s[l]),
        }
    }
}

/// Splits arrays of all worms into each group's rows.
fn by_group<'a>(arrays: &'a mut [numpy::PyReadwriteArrayDyn<'_, f32>], groups: usize) -> PyResult<Vec<Vec<&'a mut [f32]>>> {
    let mut out: Vec<Vec<&mut [f32]>> = (0..groups).map(|_| vec![]).collect();
    for a in arrays {
        let per = a.len() / groups;
        for (g, c) in a.as_slice_mut()?.chunks_mut(per).enumerate() {
            out[g].push(c);
        }
    }
    Ok(out)
}

/// Where each batch of 16 worms lives.
enum Worlds {
    Seeds(Vec<Setup>),
    Given(Vec<Given>),
}

impl Worlds {
    fn groups(&self) -> usize {
        match self {
            Worlds::Seeds(s) => s.len(),
            Worlds::Given(g) => g.len(),
        }
    }
}

/// Lives of 16 worms per seed or per given batch, run forwards. `trajectory` holds each kept part as
/// [worms, steps, width], or [worms, steps] for speed, worm `16 * group + lane`. `back` takes slopes shaped the same.
#[pyclass]
struct Life {
    brain: Brain,
    genes: Vec<f32>,
    worlds: Worlds,
    runs: Vec<Run>,
    kept: Vec<Kept>,
    steps: usize,
    #[pyo3(get)]
    trajectory: Py<PyDict>,
    #[pyo3(get)]
    facts: Py<PyDict>,
}

fn shape(k: &Kept, worms: usize, steps: usize) -> Vec<usize> {
    if PARTS[k.part].0 == "speed" { vec![worms, steps] } else { vec![worms, steps, k.columns.len()] }
}

fn trajectory_of<'py>(py: Python<'py>, kept: &[Kept], arrays: &[Bound<'py, PyArrayDyn<f32>>]) -> PyResult<Bound<'py, PyDict>> {
    let t = PyDict::new(py);
    for (k, a) in kept.iter().zip(arrays) {
        t.set_item(PARTS[k.part].0, a)?;
    }
    Ok(t)
}

/// One batch's slice of an array of all worms, [worms, ...] with `inner` numbers per worm.
fn rows<'a>(a: &'a PyReadonlyArrayDyn<'_, f32>, g: usize, inner: usize) -> PyResult<&'a [f32]> {
    Ok(&a.as_slice()?[g * LANES * inner..][..LANES * inner])
}

fn check(name: &str, a: &PyReadonlyArrayDyn<'_, f32>, want: &[usize]) -> PyResult<()> {
    if a.shape() != want {
        return Err(PyValueError::new_err(format!("{name} has shape {:?}, wants {want:?}", a.shape())));
    }
    Ok(())
}

#[pymethods]
impl Life {
    /// `keep` names parts from `parts()`. `neurons` picks the columns of `level`, all of them if left out.
    /// The way back lives each `chunk` steps again, so only every `chunk`th state is kept.
    #[new]
    #[pyo3(signature = (genes, seeds, seconds, keep, neurons=None, chunk=100))]
    fn new(
        py: Python<'_>, genes: PyReadonlyArray1<f32>, seeds: Vec<u32>, seconds: f32, keep: Vec<String>, neurons: Option<Vec<usize>>,
        chunk: usize,
    ) -> PyResult<Self> {
        if chunk == 0 || seeds.is_empty() {
            return Err(PyValueError::new_err("chunk and seeds must not be empty"));
        }
        let genes = genes_of(&genes)?;
        let brain = anatomy().compile(&genes);
        let steps = (seconds / DT) as usize;
        let worms = LANES * seeds.len();
        let kept = kept_of(&keep, &neurons)?;
        let sets: Vec<Setup> = seeds.iter().map(|&s| setup(s)).collect();

        let arrays: Vec<Bound<'_, PyArrayDyn<f32>>> = kept.iter().map(|k| PyArrayDyn::zeros(py, shape(k, worms, steps), false)).collect();
        let sched = [vec![worms, steps, 2], vec![worms, steps, 2], vec![worms, steps]].map(|s| PyArrayDyn::<f32>::zeros(py, s, false));
        let mut writes: Vec<_> = arrays.iter().chain(&sched).map(|a| a.readwrite()).collect();
        let groups = by_group(&mut writes, seeds.len())?;
        let runs: Vec<Run> = py.detach(|| {
            sets.par_iter()
                .zip(groups)
                .map(|(set, mut outs)| {
                    outside::run(&brain, set, steps, chunk, |k, w| {
                        let (parts, sched) = outs.split_at_mut(kept.len());
                        for (out, kp) in parts.iter_mut().zip(&kept) {
                            put(out, steps, k, outside::part(w, kp.part), Some(&kp.columns));
                        }
                        put(sched[0], steps, k, &set.drip(k), None);
                        put(sched[1], steps, k, &set.touch(k), None);
                        put(sched[2], steps, k, &[set.salt(k)], None);
                    })
                })
                .collect()
        });
        drop(writes);

        let facts = PyDict::new(py);
        for (name, a) in ["drip", "poke", "salt_base"].iter().zip(&sched) {
            facts.set_item(name, a)?;
        }
        let drops = sets.iter().map(outside::plate_drops).max().unwrap();
        if drops > 0 {
            let plate = PyArrayDyn::<f32>::zeros(py, vec![worms, steps, drops, 4], false);
            let mut write = [plate.readwrite()];
            let groups = by_group(&mut write, seeds.len())?;
            py.detach(|| {
                sets.par_iter().zip(&runs).zip(groups).for_each(|((set, run), mut out)| {
                    outside::plate(set, run, |k, blobs| {
                        for l in 0..LANES {
                            let row = &mut out[0][(l * steps + k) * drops * 4..][..drops * 4];
                            for (b, o) in blobs.iter().zip(row.chunks_mut(4)) {
                                o.copy_from_slice(&[b.x[l], b.y[l], b.peak[l], b.tight[l]]);
                            }
                        }
                    })
                })
            });
            drop(write);
            facts.set_item("repellent", plate)?;
        }
        let events: Vec<Vec<i32>> = sets
            .iter()
            .zip(&runs)
            .enumerate()
            .flat_map(|(g, (set, run))| outside::events(set, run).into_iter().map(move |(l, k, e)| vec![(g * LANES + l) as i32, k as i32, e as i32]))
            .collect();
        facts.set_item("events", if events.is_empty() { numpy::PyArray2::<i32>::zeros(py, [0, 3], false) } else { PyArray2::from_vec2(py, &events)? })?;
        let per_worm = |f: &dyn Fn(&Setup, usize) -> f32| -> Vec<f32> { sets.iter().flat_map(|s| (0..LANES).map(move |l| f(s, l))).collect() };
        facts.set_item("task", PyArray1::from_vec(py, per_worm(&|s, l| s.task(l) as usize as f32)))?;
        facts.set_item("start", PyArray1::from_vec(py, per_worm(&|s, l| s.start[l])))?;
        let salt: Vec<Vec<f32>> = sets.iter().flat_map(|s| (0..LANES).map(move |l| vec![s.dish.salt[0].x[l], s.dish.salt[0].y[l]])).collect();
        facts.set_item("salt", PyArray2::from_vec2(py, &salt)?)?;
        let code = |w: &Option<Way>| match w {
            Some(Way::Ahead) => 0.0f32,
            Some(Way::Back) => 1.0,
            None => 2.0,
        };
        let way: Vec<Vec<f32>> =
            (0..runs[0].way.len()).map(|i| runs.iter().flat_map(|r| r.way[i].iter().map(code)).collect()).collect();
        facts.set_item("way", PyArray2::from_vec2(py, &way)?)?;
        facts.set_item("span", (runs[0].span.start, runs[0].span.end))?;
        let trajectory = trajectory_of(py, &kept, &arrays)?.unbind();
        Ok(Self { brain, genes, worlds: Worlds::Seeds(sets), runs, kept, steps, trajectory, facts: facts.unbind() })
    }

    /// Lives in dishes given from outside, in the form `sim.worm.rollout` takes, worms a multiple of 16: `drag`
    /// [worms, 2], `salt` [worms, drops, 4] as x, y, peak, tight, `heading` [worms], `noise` [worms] where each
    /// worm's noise starts, and per step `salt_base` [worms, steps], `drip` and `poke` [worms, steps, 2] and
    /// `repellent` [worms, steps, drops, 4]. Step k of the trajectory is the worm after the dish of step k.
    #[staticmethod]
    #[pyo3(signature = (genes, drag, salt, heading, noise, salt_base, drip, poke, repellent, keep, neurons=None, chunk=100))]
    fn given(
        py: Python<'_>, genes: PyReadonlyArray1<f32>, drag: PyReadonlyArrayDyn<f32>, salt: PyReadonlyArrayDyn<f32>,
        heading: PyReadonlyArrayDyn<f32>, noise: PyReadonlyArray1<u32>, salt_base: PyReadonlyArrayDyn<f32>,
        drip: PyReadonlyArrayDyn<f32>, poke: PyReadonlyArrayDyn<f32>, repellent: PyReadonlyArrayDyn<f32>, keep: Vec<String>,
        neurons: Option<Vec<usize>>, chunk: usize,
    ) -> PyResult<Self> {
        let [worms, steps] = salt_base.shape().try_into().map_err(|_| PyValueError::new_err("salt_base should be [worms, steps]"))?;
        if worms == 0 || worms % LANES != 0 || steps == 0 || chunk == 0 {
            return Err(PyValueError::new_err(format!("{worms} worms and {steps} steps: worms must be a multiple of {LANES}")));
        }
        let (salts, blobs) = (salt.shape().get(1).copied().unwrap_or(0), repellent.shape().get(2).copied().unwrap_or(0));
        if salts > DROPS || blobs > DROPS {
            return Err(PyValueError::new_err(format!("at most {DROPS} drops of salt or repellent")));
        }
        check("drag", &drag, &[worms, 2])?;
        check("salt", &salt, &[worms, salts, 4])?;
        check("heading", &heading, &[worms])?;
        check("drip", &drip, &[worms, steps, 2])?;
        check("poke", &poke, &[worms, steps, 2])?;
        check("repellent", &repellent, &[worms, steps, blobs, 4])?;
        if noise.len() != worms {
            return Err(PyValueError::new_err("noise should be [worms]"));
        }
        let genes = genes_of(&genes)?;
        let brain = anatomy().compile(&genes);
        let kept = kept_of(&keep, &neurons)?;
        let lanes = |f: &dyn Fn(usize) -> f32| -> Lanes { std::array::from_fn(f) };
        let mut worlds = vec![];
        for g in 0..worms / LANES {
            let (dr, sa, he) = (rows(&drag, g, 2)?, rows(&salt, g, salts * 4)?, rows(&heading, g, 1)?);
            let (sb, di, po, re) = (rows(&salt_base, g, steps)?, rows(&drip, g, steps * 2)?, rows(&poke, g, steps * 2)?, rows(&repellent, g, steps * blobs * 4)?);
            let mut dish = Dish::<LANES, DROPS>::blank();
            dish.drag = [0, 1].map(|c| lanes(&|l| dr[l * 2 + c]));
            for (i, b) in dish.salt.iter_mut().enumerate().take(salts) {
                let at = |c: usize| lanes(&|l| sa[(l * salts + i) * 4 + c]);
                *b = Blob { x: at(0), y: at(1), peak: at(2), tight: at(3) };
            }
            let pair = |a: &[f32], k: usize| [0, 1].map(|c| lanes(&|l| a[(l * steps + k) * 2 + c]));
            let repellent = (0..steps * blobs)
                .map(|kb| {
                    let at = |c: usize| lanes(&|l| re[(l * steps * blobs + kb) * 4 + c]);
                    Blob { x: at(0), y: at(1), peak: at(2), tight: at(3) }
                })
                .collect();
            worlds.push(Given {
                dish,
                heading: lanes(&|l| he[l]),
                noise: std::array::from_fn(|l| noise.as_slice().unwrap()[g * LANES + l]),
                drip: (0..steps).map(|k| pair(di, k)).collect(),
                poke: (0..steps).map(|k| pair(po, k)).collect(),
                salt_base: (0..steps).map(|k| lanes(&|l| sb[l * steps + k])).collect(),
                repellent,
                blobs,
            });
        }
        let arrays: Vec<Bound<'_, PyArrayDyn<f32>>> = kept.iter().map(|k| PyArrayDyn::zeros(py, shape(k, worms, steps), false)).collect();
        let mut writes: Vec<_> = arrays.iter().map(|a| a.readwrite()).collect();
        let groups = by_group(&mut writes, worlds.len())?;
        let runs: Vec<Run> = py.detach(|| {
            worlds
                .par_iter()
                .zip(groups)
                .map(|(given, mut outs)| {
                    outside::run_given(&brain, given, chunk, |k, w| {
                        for (out, kp) in outs.iter_mut().zip(&kept) {
                            put(out, steps, k, outside::part(w, kp.part), Some(&kp.columns));
                        }
                    })
                })
                .collect()
        });
        drop(writes);
        let trajectory = trajectory_of(py, &kept, &arrays)?.unbind();
        Ok(Self { brain, genes, worlds: Worlds::Given(worlds), runs, kept, steps, trajectory, facts: PyDict::new(py).unbind() })
    }

    /// Slopes along the genes, summed over worms, from the loss's slopes along kept parts. `keep` is how much
    /// of a slope survives each step back through brain and bends, as in `study`.
    #[pyo3(signature = (wants, keep=1.0))]
    fn back<'py>(&self, py: Python<'py>, wants: &Bound<'py, PyDict>, keep: f32) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let groups = self.worlds.groups();
        let worms = LANES * groups;
        let mut reads = vec![];
        for (name, v) in wants.iter() {
            let name: String = name.extract()?;
            let i = self.kept.iter().position(|k| PARTS[k.part].0 == name).ok_or_else(|| PyValueError::new_err(format!("{name} was not kept")))?;
            let a: PyReadonlyArrayDyn<f32> = v.extract()?;
            check(&name, &a, &shape(&self.kept[i], worms, self.steps))?;
            reads.push((i, a));
        }
        let mut ins: Vec<Vec<(usize, &[f32])>> = (0..groups).map(|_| vec![]).collect();
        for (i, a) in &reads {
            let per = a.len() / groups;
            for (g, c) in a.as_slice()?.chunks(per).enumerate() {
                ins[g].push((*i, c));
            }
        }
        let (steps, kept, brain) = (self.steps, &self.kept, &self.brain);
        let fill = |ins: &[(usize, &[f32])], k: usize, wants: &mut outside::Wants| {
            for &(i, src) in ins {
                let (kp, width) = (&kept[i], kept[i].columns.len());
                let dst = wants.part(kp.part);
                for l in 0..LANES {
                    let row = &src[(l * steps + k) * width..][..width];
                    row.iter().zip(&kp.columns).for_each(|(s, &c)| dst[c][l] += s);
                }
            }
        };
        let per_group: Vec<Vec<Lanes>> = py.detach(|| {
            (0..groups)
                .into_par_iter()
                .zip(ins)
                .map(|(g, ins)| {
                    let run = &self.runs[g];
                    let slopes = match &self.worlds {
                        Worlds::Seeds(s) => outside::back(brain, &s[g], run, keep, |k, w| fill(&ins, k, w)),
                        Worlds::Given(w) => outside::back_given(brain, &w[g], run, keep, |k, x| fill(&ins, k, x)),
                    };
                    anatomy().gene_slopes(&self.genes, brain, &slopes)
                })
                .collect()
        });
        Ok(PyArray1::from_vec(py, total(per_group)))
    }
}

/// `study` from Rust: slopes of the priced score along the genes, summed over worms.
#[pyfunction]
#[pyo3(signature = (genes, seeds, seconds, price, keep=1.0))]
fn study<'py>(py: Python<'py>, genes: PyReadonlyArray1<f32>, seeds: Vec<u32>, seconds: f32, price: Vec<f32>, keep: f32) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let genes = genes_of(&genes)?;
    let price: [f32; TERMS] = price.try_into().map_err(|_| PyValueError::new_err(format!("price needs {TERMS} parts")))?;
    let per_group = py.detach(|| seeds.par_iter().map(|&s| rust_study(anatomy(), &genes, &setup(s), seconds, &Aim { price, keep }).0).collect());
    Ok(PyArray1::from_vec(py, total(per_group)))
}

/// The score terms of `life.rs` for each seed, [seeds, terms].
#[pyfunction]
fn score<'py>(py: Python<'py>, genes: PyReadonlyArray1<f32>, seeds: Vec<u32>, seconds: f32) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let b = anatomy().compile(&genes_of(&genes)?);
    let rows: Vec<Vec<f32>> = py.detach(|| seeds.par_iter().map(|&s| live(&b, &setup(s), seconds).values().to_vec()).collect());
    Ok(PyArray2::from_vec2(py, &rows)?)
}

/// Genes saved in a genome file.
#[pyfunction]
fn genome<'py>(py: Python<'py>, path: &str) -> Bound<'py, PyArray1<f32>> {
    PyArray1::from_vec(py, Genome::read(anatomy(), path.as_ref()).genes)
}

/// Least and most each gene can be, [genes, 2].
#[pyfunction]
fn limits<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let rows: Vec<Vec<f32>> = anatomy().limits().iter().map(|r| r.to_vec()).collect();
    Ok(PyArray2::from_vec2(py, &rows)?)
}

/// How far each gene usually moves: training steps are in these units.
#[pyfunction]
fn scale<'py>(py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
    PyArray1::from_vec(py, anatomy().scale.clone())
}

#[pymodule]
fn engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // `study` built here overflows rayon's usual 2 MB stacks, and dies of it with a stray signal.
    rayon::ThreadPoolBuilder::new().stack_size(64 << 20).build_global().map_err(|e| PyValueError::new_err(e.to_string()))?;
    m.add_class::<Life>()?;
    m.add_function(wrap_pyfunction!(study, m)?)?;
    m.add_function(wrap_pyfunction!(score, m)?)?;
    m.add_function(wrap_pyfunction!(genome, m)?)?;
    m.add_function(wrap_pyfunction!(limits, m)?)?;
    m.add_function(wrap_pyfunction!(scale, m)?)?;
    m.add("PARTS", PARTS.map(|p| (p.0, p.1)).to_vec())?;
    m.add("TERMS", Score::names().to_vec())?;
    m.add("NEURONS", anatomy().neurons.iter().map(|n| n.name.clone()).collect::<Vec<_>>())?;
    m.add("LANES", LANES)?;
    m.add("DROPS", DROPS)?;
    m.add("EVENTS", EVENTS.to_vec())?;
    Ok(())
}
