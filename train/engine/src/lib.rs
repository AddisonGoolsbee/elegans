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
use worm::life::learn::outside::{self, PARTS, Run};
use worm::life::learn::{Aim, study as rust_study};
use worm::life::{LANES, Score, Setup, TERMS, Way, live, setup};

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

/// Lives of 16 worms per seed, run forwards. `trajectory` holds each kept part as [worms, steps, width], or
/// [worms, steps] for speed, worm `16 * group + lane`. `back` takes slopes shaped the same.
#[pyclass]
struct Life {
    brain: Brain,
    genes: Vec<f32>,
    sets: Vec<Setup>,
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
        let mut kept = vec![];
        for name in &keep {
            let part = PARTS.iter().position(|p| p.0 == name).ok_or_else(|| PyValueError::new_err(format!("no part called {name}")))?;
            let columns = match (&neurons, name.as_str()) {
                (Some(n), "level") => n.clone(),
                _ => (0..PARTS[part].1).collect(),
            };
            if let Some(c) = columns.iter().find(|&&c| c >= PARTS[part].1) {
                return Err(PyValueError::new_err(format!("{name} has no column {c}")));
            }
            kept.push(Kept { part, columns });
        }
        let sets: Vec<Setup> = seeds.iter().map(|&s| setup(s)).collect();

        let arrays: Vec<Bound<'_, PyArrayDyn<f32>>> = kept.iter().map(|k| PyArrayDyn::zeros(py, shape(k, worms, steps), false)).collect();
        let sched = [vec![worms, steps, 2], vec![worms, steps, 2], vec![worms, steps]].map(|s| PyArrayDyn::<f32>::zeros(py, s, false));
        let mut writes: Vec<_> = arrays.iter().chain(&sched).map(|a| a.readwrite()).collect();
        let mut groups: Vec<Vec<&mut [f32]>> = (0..seeds.len()).map(|_| vec![]).collect();
        for w in &mut writes {
            let per = w.len() / seeds.len();
            for (g, c) in w.as_slice_mut()?.chunks_mut(per).enumerate() {
                groups[g].push(c);
            }
        }
        let widths: Vec<usize> = kept.iter().map(|k| k.columns.len()).chain([2, 2, 1]).collect();
        let runs: Vec<Run> = py.detach(|| {
            sets.par_iter()
                .zip(groups)
                .map(|(set, mut outs)| {
                    outside::run(&brain, set, steps, chunk, |k, w| {
                        let sched = [set.drip(k), set.touch(k)];
                        let salt = [set.salt(k)];
                        for (i, out) in outs.iter_mut().enumerate() {
                            let width = widths[i];
                            let src: &[Lanes] = match i.checked_sub(kept.len()) {
                                None => outside::part(w, kept[i].part),
                                Some(s @ 0..=1) => &sched[s],
                                Some(_) => &salt,
                            };
                            for l in 0..LANES {
                                let row = &mut out[(l * steps + k) * width..][..width];
                                match kept.get(i) {
                                    Some(kp) => row.iter_mut().zip(&kp.columns).for_each(|(o, &c)| *o = src[c][l]),
                                    None => row.iter_mut().zip(src).for_each(|(o, s)| *o = s[l]),
                                }
                            }
                        }
                    })
                })
                .collect()
        });
        drop(writes);

        let trajectory = PyDict::new(py);
        for (k, a) in kept.iter().zip(&arrays) {
            trajectory.set_item(PARTS[k.part].0, a)?;
        }
        let facts = PyDict::new(py);
        for (name, a) in ["drip", "poke", "salt_base"].iter().zip(&sched) {
            facts.set_item(name, a)?;
        }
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
        Ok(Self { brain, genes, sets, runs, kept, steps, trajectory: trajectory.unbind(), facts: facts.unbind() })
    }

    /// Slopes along the genes, summed over worms, from the loss's slopes along kept parts. `keep` is how much
    /// of a slope survives each step back through brain and bends, as in `study`.
    #[pyo3(signature = (wants, keep=1.0))]
    fn back<'py>(&self, py: Python<'py>, wants: &Bound<'py, PyDict>, keep: f32) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let worms = LANES * self.sets.len();
        let mut reads = vec![];
        for (name, v) in wants.iter() {
            let name: String = name.extract()?;
            let i = self.kept.iter().position(|k| PARTS[k.part].0 == name).ok_or_else(|| PyValueError::new_err(format!("{name} was not kept")))?;
            let a: PyReadonlyArrayDyn<f32> = v.extract()?;
            if a.shape() != shape(&self.kept[i], worms, self.steps).as_slice() {
                return Err(PyValueError::new_err(format!("{name} has shape {:?}", a.shape())));
            }
            reads.push((i, a));
        }
        let mut groups: Vec<Vec<(usize, &[f32])>> = (0..self.sets.len()).map(|_| vec![]).collect();
        for (i, a) in &reads {
            let per = a.len() / self.sets.len();
            for (g, c) in a.as_slice()?.chunks(per).enumerate() {
                groups[g].push((*i, c));
            }
        }
        let (steps, kept, brain) = (self.steps, &self.kept, &self.brain);
        let per_group: Vec<Vec<Lanes>> = py.detach(|| {
            self.sets
                .par_iter()
                .zip(&self.runs)
                .zip(groups)
                .map(|((set, run), ins)| {
                    let slopes = outside::back(brain, set, run, keep, |k, wants| {
                        for &(i, src) in &ins {
                            let (kp, width) = (&kept[i], kept[i].columns.len());
                            let dst = wants.part(kp.part);
                            for l in 0..LANES {
                                let row = &src[(l * steps + k) * width..][..width];
                                row.iter().zip(&kp.columns).for_each(|(s, &c)| dst[c][l] += s);
                            }
                        }
                    });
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
    Ok(())
}
