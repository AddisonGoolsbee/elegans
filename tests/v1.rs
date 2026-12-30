use serde::Deserialize;
use worm::v1::{Setup, episode, lab};

#[derive(Deserialize)]
struct Reference {
    foods: Vec<f64>,
    abl: Vec<f64>,
    median_first: f64,
    traj: Vec<[f64; 3]>,
    foods5: f64,
}

fn load() -> (lab::Model, Reference) {
    (
        serde_json::from_str(include_str!("../models/v1.json")).unwrap(),
        serde_json::from_str(include_str!("v1_reference.json")).unwrap(),
    )
}

#[test]
fn same_path_as_python_for_28_seconds() {
    let (m, r) = load();
    let mut path = vec![];
    let o = episode(m.genomes.last().unwrap(), 5, Setup::default(), |k, p| {
        if k % 100 == 0 {
            path.push(p);
        }
    });
    let gap = path.iter().zip(&r.traj).take(8).flat_map(|(a, b)| (0..3).map(|i| (a[i] - b[i]).abs())).fold(0.0, f64::max);
    assert!(gap < 1e-6, "gap {gap}");
    assert_eq!(o.foods as f64, r.foods5);
}

#[test]
fn same_scores_as_python() {
    let (m, r) = load();
    let seeds = lab::dishes();
    for (p, want) in m.genomes.iter().zip(&r.foods) {
        let got = lab::foods_per_minute(p, &seeds, Setup::default());
        assert!((got - want).abs() < 0.02, "{got} vs {want}");
    }
    let best = m.genomes.last().unwrap();
    for (i, want) in r.abl[2..].iter().enumerate() {
        let got = lab::foods_per_minute(best, &seeds, Setup { kill: Some(i), ..Setup::default() });
        assert!((got - want).abs() < 0.03, "neuron {i}: {got} vs {want}");
    }
    let mut first: Vec<f64> = seeds
        .iter()
        .map(|&s| episode(best, s, Setup { stop_at_first: true, ..Setup::default() }, |_, _| ()).first)
        .collect();
    first.sort_by(f64::total_cmp);
    assert!((0.5 * (first[199] + first[200]) - r.median_first).abs() < 0.1);
}
