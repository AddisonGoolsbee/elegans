//! Pokes every neuron of a held worm for half a second and writes how the others answer over 30 s, as `neuron,neuron,...` rows, one per poked neuron.
use rayon::prelude::*;
use worm::{body::JOINTS, brain::{Anatomy, Mind, NEURONS, SENSES}, dish::Dish, evolve::Genome, lanes::Noise, worm::Worm};

const L: usize = 16;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (out, push) = (&args[1], args[2].parse::<f32>().unwrap());
    let (long, span, seed) = (args[3].parse::<usize>().unwrap(), args[4].parse::<usize>().unwrap(), args[5].parse::<u32>().unwrap());
    let a = Anatomy::load();
    let genes = if args[0] == "start" { a.start.clone() } else { Genome::read(&a, args[0].as_ref()).genes };
    let b = a.compile(&genes);
    let dish = Dish::<L, 1>::blank();
    let mut w = Worm::new([0.0; L], [0.0; L], [0.0; L], &dish, 1);
    (0..2000).for_each(|_| w.step(&b, &dish));
    let senses: [[f32; L]; SENSES] = std::array::from_fn(|s| [w.senses[s].iter().sum::<f32>() / L as f32; L]);
    let live = |poked: Option<usize>| {
        let (mut m, mut noise) = (Mind::<L>::default(), Noise::new(seed));
        let (mut sum, mut sq) = (vec![[0.0f32; L]; NEURONS], vec![[0.0f32; L]; NEURONS]);
        for k in 0..2000 + span {
            m.inject = poked.filter(|_| (2000..2000 + long).contains(&k)).map(|i| (i, [push; L])).into_iter().collect();
            m.step(&b, &senses, &[[0.0; L]; JOINTS], &mut noise);
            if k >= 2000 {
                for i in 0..NEURONS {
                    for l in 0..L {
                        sum[i][l] += m.fire[i][l] / span as f32;
                        sq[i][l] += m.fire[i][l] * m.fire[i][l] / span as f32;
                    }
                }
            }
        }
        (sum, sq)
    };
    let (rest, sq) = live(None);
    let spread: Vec<f32> = (0..NEURONS).map(|i| ((0..L).map(|l| sq[i][l] - rest[i][l] * rest[i][l]).sum::<f32>() / L as f32).max(0.0).sqrt()).collect();
    let rows: Vec<String> = (0..NEURONS).into_par_iter().map(|j| {
        let (sum, _) = live(Some(j));
        let cells: Vec<String> = (0..NEURONS).map(|i| {
            let gap = (0..L).map(|l| sum[i][l] - rest[i][l]).sum::<f32>() / L as f32;
            format!("{:.5}", gap / (spread[i] + 0.01))
        }).collect();
        format!("{},{}", a.neurons[j].name, cells.join(","))
    }).collect();
    let names: Vec<&str> = a.neurons.iter().map(|n| n.name.as_str()).collect();
    std::fs::write(out, format!("poked,{}\n{}\n", names.join(","), rows.join("\n"))).unwrap();
}
