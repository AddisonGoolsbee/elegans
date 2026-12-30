use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::time::Instant;
use worm::brain::Anatomy;
use worm::evolve::{Course, Genome, Plan, evolve, examine, learn};
use worm::life::Score;
use worm::v1::{self, Setup, lab};

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Evolve connection strengths, resuming from the output file if it exists
    Train {
        out: PathBuf,
        /// Worm to start from
        #[arg(long)]
        from: Option<PathBuf>,
        #[arg(long, default_value_t = 1000)]
        gens: usize,
        #[arg(long, default_value_t = 64)]
        pairs: usize,
        #[arg(long, default_value_t = 0.03)]
        sigma: f32,
        #[arg(long, default_value_t = 0.003)]
        rate: f32,
        #[arg(long, default_value_t = 40.0)]
        seconds: f32,
        /// Weight of finding, fleeing and feeding next to plain crawling
        #[arg(long, default_value_t = 1.0)]
        seeking: f32,
        #[arg(long, default_value_t = 1)]
        seed: u32,
    },
    /// Improve a worm by running its lives backwards, resuming from the output file if it exists
    Learn {
        out: PathBuf,
        /// Worm to start from
        #[arg(long)]
        from: Option<PathBuf>,
        #[arg(long, default_value_t = 500)]
        gens: usize,
        /// Dishes per step, each lived twice
        #[arg(long, default_value_t = 2)]
        dishes: usize,
        #[arg(long, default_value_t = 0.02)]
        rate: f32,
        #[arg(long, default_value_t = 40.0)]
        seconds: f32,
        /// Share of a slope that survives each 10 ms back in time
        #[arg(long, default_value_t = 0.99)]
        keep: f32,
        /// Longest slope one worm may add
        #[arg(long, default_value_t = 0.3)]
        clip: f32,
        #[arg(long, default_value_t = 1)]
        seed: u32,
    },
    /// Score a worm on dishes it never trained on
    Score { model: PathBuf },
    /// Compare a worm with published measurements of real ones
    Lab { model: PathBuf },
    /// Write the web page's data: genomes over training, lab results, wiring
    Publish {
        model: PathBuf,
        #[arg(default_value = "docs/data")]
        dir: PathBuf,
    },
    /// The first worm, with 10 made-up neurons
    V1 {
        #[command(subcommand)]
        cmd: V1,
    },
}

#[derive(Subcommand)]
enum V1 {
    /// Evolve one from random wiring
    Train {
        #[arg(long, default_value_t = 1)]
        seed: u32,
        #[arg(long, default_value_t = 450)]
        gens: usize,
        #[arg(long, default_value = "runs/v1.json")]
        out: PathBuf,
    },
    /// Score every checkpoint and knockout on 400 unseen dishes
    Eval {
        #[arg(default_value = "models/v1.json")]
        model: PathBuf,
    },
    /// Simulated seconds per real second
    Bench,
}

fn main() {
    match Cli::parse().cmd {
        Cmd::Train { out, from, gens, pairs, sigma, rate, seconds, seeking, seed } => {
            let a = Anatomy::load();
            let start = if out.exists() { Some(&out) } else { from.as_ref() };
            let g = start.map_or_else(|| Genome::start(&a), |p| Genome::read(&a, p));
            evolve(&a, g, &Plan { pairs, gens, sigma, rate, seconds, seeking, seed }, &out);
        }
        Cmd::Learn { out, from, gens, dishes, rate, seconds, keep, clip, seed } => {
            let a = Anatomy::load();
            let start = if out.exists() { Some(&out) } else { from.as_ref() };
            let g = start.map_or_else(|| Genome::start(&a), |p| Genome::read(&a, p));
            learn(&a, g, &Course { dishes, gens, rate, seconds, keep, clip, seed }, &out);
        }
        Cmd::Score { model } => {
            let a = Anatomy::load();
            let s = examine(&a, &Genome::read(&a, &model).genes, 2_000_000..2_000_064, 60.0);
            Score::names().iter().zip(s.values()).for_each(|(n, v)| println!("{n:10} {v:.2}"));
            println!("{:10} {:.2}", "total", s.total(1.0));
        }
        Cmd::Lab { model } => {
            let a = Anatomy::load();
            let g = Genome::read(&a, &model);
            worm::lab::report(&a, g.generation, &g.genes).print();
        }
        Cmd::Publish { model, dir } => {
            let a = Anatomy::load();
            let g = Genome::read(&a, &model);
            std::fs::create_dir_all(&dir).unwrap();
            let mut stages = vec![(0, a.start.clone())];
            stages.extend(g.history.iter().filter(|h| h.0 > 0 && h.0 < g.generation).cloned());
            stages.push((g.generation, g.genes.clone()));
            let bytes: Vec<u8> = stages.iter().flat_map(|s| &s.1).flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(dir.join("worm.bin"), bytes).unwrap();
            let gens: Vec<usize> = stages.iter().map(|s| s.0).collect();
            let report = worm::lab::report(&a, g.generation, &g.genes);
            let info = serde_json::json!({ "generations": gens, "lab": report, "muscles": a.muscles,
                "chemicals": worm::brain::CHEMICALS });
            std::fs::write(dir.join("worm.json"), info.to_string()).unwrap();
            std::fs::copy("data/brain.json", dir.join("brain.json")).unwrap();
            println!("{} stages, generation {}", stages.len(), g.generation);
        }
        Cmd::V1 { cmd } => first_worm(cmd),
    }
}

fn first_worm(cmd: V1) {
    match cmd {
        V1::Train { seed, gens, out } => {
            let model = lab::train(seed, gens);
            std::fs::create_dir_all(out.parent().unwrap()).unwrap();
            std::fs::write(&out, serde_json::to_string(&model).unwrap()).unwrap();
            println!("wrote {}", out.display());
        }
        V1::Eval { model } => {
            let m: lab::Model = serde_json::from_str(&std::fs::read_to_string(model).unwrap()).unwrap();
            let seeds = lab::dishes();
            for (g, p) in m.gens.iter().zip(&m.genomes) {
                println!("gen {g:4}  {:.2}", lab::foods_per_minute(p, &seeds, Setup::default()));
            }
            let best = m.genomes.last().unwrap();
            let blind = Setup { smell: false, ..Setup::default() };
            println!("no smell  {:.2}", lab::foods_per_minute(best, &seeds, blind));
            for i in 0..v1::N {
                let set = Setup { kill: Some(i), ..Setup::default() };
                println!("no neuron {:2}  {:.2}", i + 1, lab::foods_per_minute(best, &seeds, set));
            }
        }
        V1::Bench => {
            let m: lab::Model = serde_json::from_str(include_str!("../models/v1.json")).unwrap();
            let seeds: Vec<u32> = (0..20_000).collect();
            let t = Instant::now();
            lab::foods_per_minute(m.genomes.last().unwrap(), &seeds, Setup::default());
            println!("{:.0} simulated seconds per second", 60.0 * 20_000.0 / t.elapsed().as_secs_f64());
        }
    }
}
