use clap::{Parser, Subcommand};
use std::time::Instant;
use worm::v1::{self, Setup, lab};

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// The original 10-neuron worm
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
        out: std::path::PathBuf,
    },
    /// Score every checkpoint and knockout on 400 unseen dishes
    Eval {
        #[arg(default_value = "models/v1.json")]
        model: std::path::PathBuf,
    },
    /// Simulated seconds per real second
    Bench,
}

fn main() {
    let Cmd::V1 { cmd } = Cli::parse().cmd;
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
