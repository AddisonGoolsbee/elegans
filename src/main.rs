use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::time::Instant;
use worm::brain::Anatomy;
use worm::evolve::{Course, Genome, Plan, evolve, examine, hone, learn};
use worm::exam::exam;
use worm::life::{Lesson, Score};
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
        /// Weight of finding salt next to crawling well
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
        /// Batches of 16 dishes per step
        #[arg(long, default_value_t = 2)]
        dishes: usize,
        #[arg(long, default_value_t = 0.02)]
        rate: f32,
        #[arg(long, default_value_t = 40.0)]
        seconds: f32,
        /// Share of a slope that survives each 10 ms back in time
        #[arg(long, default_value_t = 0.997)]
        keep: f32,
        /// Longest slope one worm may add
        #[arg(long, default_value_t = 0.3)]
        clip: f32,
        /// Random shift of every gene, in units of its scale, different for every batch of dishes
        #[arg(long, default_value_t = 0.0)]
        shake: f32,
        /// How fast to teach ten kinds of neuron to fire as recorded, next to the rate
        #[arg(long, default_value_t = 0.0)]
        cells: f32,
        /// Share of lives lived by worms that can't make some amine
        #[arg(long, default_value_t = 0.0)]
        mutants: f32,
        /// What to teach: gaits, then switch, hold and all
        #[arg(long, value_enum, default_value = "all")]
        lesson: Lesson,
        /// Prices of single parts of the score, as in turn=40,steer=4,salt=0
        #[arg(long, default_value = "")]
        worth: String,
        /// Weight of finding salt next to crawling well
        #[arg(long, default_value_t = 1.0)]
        seeking: f32,
        #[arg(long, default_value_t = 1)]
        seed: u32,
    },
    /// Improve a worm by small random changes that do better on the exam
    Hone {
        out: PathBuf,
        /// Worm to start from
        #[arg(long)]
        from: PathBuf,
        /// Worm whose skills must not be lost
        #[arg(long, default_value = "models/worm.json")]
        hold: PathBuf,
        /// Relatives to move some genes toward or away from
        #[arg(long)]
        kin: Vec<PathBuf>,
        #[arg(long, default_value_t = 1000)]
        tries: usize,
        #[arg(long, default_value_t = 1)]
        seed: u32,
    },
    /// Grade what worms do in dishes they never trained on, side by side
    Exam {
        models: Vec<PathBuf>,
        /// Which set of dishes. Training picks brains on 0
        #[arg(long, default_value_t = 1)]
        paper: u32,
    },
    /// Score a worm on dishes it never trained on
    Score { model: PathBuf },
    /// Compare a worm with published measurements of real ones
    Lab { model: PathBuf },
    /// Open the page on this machine with every brain in runs/, newest first
    Watch {
        #[arg(long, default_value_t = 9302)]
        port: u16,
    },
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
        Cmd::Learn { out, from, gens, dishes, rate, seconds, keep, clip, shake, cells, mutants, seeking, worth, lesson, seed } => {
            let a = Anatomy::load();
            let start = if out.exists() { Some(&out) } else { from.as_ref() };
            let g = start.map_or_else(|| Genome::start(&a), |p| Genome::read(&a, p));
            learn(&a, g, &Course { dishes, gens, rate, seconds, keep, clip, shake, cells, mutants, seeking, worth, lesson, seed }, &out);
        }
        Cmd::Hone { out, from, hold, kin, tries, seed } => {
            let a = Anatomy::load();
            let kin: Vec<Vec<f32>> = kin.iter().map(|k| Genome::read(&a, k).genes).collect();
            assert!(!out.exists(), "{} is there already", out.display());
            hone(&a, Genome::read(&a, &from), &Genome::read(&a, &hold).genes, &kin, tries, seed, &out);
        }
        Cmd::Exam { models, paper } => {
            let a = Anatomy::load();
            let all: Vec<_> = models.iter().map(|m| exam(&a, &Genome::read(&a, m).genes, paper)).collect();
            println!("{:34}{}  none to full marks", "", models.iter().map(|m| format!("{:>16}", m.file_stem().unwrap().to_string_lossy())).collect::<String>());
            let mut first = 0;
            for (k, (skill, _)) in all[0].skills().iter().enumerate() {
                println!("{:34}{}", skill.to_uppercase(), all.iter().map(|e| format!("{:14.0}%", 100.0 * e.skills()[k].1)).collect::<String>());
                for (i, m) in all[0].0.iter().enumerate().skip(first).take_while(|(_, m)| m.skill == *skill) {
                    first = i + 1;
                    let row: String = all.iter().map(|e| format!("{:9.2} ({:3.0}%)", e.0[i].value, 100.0 * e.0[i].credit())).collect();
                    println!("  {:32}{row}  {} to {}", m.name, m.scale.0, m.scale.1);
                }
            }
            println!("{:34}{}", "GRADE", all.iter().map(|e| format!("{:15.1}%", e.grade())).collect::<String>());
            println!("\nNever trained on or graded");
            for m in &models {
                let genes = Genome::read(&a, m).genes;
                let (r, right, clear) = worm::lab::untaught(&worm::lab::recorded(&a, &genes));
                println!("{}: other neurons match recordings {r:+.2}, {right} of {clear} the right way", m.display());
                println!("  touch neurons killed: speed ahead {:+.0}% (real about 0%)", 100.0 * worm::lab::untouching(&a, &genes));
                for x in worm::lab::ablations(&a, &genes) {
                    println!("  {} killed: speed ahead {:+.0}% (real {:+.0}%), back {:+.0}% (real {:+.0}%)", x.class, 100.0 * x.simulated[1], 100.0 * x.real[1], 100.0 * x.simulated[2], 100.0 * x.real[2]);
                }
            }
        }
        Cmd::Score { model } => {
            let a = Anatomy::load();
            let s = examine(&a, &Genome::read(&a, &model).genes, Lesson::All, 2_000_000..2_000_064, 60.0);
            Score::names().iter().zip(s.values()).for_each(|(n, v)| println!("{n:10} {v:.2}"));
            println!("{:10} {:.2}", "total", s.total(1.0));
        }
        Cmd::Lab { model } => {
            let a = Anatomy::load();
            let g = Genome::read(&a, &model);
            worm::lab::report(&a, g.generation, &g.genes).print();
        }
        Cmd::Watch { port } => worm::watch::serve(port),
        Cmd::Publish { model, dir } => {
            let a = Anatomy::load();
            let g = Genome::read(&a, &model);
            std::fs::create_dir_all(&dir).unwrap();
            let (gens, bytes) = worm::watch::stages(&a, &g);
            std::fs::write(dir.join("worm.bin"), bytes).unwrap();
            let report = worm::lab::report(&a, g.generation, &g.genes);
            let info = serde_json::json!({ "generations": gens, "lab": report, "chemicals": worm::brain::CHEMICALS });
            std::fs::write(dir.join("worm.json"), info.to_string()).unwrap();
            std::fs::copy("data/brain.json", dir.join("brain.json")).unwrap();
            println!("{} stages, generation {}", gens.len(), g.generation);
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
