//! The web page on this machine, with every brain in `runs/` as training writes it.
use crate::brain::{Anatomy, CHEMICALS};
use crate::evolve::Genome;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::UNIX_EPOCH;
use tiny_http::{Header, Request, Response, Server};

/// Generation numbers and genes of every saved stage, back to back.
pub fn stages(a: &Anatomy, g: &Genome) -> (Vec<usize>, Vec<u8>) {
    let mut all = vec![(0, &a.start)];
    all.extend(g.history.iter().filter(|h| h.0 > 0 && h.0 < g.generation).map(|h| (h.0, &h.1)));
    all.push((g.generation, &g.genes));
    (all.iter().map(|s| s.0).collect(), all.iter().flat_map(|s| s.1.iter()).flat_map(|v| v.to_le_bytes()).collect())
}

fn age(p: &Path) -> u64 {
    p.metadata().and_then(|m| m.modified()).map_or(0, |t| t.duration_since(UNIX_EPOCH).unwrap().as_secs())
}

fn files(kind: &str) -> Vec<(u64, PathBuf)> {
    let mut v: Vec<_> = ["runs", "models"]
        .iter()
        .filter_map(|d| std::fs::read_dir(d).ok())
        .flatten()
        .map(|f| f.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == kind) && p.file_stem().is_some_and(|n| n != "v1" && n != "test"))
        .map(|p| (age(&p), p))
        .collect();
    v.sort_by(|a, b| b.cmp(a));
    v
}

type Labs = Arc<Mutex<HashMap<(PathBuf, u64), Value>>>;

fn answer(a: &Anatomy, labs: &Labs, url: &str) -> Option<(Vec<u8>, &'static str)> {
    let brains = files("json");
    let pick = |name: &str| brains.iter().find(|b| b.1.to_str() == Some(name));
    let json = |v: Value| Some((v.to_string().into_bytes(), "application/json"));
    if url == "/live/list" {
        let list: Vec<Value> = brains.iter().map(|(t, p)| json!({ "name": p, "time": t })).collect();
        let log = files("log").first().map(|(t, p)| {
            let text = std::fs::read_to_string(p).unwrap_or_default();
            let lines: Vec<&str> = text.lines().rev().take(3).collect();
            json!({ "name": p, "time": t, "lines": lines.into_iter().rev().collect::<Vec<_>>() })
        });
        return json(json!({ "brains": list, "log": log, "chemicals": CHEMICALS }));
    }
    if let Some(name) = url.strip_prefix("/live/brain/") {
        let (gens, bytes) = stages(a, &Genome::read(a, &pick(name)?.1));
        let mut out = (gens.len() as u32).to_le_bytes().to_vec();
        gens.iter().for_each(|g| out.extend((*g as u32).to_le_bytes()));
        out.extend(bytes);
        return Some((out, "application/octet-stream"));
    }
    if let Some(name) = url.strip_prefix("/live/lab/") {
        let (t, p) = pick(name)?;
        let key = (p.clone(), *t);
        if let Some(v) = labs.lock().unwrap().get(&key) {
            return json(v.clone());
        }
        let g = Genome::read(a, p);
        let v = serde_json::to_value(crate::lab::report(a, g.generation, &g.genes)).unwrap();
        labs.lock().unwrap().insert(key, v.clone());
        return json(v);
    }
    let path = if url.ends_with('/') { format!("{url}index.html") } else { url.to_string() };
    if path.contains("..") {
        return None;
    }
    let kind = match path.rsplit('.').next()? {
        "html" => "text/html; charset=utf-8",
        "js" => "text/javascript",
        "css" => "text/css",
        "wasm" => "application/wasm",
        "json" => "application/json",
        _ => "application/octet-stream",
    };
    let file = if path == "/worm.wasm" { "target/live.wasm".into() } else { format!("docs{path}") };
    Some((std::fs::read(file).ok()?, kind))
}

fn reply(a: &Anatomy, labs: &Labs, r: Request) {
    let url = r.url().split('?').next().unwrap().to_string();
    let header = |k: &str, v: &str| Header::from_bytes(k, v).unwrap();
    let sent = match answer(a, labs, &url) {
        Some((body, kind)) => {
            r.respond(Response::from_data(body).with_header(header("Content-Type", kind)).with_header(header("Cache-Control", "no-store")))
        }
        None => r.respond(Response::from_string("not found").with_status_code(404)),
    };
    if let Err(e) = sent {
        eprintln!("{url}: {e}");
    }
}

pub fn serve(port: u16) {
    rayon::ThreadPoolBuilder::new().num_threads(2).build_global().unwrap();
    let server = Arc::new(Server::http(("127.0.0.1", port)).unwrap_or_else(|e| panic!("port {port}: {e}")));
    let a = Arc::new(Anatomy::load());
    let labs = Labs::default();
    println!("http://localhost:{port}");
    let threads: Vec<_> = (0..4)
        .map(|_| {
            let (server, a, labs) = (server.clone(), a.clone(), labs.clone());
            std::thread::spawn(move || {
                for r in server.incoming_requests() {
                    reply(&a, &labs, r);
                }
            })
        })
        .collect();
    threads.into_iter().for_each(|t| t.join().unwrap());
}
