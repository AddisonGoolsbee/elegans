# elegans

A simulation of *C. elegans*, the 1 mm worm: its body, its senses and all 302 of its neurons, wired the way the real ones are. Training sets the connection strengths, because nobody has measured them.

Watch it: https://elegans.gools.be

It does six things so far, each checked against filmed worms or with the sense behind it cut:

- Crawls with the shape, speed and stride of 12 filmed worms.
- Finds salt by taste, steering left or right as needed, also with repellent in the way.
- Backs away from repellent on its nose with the backward wave of 40 filmed reversals, and when a drop lands right on top of it.
- Turns after backing up, by different amounts.
- Backs up and turns when the taste of salt fades, which brings it back to salt it has passed.
- Backs away from a poke on the front half, and crawls about 1.2 times as fast after one on the tail, as real worms do.

Ten kinds of neuron are also taught to fire as much ahead and in reverse as they do in recordings of real worms. The other 53 recorded kinds are never trained on: of the 24 that clearly change when real worms back up, 18 change the right way here (correlation +0.37, `examples/recorded.rs`).

It can't smell or eat yet. It wants ever more salt, where real worms look for the level they grew up with. It circles the salt about 0.6 mm out instead of settling on it, reversing too often there. It misses salt 8 mm behind it. A second drop on its body 5 to 9 s after the first mostly does nothing, and with a drop every 3 to 8 s it takes in more repellent than a worm that can't taste it. It misses one in six pokes as short as 0.1 s. On a bare plate it almost never backs up unprompted, where real worms do about 4 times a minute. The worm on the page can't crawl without dopamine or serotonin, and [real mutants](https://web.mit.edu/horvitz/www/assets/publications/sawin2000.pdf) that make neither crawl as fast as any on a plate without food. The next one can. Killing AVB slows it by 13%, where real worms lose about half their speed. Killing some quiet sensory neurons stops it finding salt, which shouldn't happen. Skills come back one at a time, each once the ones before it hold up. The rest is in [TODO.md](TODO.md).

### Real, guessed and missing

- Real: each neuron's position and shape on the page, which neurons connect, how many synapses, which muscles each one drives, most excitatory/inhibitory signs, published estimates of agar drag.
- Set by training: connection strengths, neuron time constants, and the sign of about half of the chemical connections.
- Guessed: how strongly each sense responds, how head neurons feel the body bend, how much force muscle loses when it shortens fast, how hungry work makes the worm, how far food smell carries, how fast it can steer.
- Missing: light, humidity, pheromones, most neuropeptides, the third dimension. Throat, egg laying and gut are one number each.

### Run it

```
cargo build --release
cargo test --release
uv run data/build.py             # rebuild data/brain.json from the published tables
uv run data/crawl.py              # measure the crawl in recordings of real worms
target/release/elegans learn runs/mine.json --lesson gaits --dishes 2 --gens 5000 --rate 0.02 --seconds 16 --seeking 0 --cells 0.3   # from nothing to crawling both ways
target/release/elegans learn runs/mine.json --lesson switch --dishes 2 --gens 1500 --rate 0.01 --seeking 0 --cells 0.3              # then changing between the two
target/release/elegans learn runs/mine.json --lesson hold --dishes 2 --gens 4000 --rate 0.011 --seeking 10 --cells 0.3             # then salt
target/release/elegans learn runs/mine.json --lesson all --dishes 2 --gens 9000 --rate 0.01 --worth turn=40,steer=10,salt=0 --clip 3 --cells 0.3   # then brief drops, fading salt and pokes
target/release/elegans hone runs/honed.json --from runs/mine.json --tries 2000   # then small random changes, kept when the worm does better and loses nothing `models/worm.json` can do
cargo run --release --example fold runs/honed.json runs/fold 0.1   # if it falls apart in `--example mutants`, move the steady part of its amines into the neurons
target/release/elegans learn runs/fold-0.1.json --lesson all --gens 6000 --rate 0.006 --worth turn=40,steer=4,salt=0 --clip 3 --cells 0.3 --mutants 0.5   # then live half its lives without some
target/release/elegans exam runs/mine.json    # one grade for everything it can do, on dishes it never trained on
target/release/elegans lab runs/mine.json     # against published measurements of real worms
cargo run --release --example atlas runs/mine.json runs/pokes.csv 3 50 500 7 && uv run data/atlas.py runs/pokes.csv   # poke each neuron, against real worms
./build-web.sh runs/mine.json                 # put it on the page
./stamp.sh                                    # after editing anything in docs/, or browsers mix old and new files
```

### The first worm

Ten made-up neurons that learned to crawl to food, from before any of this was realistic. Play with it: https://elegans.gools.be/v1/

```
target/release/elegans v1 eval   # score every checkpoint and knockout on 400 unseen dishes
target/release/elegans v1 train  # evolve a new one, about a minute
```

### Data

- Wiring: [Cook et al. 2019](https://doi.org/10.1038/s41586-019-1352-7), through [OpenWorm's ConnectomeToolbox](https://github.com/openworm/ConnectomeToolbox)
- Neuron shapes: [OpenWorm's CElegansNeuroML](https://github.com/openworm/CElegansNeuroML), straightened by `data/shape.py`
- Synapse signs: [Fenyves et al. 2020](https://doi.org/10.1371/journal.pcbi.1007974)
- Neurotransmitters: [eLife 95402](https://elifesciences.org/articles/95402)
- Amine receptors: Bentley et al. 2016, through ConnectomeToolbox
- Neuropeptides: [ConnectomeToolbox's neuropeptide edge list](https://github.com/openworm/ConnectomeToolbox), 15 peptides
- Slowing on food: [Sawin et al. 2000](https://doi.org/10.1016/S0896-6273(00)81199-X)
- Muscle timing: [Butler et al. 2015](https://doi.org/10.1098/rsif.2014.0963), used only as a test
- Backward crawling from motor neurons that keep their own rhythm: [Gao et al. 2018](https://doi.org/10.7554/eLife.29915)
- Drag: [Boyle, Berri and Cohen 2012](https://doi.org/10.3389/fncom.2012.00010)
- Crawling and backing up: 19 recordings from the [Open Worm Movement Database](https://zenodo.org/communities/open-worm-movement-database), Schafer lab
- Touch on the tail: [Liu et al. 2022](https://arxiv.org/abs/2109.05303)
- Turning away through the belly side: [Broekmans et al. 2016](https://arxiv.org/abs/1603.04023)
- Steering: [Iino and Yoshida 2009](https://doi.org/10.1523/JNEUROSCI.3633-08.2009)
- Brain activity: 40 crawling worms, [Atanas, Kim et al. 2023](https://zenodo.org/records/19388374), measured by `data/neurons.py`
- Killing neurons: [Roberts et al. 2016](https://doi.org/10.7554/eLife.12572). Its neuron ablation results are kept out of training and used as the test.
