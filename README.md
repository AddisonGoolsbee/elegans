# elegans

A simulation of *C. elegans*, the 1 mm worm: its body, its senses and all 302 of its neurons, wired the way the real ones are. Training sets the connection strengths, because nobody has measured them.

Watch it: https://elegans.gools.be

Work in progress. It finds food by smell and salt by taste. It never backs up on its own, crawls too fast (0.28 mm/s, real worms do 0.17 to 0.24) and fails most neuron-killing tests.

### Real, guessed and missing

- Real: each neuron's position and shape on the page, which neurons connect, how many synapses, which muscles each one drives, most excitatory/inhibitory signs, published estimates of agar drag.
- Set by training: connection strengths, neuron time constants, and the sign of about a third of the chemical connections.
- Guessed: how strongly each sense responds, how head neurons feel the body bend, how much force muscle loses when it shortens fast, how hungry work makes the worm, how far food smell carries.
- Missing: light, humidity, pheromones, most neuropeptides, the third dimension. Throat, egg laying and gut are one number each.

### Run it

```
cargo build --release
cargo test --release
uv run data/build.py             # rebuild data/brain.json from the published tables
target/release/elegans train runs/mine.json --from models/seed.json
target/release/elegans score runs/mine.json   # on dishes it never trained on
target/release/elegans lab runs/mine.json     # against published measurements of real worms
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
- Speeds and stride rate: [Roberts et al. 2016](https://doi.org/10.7554/eLife.12572). Its neuron ablation results are kept out of training and used as the test.
