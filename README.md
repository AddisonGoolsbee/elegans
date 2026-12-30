# elegans

A simulation of *C. elegans*, the 1 mm worm: its body, its senses and all 302 of its neurons, wired the way the real ones are. Evolution sets the connection strengths, because nobody has measured them.

Work in progress. The realistic worm crawls but can't find food yet.

### Real, guessed and missing

- Real: which neurons connect, how many synapses, which muscles each one drives, most excitatory/inhibitory signs, published estimates of agar drag.
- Set by evolution: connection strengths, neuron time constants, and the sign of about a third of the chemical connections.
- Guessed: how strongly each sense responds, how head neurons feel the body bend, the price of muscle work.
- Missing: light, humidity, pheromones, the third dimension.

### Run it

```
cargo build --release
cargo test --release
uv run data/build.py             # rebuild data/brain.json from the published tables
```

### The first worm

Ten made-up neurons that learned to crawl to food, from before any of this was realistic. Play with it: https://elegans.gools.be/v1/

```
target/release/elegans v1 eval   # score every checkpoint and knockout on 400 unseen dishes
target/release/elegans v1 train  # evolve a new one, about a minute
```

### Data

- Wiring: [Cook et al. 2019](https://doi.org/10.1038/s41586-019-1352-7), through [OpenWorm's ConnectomeToolbox](https://github.com/openworm/ConnectomeToolbox)
- Synapse signs: [Fenyves et al. 2020](https://doi.org/10.1371/journal.pcbi.1007974)
- Neurotransmitters: [eLife 95402](https://elifesciences.org/articles/95402)
- Amine receptors: Bentley et al. 2016, through ConnectomeToolbox
- Drag: [Boyle, Berri and Cohen 2012](https://doi.org/10.3389/fncom.2012.00010)
- Speeds and stride rate: [Roberts et al. 2016](https://doi.org/10.7554/eLife.12572). Its neuron ablation results are kept out of training and used as the test.
