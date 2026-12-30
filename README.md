# elegans

A simulation of *C. elegans*, the 1 mm worm: its body, its senses and all 302 of its neurons, wired the way the real ones are. Training sets the connection strengths, because nobody has measured them.

Watch it: https://elegans.gools.be

It does four things so far, each checked against filmed worms or with the sense behind it cut:

- Crawls with the shape, speed and stride of 12 filmed worms.
- Finds salt by taste, steering left or right as needed. 88 to 93% of worms get within 0.5 mm in 4 minutes, 6% when there is none and none with their taste cells killed.
- Backs away from repellent on its nose with the backward wave of 40 filmed reversals, and crawls on forward once its tail is in it too.
- Turns sharply after backing up, curling head to tail as deep as filmed worms do. 84% find salt behind a patch of repellent.

It can't smell, eat or feel touch yet. It loops around the salt once it arrives, and often wanders off for good if the drop is narrow. Its sharp turns are all nearly the same size and always toward the belly, where real ones vary. Skills come back one at a time, each once the ones before it hold up.

### Real, guessed and missing

- Real: each neuron's position and shape on the page, which neurons connect, how many synapses, which muscles each one drives, most excitatory/inhibitory signs, published estimates of agar drag.
- Set by training: connection strengths, neuron time constants, and the sign of about a third of the chemical connections.
- Guessed: how strongly each sense responds, how head neurons feel the body bend, how much force muscle loses when it shortens fast, how hungry work makes the worm, how far food smell carries, how fast it can steer.
- Missing: light, humidity, pheromones, most neuropeptides, the third dimension. Throat, egg laying and gut are one number each.

### Run it

```
cargo build --release
cargo test --release
uv run data/build.py             # rebuild data/brain.json from the published tables
uv run data/crawl.py              # measure the crawl in recordings of real worms
target/release/elegans learn runs/mine.json --lesson gaits --seeking 0 --seconds 16 --keep 0.997   # from nothing to crawling both ways in a few minutes
target/release/elegans learn runs/mine.json --lesson switch --seeking 0 --keep 0.997              # then changing between the two
target/release/elegans learn runs/mine.json --lesson all --keep 0.997                             # then salt and brief drops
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
- Crawling and backing up: 19 recordings from the [Open Worm Movement Database](https://zenodo.org/communities/open-worm-movement-database), Schafer lab
- Steering: [Iino and Yoshida 2009](https://doi.org/10.1523/JNEUROSCI.3633-08.2009)
- Killing neurons: [Roberts et al. 2016](https://doi.org/10.7554/eLife.12572). Its neuron ablation results are kept out of training and used as the test.
