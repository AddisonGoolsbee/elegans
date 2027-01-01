# Todo

What the worm does now has to work first. Nothing here gets added before that.

### Next, as a check only

- poke each neuron in ours and compare with the [signal propagation atlas](https://www.nature.com/articles/s41586-023-06683-4), which did that in real worms. no training on it, same as killing neurons. ours needs a calcium filter and a scale per neuron first
- find out why AVB matters so little: killing it slows ours 12%, real worms 54%
- check the guesses in `FEEL` (`src/brain.rs`), which neurons feel which joints. the crawl leans on them

### Once the basics hold

- salt: real worms look for the level they grew up with, ours always wants more
- RIA: its axon follows back and belly head bends separately ([paper](https://www.nature.com/articles/nature11081), only read a summary), ours has one level for it
- train on part of the atlas, keep the rest as a check
- back up unprompted now and then, about 4 times a minute on a bare plate
- learning during life

### Later

- smell, then eating and the gut
- neuropeptides that carry a signal. holding them at their average only costs about 2 points on the exam, holding the amines costs 16 to 17
- roaming and dwelling
- egg laying
- spikes in AWA, once smell is on
- head lift and roll, left and right muscles are averaged now
- grooves and slime trails
