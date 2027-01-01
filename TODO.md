# Todo

What the worm does now has to work first. Nothing here gets added before that.

### Next, as a check only

- [pokes](https://doi.org/10.1038/s41586-023-06683-4): real worms had each neuron poked while the rest were filmed. ours fails this. it picks the pairs that answer 0.56 of the time, a coin flip is 0.50, the wiring with no training 0.65, and our brain before training 0.62. so training loses some of what the wiring gives it. check is `data/atlas.py`, never trained on
- find out why AVB matters so little: killing it slows ours 12%, real worms 54%
- check the guesses in `FEEL` (`src/brain.rs`), which neurons feel which joints. the crawl leans on them

### Once the basics hold

- salt: real worms look for the level they grew up with, ours always wants more
- RIA: its axon follows back and belly head bends separately ([paper](https://www.nature.com/articles/nature11081), only read a summary), ours has one level for it
- stop training from losing it: hold strengths closer to the wiring first, and only then think about training on part of the pokes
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
