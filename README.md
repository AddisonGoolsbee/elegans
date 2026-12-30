# evolved-worm

A worm that taught itself to crawl to food. Its brain is 10 neurons, and evolution set every connection.

Play with it: https://addisongoolsbee.github.io/evolved-worm/v1/

Drop food, knock out neurons, block its smell, or rewind its training.

### Run it

```
cargo build --release
target/release/worm v1 eval      # score every checkpoint and knockout on 400 unseen dishes
target/release/worm v1 train     # evolve a new one from random wiring, about a minute
target/release/worm v1 bench
```

### What's learned and what's built in

The net only decides how far the head bends. It senses smell rising, smell falling, and its own head bend. The crawling rhythm and the steering came from evolution.

Built in: each body segment copies the bend of the one ahead, and sideways drag is 20x lengthwise drag, which turns that wave into motion. Muscles have a top speed and cost energy. Without those limits, evolution cheated by vibrating the head 5 times a second.
