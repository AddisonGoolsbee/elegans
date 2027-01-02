"""Score terms as plain functions of a trajectory, batch first. Only `shape` and `salt` from `life.rs` so far."""
import jax.numpy as jnp
import numpy as np

WINDOW = 363
BEND = np.array([8.0, 10.5, 10.5, 10.2, 9.8, 9.0, 8.2, 7.7, 7.3, 7.1, 6.7, 6.7, 6.8, 7.0, 6.8, 6.6, 6.3, 6.3, 6.3,
                 6.3, 6.2, 5.9, 5.5, 5.2], np.float32)
PHASE = np.array([4.35, 3.97, 3.45, 3.02, 2.58, 2.21, 1.82, 1.45, 1.09, 0.76, 0.43, 0.0, -0.46, -0.89, -1.35, -1.78,
                  -2.15, -2.54, -2.96, -3.39, -3.84, -4.21, -4.66, -4.86], np.float32)
POWER = len(BEND) * WINDOW / 2.0
SALT = 1
RAIN = 8
BEHIND = 9
LATE = 0.5


def fit_shape(curvature):
    """`Fit::shape` of one window of crawling, [..., WINDOW, JOINTS] to [...]."""
    x = curvature / BEND
    t = np.float32(2.0 * np.pi) * 2.0 * np.arange(WINDOW, dtype=np.float32) / WINDOW
    c, s = jnp.cos(t)[:, None], jnp.sin(t)[:, None]
    total, square = x.sum(-2), (x * x).sum(-2)
    xc, xs = (x * c).sum(-2), (x * s).sum(-2)
    pc, ps = np.cos(PHASE), np.sin(PHASE)
    bx = (xc * pc - xs * ps).sum(-1)
    by = (xc * ps + xs * pc).sum(-1)
    spread = square.sum(-1) - (total * total).sum(-1) / WINDOW
    return (2.0 * jnp.sqrt(bx * bx + by * by) - spread) / POWER


def shape(curvature, way, span_start):
    """Fit to the real crawl over windows asked to crawl ahead. `way` is [windows, worms], 0 for ahead, taken as
    given as in Rust."""
    windows = way.shape[0]
    part = curvature[:, span_start : span_start + windows * WINDOW]
    part = part.reshape(part.shape[0], windows, WINDOW, part.shape[-1])
    ahead = (jnp.asarray(way).T == 0).astype(jnp.float32)
    return (fit_shape(part) * ahead).sum() / jnp.maximum(ahead.sum(), 1.0)


def salt(center, task, salt_xy, start):
    """Share of the way to the salt covered, over the second half of the life, on salt dishes."""
    steps = center.shape[1]
    late = int(LATE * steps)
    on = (jnp.asarray(task) == SALT).astype(jnp.float32)
    d = center[:, late:] - salt_xy[:, None, :]
    far = jnp.sqrt((d * d).sum(-1))
    got = jnp.maximum(1.0 - far / start[:, None], -3.0)
    return (got.sum(1) * on).sum() / (steps - late) / jnp.maximum(on.sum(), 1.0)


def clean(head, repellent, task, span):
    """Minus the repellent at the nose, over the scored steps, on dishes with repellent lying on the plate.
    `repellent` is the drops at each step, [worms, steps, DROPS, 4], taken as given."""
    start, end = span
    d = head[:, start:end, None, :] - repellent[:, start:end, :, :2]
    met = (repellent[:, start:end, :, 2] * jnp.exp(-(d * d).sum(-1) * repellent[:, start:end, :, 3])).sum(-1)
    on = jnp.isin(jnp.asarray(task), jnp.array([RAIN, BEHIND])).astype(jnp.float32)
    return -(met.sum(1) * on).sum() / (end - start) / jnp.maximum(on.sum(), 1.0)
