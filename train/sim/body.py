"""`src/body.rs`: 25 rigid links with no inertia, for one worm. Loops over links are unrolled."""
import jax
import jax.numpy as jnp
import numpy as np

LINKS = 25
JOINTS = 24
LINK = 1.0 / LINKS
HALF = 0.5 * LINK
STIFFNESS = 0.095
VISCOSITY = 5e-4
MAX_CURVATURE = 14.0
FASTEST = 150.0
RADIUS = 0.04
APART = 6
WALL_STIFFNESS = 10_000.0
ARM = (LINK / LINKS * (LINKS - np.arange(LINKS) - 0.5)).astype(np.float32)


def thickness(s):
    head = np.sqrt(min((s + 0.02) * 9.0, 1.0))
    tail = min((1.02 - s) * 3.2, 1.0) ** 0.8
    return head * tail


STIFF = np.array([max(thickness(np.float32((i + 1) * LINK)) ** 3, 0.15) * STIFFNESS / LINK for i in range(JOINTS)],
                 np.float32)

_I, _J = np.array([(i, j) for i in range(LINKS) for j in range(i + APART, LINKS)]).T
_SPREAD = (np.eye(LINKS)[_I] - np.eye(LINKS)[_J]).astype(np.float32)


def trig(angle):
    return jnp.cos(angle), jnp.sin(angle), (angle[:-1] - angle[1:]) / LINK


def find_center(head, cos, sin):
    return head - jnp.stack([ARM @ cos, ARM @ sin])


def start(heading):
    angle = jnp.full(LINKS, heading)
    cos, sin, curvature = trig(angle)
    head = jnp.zeros(2)
    return dict(head=head, angle=angle, cos=cos, sin=sin, curvature=curvature, center=find_center(head, cos, sin),
                speed=jnp.zeros(()), contact=jnp.zeros(LINKS))


def touch_self(front, angle, across, dt):
    """Push between links of a body curled back on itself. Gated per worm, where Rust gates on any of 16."""
    curled = angle.max() - angle.min() > 2.5
    d = front[_I] - front[_J]
    far = jnp.maximum(jnp.sqrt((d * d).sum(-1)), 1e-4)
    push = 0.3 * across * LINK / dt * jnp.maximum(2.0 * RADIUS - far, 0.0) / far
    return jnp.where(curled, _SPREAD.T @ (push[:, None] * d), 0.0)


def _link(m, f, i, c, s, a, n, grip, push):
    ci, si = c[i], s[i]
    xx = n - (n - a) * ci * ci + grip[0][i]
    xy = -(n - a) * ci * si + grip[1][i]
    yy = n - (n - a) * si * si + grip[2][i]
    nx, ny = -HALF * si, HALF * ci
    gx, gy = xx * nx + xy * ny, xy * nx + yy * ny
    px, py = push[i, 0], push[i, 1]
    m = (m[0] + xx, m[1] + xy, m[2] + yy, m[3] - gx, m[4] - gy, m[5] + nx * gx + ny * gy + n * LINK * LINK / 12.0)
    return m, (f[0] + px, f[1] + py, f[2] - (nx * px + ny * py))


def balance(c, s, drag, hold, torque, grip, push):
    """Link spins and head velocity at which all forces cancel. See `balance` in body.rs. The sweeps are scans,
    which compile far faster than unrolled loops."""
    a, n = LINK * drag[0], LINK * drag[1]
    zero = jnp.zeros(())
    m, f = _link((zero,) * 6, (zero,) * 3, LINKS - 1, c, s, a, n, grip, push)

    def joint(carry, i):
        m, f = carry
        xx, xy, yy, xw, yw, ww = m
        inv = 1.0 / (hold[i] + ww)
        rule = (xw * inv, yw * inv, ww * inv, (torque[i] - f[2]) * inv)
        rx, ry, rw, rt = rule
        xx, xy, yy = xx - xw * rx, xy - xw * ry, yy - yw * ry
        fx, fy, fw = f[0] + xw * rt, f[1] + yw * rt, f[2] + ww * rt
        xw, yw, ww = hold[i] * rx, hold[i] * ry, hold[i] * rw
        nx, ny = -LINK * s[i], LINK * c[i]
        gx, gy = xx * nx + xy * ny, xy * nx + yy * ny
        m = (xx, xy, yy, xw - gx, yw - gy, nx * (gx - 2.0 * xw) + ny * (gy - 2.0 * yw) + ww)
        f = (fx, fy, -nx * fx - ny * fy + fw)
        return _link(m, f, i, c, s, a, n, grip, push), jnp.stack(rule)

    (m, f), rule = jax.lax.scan(joint, (m, f), jnp.arange(JOINTS), reverse=True)
    xx, xy, yy, xw, yw, ww = m
    inv = 1.0 / xx
    hy, hw = xy * inv, xw * inv
    yy, yw, ww = yy - xy * hy, yw - xy * hw, ww - xw * hw
    fy, fw = f[1] - hy * f[0], f[2] - hw * f[0]
    jw = yw / yy
    first = (fw - jw * fy) / (ww - yw * jw)
    vy = (fy - yw * first) / yy
    vx = inv * (f[0] - xy * vy - xw * first)

    def down(carry, i):
        ux, uy, w = carry
        r = rule[i]
        ux = ux + LINK * w * s[i]
        uy = uy - LINK * w * c[i]
        w = w - (r[0] * ux + r[1] * uy + r[2] * w + r[3])
        return (ux, uy, w), w

    rest = jax.lax.scan(down, (vx, vy, first), jnp.arange(JOINTS))[1]
    return jnp.concatenate([first[None], rest]), jnp.stack([vx, vy])


def step(b, pull, tension, drag, wall, dt, touch_given=True):
    """`Body::step`. Self contact is taken as given, as the Rust slopes take it."""
    cos, sin = b["cos"], b["sin"]
    links = jnp.stack([cos, sin], -1)
    front = b["head"] - LINK * jnp.concatenate([jnp.zeros((1, 2)), jnp.cumsum(links[:-1], 0)])
    touch = touch_self(front, b["angle"], drag[1], dt)
    if touch_given:
        touch = jax.lax.stop_gradient(touch)
    hold = STIFF * (VISCOSITY / STIFFNESS + dt + MAX_CURVATURE / FASTEST * tension)
    torque = STIFF * LINK * (MAX_CURVATURE * pull - b["curvature"])
    mid = front - HALF * links
    r = jnp.sqrt((mid * mid).sum(-1))
    deep = jnp.maximum(r - wall, 0.0)
    on = jnp.where(deep > 0.0, WALL_STIFFNESS * LINK * dt, 0.0)
    u = mid / jnp.maximum(r, 1e-6)[:, None]
    push = touch - WALL_STIFFNESS * LINK * deep[:, None] * u
    grip = (on * u[:, 0] * u[:, 0], on * u[:, 0] * u[:, 1], on * u[:, 1] * u[:, 1])
    spin, v = balance(cos, sin, drag, hold, torque, grip, push)

    v = v + jnp.stack([(ARM * spin * sin).sum(), -(ARM * spin * cos).sum()])
    angle = b["angle"] + dt * spin
    cos, sin, curvature = trig(angle)
    rel = find_center(b["head"], cos, sin)
    center = b["center"] + dt * v
    head = b["head"] + center - rel
    ax = jnp.stack([cos.sum(), sin.sum()])
    size = jnp.maximum(jnp.sqrt((ax * ax).sum()), 1e-6)
    speed = ((center - b["center"]) * ax).sum() / (size * dt)
    return dict(head=head, angle=angle, cos=cos, sin=sin, curvature=curvature, center=center, speed=speed,
                contact=deep)
