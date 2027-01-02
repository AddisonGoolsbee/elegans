"""`src/body.rs`: 25 rigid links with no inertia. Arrays hold one worm, or worms on trailing axes."""
import jax
import jax.numpy as jnp
import numpy as np

from .brain import col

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
AHEAD = np.tril(np.ones((LINKS, LINKS), np.float32), -1)


def _sum_over(m, v):
    """`m @ v` over links, as a product: XLA's running sums cost several times more on CPU, and a multiply and
    sum gets fused with what makes `v`, which it then makes again for every link."""
    return jnp.tensordot(m, v, 1)


def _ahead(v):
    """Sum over the links ahead of each link."""
    return _sum_over(AHEAD, v)


def _behind(v):
    """Sum over the links behind each link."""
    return _sum_over(AHEAD.T, v)


def trig(angle):
    return jnp.cos(angle), jnp.sin(angle), (angle[:-1] - angle[1:]) / LINK


def weigh(w, x):
    """`w @ x` over the first axis."""
    return (col(w, x) * x).sum(0)


def find_center(head, cos, sin):
    return head - jnp.stack([weigh(ARM, cos), weigh(ARM, sin)])


def start(heading):
    angle = jnp.broadcast_to(heading, (LINKS, *jnp.shape(heading)))
    cos, sin, curvature = trig(angle)
    head = jnp.zeros((2, *jnp.shape(heading)))
    return dict(head=head, angle=angle, cos=cos, sin=sin, curvature=curvature, center=find_center(head, cos, sin),
                speed=jnp.zeros(jnp.shape(heading)), contact=jnp.zeros((LINKS, *jnp.shape(heading))))


def touch_self(fx, fy, angle, across, dt):
    """Push between links of a body curled back on itself. Gated per worm, where Rust gates on any of 16."""
    curled = angle.max(0) - angle.min(0) > 2.5
    dx, dy = fx[_I] - fx[_J], fy[_I] - fy[_J]
    far = jnp.maximum(jnp.sqrt(dx * dx + dy * dy), 1e-4)
    push = 0.3 * across * LINK / dt * jnp.maximum(2.0 * RADIUS - far, 0.0) / far
    spread = lambda v: jnp.where(curled, jnp.zeros_like(fx).at[_I].add(v).at[_J].add(-v), 0.0)
    return spread(push * dx), spread(push * dy)


def _link(m, f, c, s, a, n, gxx, gxy, gyy, px, py):
    xx = n - (n - a) * c * c + gxx
    xy = -(n - a) * c * s + gxy
    yy = n - (n - a) * s * s + gyy
    nx, ny = -HALF * s, HALF * c
    gx, gy = xx * nx + xy * ny, xy * nx + yy * ny
    m = (m[0] + xx, m[1] + xy, m[2] + yy, m[3] - gx, m[4] - gy, m[5] + nx * gx + ny * gy + n * LINK * LINK / 12.0)
    return m, (f[0] + px, f[1] + py, f[2] - (nx * px + ny * py))


def sweep(c, s, drag, hold, torque, grip, push):
    """Link spins and head velocity at which all forces cancel, by the link to link elimination of `balance` in
    body.rs."""
    a, n = LINK * drag[0], LINK * drag[1]
    zero = jnp.zeros_like(a)
    last = [v[-1] for v in (*grip, *push)]
    m, f = _link((zero,) * 6, (zero,) * 3, c[-1], s[-1], a, n, *last)

    def joint(carry, x):
        m, f = carry
        hold, torque, ci, si, gxx, gxy, gyy, px, py = x
        xx, xy, yy, xw, yw, ww = m
        inv = 1.0 / (hold + ww)
        rule = (xw * inv, yw * inv, ww * inv, (torque - f[2]) * inv)
        rx, ry, rw, rt = rule
        xx, xy, yy = xx - xw * rx, xy - xw * ry, yy - yw * ry
        fx, fy, fw = f[0] + xw * rt, f[1] + yw * rt, f[2] + ww * rt
        xw, yw, ww = hold * rx, hold * ry, hold * rw
        nx, ny = -LINK * si, LINK * ci
        gx, gy = xx * nx + xy * ny, xy * nx + yy * ny
        m = (xx, xy, yy, xw - gx, yw - gy, nx * (gx - 2.0 * xw) + ny * (gy - 2.0 * yw) + ww)
        f = (fx, fy, -nx * fx - ny * fy + fw)
        return _link(m, f, ci, si, a, n, gxx, gxy, gyy, px, py), rule

    xs = (hold, torque, c[:-1], s[:-1], *[v[:-1] for v in (*grip, *push)])
    (m, f), rule = jax.lax.scan(joint, (m, f), xs, reverse=True)
    xx, xy, yy, xw, yw, ww = m
    inv = 1.0 / xx
    hy, hw = xy * inv, xw * inv
    yy, yw, ww = yy - xy * hy, yw - xy * hw, ww - xw * hw
    fy, fw = f[1] - hy * f[0], f[2] - hw * f[0]
    jw = yw / yy
    first = (fw - jw * fy) / (ww - yw * jw)
    vy = (fy - yw * first) / yy
    vx = inv * (f[0] - xy * vy - xw * first)

    def down(carry, x):
        ux, uy, w = carry
        r0, r1, r2, r3, ci, si = x
        ux = ux + LINK * w * si
        uy = uy - LINK * w * ci
        w = w - (r0 * ux + r1 * uy + r2 * w + r3)
        return (ux, uy, w), w

    rest = jax.lax.scan(down, (vx, vy, first), (*rule, c[:-1], s[:-1]))[1]
    return jnp.concatenate([first[None], rest]), jnp.stack([vx, vy])


# The balance is a symmetric linear system H z = g in the head velocity and the spins: link middles move by J z,
# drag pushes back by D J z, joints resist bending. So its slope is one more sweep, on the load whose answer is
# the incoming slope, and the slope of ybar . (g - H z) with ybar and z held.


def _spread(c, s, fx, fy):
    """J transposed: forces on link middles to the head and to each spin."""
    return jnp.stack([fx.sum(0), fy.sum(0)]), s * (HALF * fx + LINK * _behind(fx)) - c * (HALF * fy + LINK * _behind(fy))


def _bend(hold, spin):
    b = hold * (spin[:-1] - spin[1:])
    return jnp.concatenate([b, jnp.zeros_like(b[:1])]) - jnp.concatenate([jnp.zeros_like(b[:1]), b])


def _unbalance(c, s, drag, hold, torque, grip, push, spin, v):
    """g - H z."""
    a, n = LINK * drag[0], LINK * drag[1]
    wx, wy = spin * s, -spin * c
    ux, uy = v[0] + LINK * _ahead(wx) + HALF * wx, v[1] + LINK * _ahead(wy) + HALF * wy
    xx = n - (n - a) * c * c + grip[0]
    xy = -(n - a) * c * s + grip[1]
    yy = n - (n - a) * s * s + grip[2]
    gv, gs = _spread(c, s, push[0] - (xx * ux + xy * uy), push[1] - (xy * ux + yy * uy))
    bend = jnp.concatenate([torque, jnp.zeros_like(torque[:1])]) - jnp.concatenate([jnp.zeros_like(torque[:1]), torque])
    return gv, gs + bend - n * LINK * LINK / 12.0 * spin - _bend(hold, spin)


def _load(c, s, gv, gs):
    """Pushes on the first two links and joint torques whose g is (gv, gs)."""
    tx, ty = s[:2], -c[:2]
    k = (gs.sum(0) - HALF * (tx[0] * gv[0] + ty[0] * gv[1])) / (HALF * ((tx[0] + tx[1]) ** 2 + (ty[0] + ty[1]) ** 2))
    p1 = k * (tx[0] + tx[1]), k * (ty[0] + ty[1])
    p0 = gv[0] - p1[0], gv[1] - p1[1]
    left = gs - jnp.concatenate([
        (tx[0] * (HALF * p0[0] + LINK * p1[0]) + ty[0] * (HALF * p0[1] + LINK * p1[1]))[None],
        (HALF * (tx[1] * p1[0] + ty[1] * p1[1]))[None], jnp.zeros_like(gs[2:])])
    zero = jnp.zeros_like(gs[2:])
    return (left + _ahead(left))[:-1], (jnp.concatenate([p0[0][None], p1[0][None], zero]),
                                      jnp.concatenate([p0[1][None], p1[1][None], zero]))


@jax.custom_vjp
def balance(c, s, drag, hold, torque, grip, push):
    """Link spins and head velocity at which all forces cancel."""
    return sweep(c, s, drag, hold, torque, grip, push)


def _balance_fwd(c, s, drag, hold, torque, grip, push):
    spin, v = sweep(c, s, drag, hold, torque, grip, push)
    return (spin, v), (c, s, drag, hold, torque, grip, push, spin, v)


def _balance_bwd(res, d):
    c, s, drag, hold, torque, grip, push, spin, v = res
    torque_d, push_d = _load(c, s, d[1], d[0])
    spin_d, v_d = sweep(c, s, drag, hold, torque_d, grip, push_d)
    def held(*x):
        gv, gs = _unbalance(*x, spin, v)
        return (gv * v_d).sum() + (gs * spin_d).sum()

    return jax.grad(held, argnums=tuple(range(7)))(c, s, drag, hold, torque, grip, push)


balance.defvjp(_balance_fwd, _balance_bwd)


def step(b, pull, tension, drag, wall, dt, touch_given=True):
    """`Body::step`. Self contact is taken as given, as the Rust slopes take it."""
    cos, sin = b["cos"], b["sin"]
    fx, fy = b["head"][0] - LINK * _ahead(cos), b["head"][1] - LINK * _ahead(sin)
    tx, ty = touch_self(fx, fy, b["angle"], drag[1], dt)
    if touch_given:
        tx, ty = jax.lax.stop_gradient(tx), jax.lax.stop_gradient(ty)
    stiff = col(STIFF, pull)
    hold = stiff * (VISCOSITY / STIFFNESS + dt + MAX_CURVATURE / FASTEST * tension)
    torque = stiff * LINK * (MAX_CURVATURE * pull - b["curvature"])
    mx, my = fx - HALF * cos, fy - HALF * sin
    r = jnp.sqrt(mx * mx + my * my)
    deep = jnp.maximum(r - wall, 0.0)
    on = jnp.where(deep > 0.0, WALL_STIFFNESS * LINK * dt, 0.0)
    ux, uy = mx / jnp.maximum(r, 1e-6), my / jnp.maximum(r, 1e-6)
    push = (tx - WALL_STIFFNESS * LINK * deep * ux, ty - WALL_STIFFNESS * LINK * deep * uy)
    grip = (on * ux * ux, on * ux * uy, on * uy * uy)
    spin, v = balance(cos, sin, drag, hold, torque, grip, push)

    v = v + jnp.stack([weigh(ARM, spin * sin), -weigh(ARM, spin * cos)])
    angle = b["angle"] + dt * spin
    cos, sin, curvature = trig(angle)
    rel = find_center(b["head"], cos, sin)
    center = b["center"] + dt * v
    head = b["head"] + center - rel
    ax = jnp.stack([cos.sum(0), sin.sum(0)])
    size = jnp.maximum(jnp.sqrt((ax * ax).sum(0)), 1e-6)
    speed = ((center - b["center"]) * ax).sum(0) / (size * dt)
    return dict(head=head, angle=angle, cos=cos, sin=sin, curvature=curvature, center=center, speed=speed,
                contact=deep)
