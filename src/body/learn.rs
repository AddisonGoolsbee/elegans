//! The body step run backwards: from what the loss wants of the state after a step, to what it
//! wants of the state before. Far from the wall only.
use super::*;

/// How the loss changes with each part of the body's state.
#[derive(Clone)]
pub struct Want<const L: usize> {
    pub angle: [F<L>; LINKS],
    pub center: [F<L>; 2],
}

pub struct Pose<'a, const L: usize> {
    pub angle: &'a [F<L>; LINKS],
    pub cos: &'a [F<L>; LINKS],
    pub sin: &'a [F<L>; LINKS],
    pub center: &'a [F<L>; 2],
}

const HALF: f32 = 0.5 * LINK;

/// Link spins and head velocity under a force on every link and a torque on each.
/// The same elimination as `Body::step`.
#[inline(always)]
fn balance<const L: usize>(
    p: &Pose<L>, drag: &[F<L>; 2], hold: &[F<L>; JOINTS], push: &[F<L>; 2], twist: &[F<L>; LINKS],
) -> ([F<L>; LINKS], [F<L>; 2]) {
    let mut m = [[0.0f32; L]; 6];
    let mut f = [[0.0f32; L]; 3];
    let mut rule = [[[0.0f32; L]; 4]; JOINTS];
    for i in (0..LINKS).rev() {
        for l in 0..L {
            let (c, s) = (p.cos[i][l], p.sin[i][l]);
            if i < JOINTS {
                let hold = hold[i][l];
                let inv = 1.0 / (hold + m[5][l]);
                let (rx, ry, rw, rt) = (m[3][l] * inv, m[4][l] * inv, m[5][l] * inv, -f[2][l] * inv);
                rule[i][0][l] = rx;
                rule[i][1][l] = ry;
                rule[i][2][l] = rw;
                rule[i][3][l] = rt;
                let (xx, xy, yy) = (m[0][l] - m[3][l] * rx, m[1][l] - m[3][l] * ry, m[2][l] - m[4][l] * ry);
                let (fx, fy, fw) = (f[0][l] + m[3][l] * rt, f[1][l] + m[4][l] * rt, f[2][l] + m[5][l] * rt);
                let (xw, yw, ww) = (hold * rx, hold * ry, hold * rw);
                let (nx, ny) = (-LINK * s, LINK * c);
                let (gx, gy) = (xx * nx + xy * ny, xy * nx + yy * ny);
                m[0][l] = xx;
                m[1][l] = xy;
                m[2][l] = yy;
                m[3][l] = xw - gx;
                m[4][l] = yw - gy;
                m[5][l] = ww + nx * (gx - 2.0 * xw) + ny * (gy - 2.0 * yw);
                f[0][l] = fx;
                f[1][l] = fy;
                f[2][l] = fw - nx * fx - ny * fy;
            }
            let (a, n) = (LINK * drag[0][l], LINK * drag[1][l]);
            let (xx, xy, yy) = (n - (n - a) * c * c, -(n - a) * c * s, n - (n - a) * s * s);
            let (nx, ny) = (-HALF * s, HALF * c);
            let (gx, gy) = (xx * nx + xy * ny, xy * nx + yy * ny);
            m[0][l] += xx;
            m[1][l] += xy;
            m[2][l] += yy;
            m[3][l] -= gx;
            m[4][l] -= gy;
            m[5][l] += nx * gx + ny * gy + n * LINK * LINK / 12.0;
            f[0][l] += push[0][l];
            f[1][l] += push[1][l];
            f[2][l] += twist[i][l] - nx * push[0][l] - ny * push[1][l];
        }
    }
    let mut spin = [[0.0f32; L]; LINKS];
    let mut v = [[0.0f32; L]; 2];
    for l in 0..L {
        let (hy, hw) = (m[1][l] / m[0][l], m[3][l] / m[0][l]);
        let (yy, yw, ww) = (m[2][l] - m[1][l] * hy, m[4][l] - m[1][l] * hw, m[5][l] - m[3][l] * hw);
        let (fy, fw) = (f[1][l] - hy * f[0][l], f[2][l] - hw * f[0][l]);
        let jw = yw / yy;
        spin[0][l] = (fw - jw * fy) / (ww - yw * jw);
        v[1][l] = (fy - yw * spin[0][l]) / yy;
        v[0][l] = (f[0][l] - m[1][l] * v[1][l] - m[3][l] * spin[0][l]) / m[0][l];
    }
    let mut u = v;
    for i in 0..JOINTS {
        for l in 0..L {
            let w = spin[i][l];
            u[0][l] += LINK * w * p.sin[i][l];
            u[1][l] -= LINK * w * p.cos[i][l];
            let r = &rule[i];
            spin[i + 1][l] = w - (r[0][l] * u[0][l] + r[1][l] * u[1][l] + r[2][l] * w + r[3][l]);
        }
    }
    (spin, v)
}

/// Velocity of each link's middle, given the spins and either the head's or the center's velocity.
#[inline(always)]
fn middles<const L: usize>(p: &Pose<L>, spin: &[F<L>; LINKS], v: &[F<L>; 2], of_center: bool) -> [[F<L>; 2]; LINKS] {
    let mut out = [[[0.0f32; L]; 2]; LINKS];
    let (mut x, mut y) = if of_center { ([0.0; L], [0.0; L]) } else { (v[0], v[1]) };
    let mut sum = [[0.0f32; L]; 2];
    for i in 0..LINKS {
        for l in 0..L {
            let (dx, dy) = (HALF * spin[i][l] * p.sin[i][l], -HALF * spin[i][l] * p.cos[i][l]);
            out[i][0][l] = x[l] + dx;
            out[i][1][l] = y[l] + dy;
            x[l] += 2.0 * dx;
            y[l] += 2.0 * dy;
            sum[0][l] += out[i][0][l];
            sum[1][l] += out[i][1][l];
        }
    }
    if of_center {
        for o in &mut out {
            for a in 0..2 {
                for l in 0..L {
                    o[a][l] += v[a][l] - sum[a][l] / LINKS as f32;
                }
            }
        }
    }
    out
}

/// Turns `want` from after the step to before it, and returns the loss's slope along each pull and
/// tension. A body touching itself is taken as given.
#[inline(always)]
pub fn back<const L: usize>(
    was: &Pose<L>, now: &Pose<L>, tension: &[F<L>; JOINTS], drag: &[F<L>; 2], k: &[f32; JOINTS], dt: f32, want: &mut Want<L>, want_speed: &F<L>,
) -> ([F<L>; JOINTS], [F<L>; JOINTS]) {
    let mut spin = [[0.0f32; L]; LINKS];
    for i in 0..LINKS {
        spin[i] = map(|l| (now.angle[i][l] - was.angle[i][l]) / dt);
    }
    let v: [F<L>; 2] = std::array::from_fn(|a| map(|l| (now.center[a][l] - was.center[a][l]) / dt));
    let u = middles(was, &spin, &v, true);

    let (mut ax, mut ay) = ([0.0f32; L], [0.0f32; L]);
    for i in 0..LINKS {
        for l in 0..L {
            ax[l] += now.cos[i][l];
            ay[l] += now.sin[i][l];
        }
    }
    let size: F<L> = map(|l| (ax[l] * ax[l] + ay[l] * ay[l]).sqrt().max(1e-6));
    let speed: F<L> = map(|l| (v[0][l] * ax[l] + v[1][l] * ay[l]) / size[l]);
    let push: [F<L>; 2] = [
        map(|l| (dt * want.center[0][l] + want_speed[l] * ax[l] / size[l]) / LINKS as f32),
        map(|l| (dt * want.center[1][l] + want_speed[l] * ay[l] / size[l]) / LINKS as f32),
    ];
    let mut twist = [[0.0f32; L]; LINKS];
    for i in 0..LINKS {
        for l in 0..L {
            let (nx, ny) = (-now.sin[i][l], now.cos[i][l]);
            let turn = (v[0][l] * nx + v[1][l] * ny) - speed[l] * (ax[l] * nx + ay[l] * ny) / size[l];
            want.angle[i][l] += want_speed[l] * turn / size[l];
            twist[i][l] = dt * want.angle[i][l];
        }
    }

    let hold: [F<L>; JOINTS] =
        std::array::from_fn(|j| map(|l| k[j] * (VISCOSITY / STIFFNESS + dt + MAX_CURVATURE / FASTEST * tension[j][l])));
    let (back_spin, back_v) = balance(was, drag, &hold, &push, &twist);
    let back_u = middles(was, &back_spin, &back_v, false);

    let mut pull = [[0.0f32; L]; JOINTS];
    let mut tense = [[0.0f32; L]; JOINTS];
    for j in 0..JOINTS {
        for l in 0..L {
            let q = back_spin[j][l] - back_spin[j + 1][l];
            pull[j][l] = q * k[j] * LINK * MAX_CURVATURE;
            tense[j][l] = -q * (spin[j][l] - spin[j + 1][l]) * k[j] * MAX_CURVATURE / FASTEST;
            want.angle[j][l] -= k[j] * q;
            want.angle[j + 1][l] += k[j] * q;
        }
    }
    let mut f = [[0.0f32; L]; 2];
    let mut g = [[0.0f32; L]; 2];
    for i in (0..LINKS).rev() {
        for l in 0..L {
            let (c, s) = (was.cos[i][l], was.sin[i][l]);
            let (a, n) = (LINK * drag[0][l], LINK * drag[1][l]);
            let (ux, uy, bx, by) = (u[i][0][l], u[i][1][l], back_u[i][0][l], back_u[i][1][l]);
            let (ue, un) = (c * ux + s * uy, c * uy - s * ux);
            let (be, bn) = (c * bx + s * by, c * by - s * bx);
            let (fx, fy) = (n * ux - (n - a) * ue * c, n * uy - (n - a) * ue * s);
            let (gx, gy) = (n * bx - (n - a) * be * c - push[0][l], n * by - (n - a) * be * s - push[1][l]);
            let along = |x: f32, y: f32| c * x + s * y;
            want.angle[i][l] += (n - a) * (bn * ue + be * un)
                - LINK
                    * (back_spin[i][l] * along(0.5 * fx + f[0][l], 0.5 * fy + f[1][l])
                        + spin[i][l] * along(0.5 * gx + g[0][l], 0.5 * gy + g[1][l]));
            f[0][l] += fx;
            f[1][l] += fy;
            g[0][l] += gx;
            g[1][l] += gy;
        }
    }
    (pull, tense)
}

/// How the loss changes with the running sums of a `Wave`.
pub struct WantWave<const L: usize>(Wave<L>);

impl<const L: usize> WantWave<L> {
    pub fn new() -> Self {
        Self(Wave::new())
    }

    /// The loss changes by `want` per unit of `Wave::way` in each part.
    pub fn way(&mut self, w: &Wave<L>, want: &[F<L>; PARTS]) {
        for p in 0..PARTS {
            for l in 0..L {
                let (s, r) = (w.slope[p][l], w.rate[p][l]);
                let size = (s * r + 1e-6).sqrt();
                let (g, way) = (want[p][l] / size, w.push[p][l] / size);
                self.0.push[p][l] += g;
                self.0.slope[p][l] -= 0.5 * g * way * r / size;
                self.0.rate[p][l] -= 0.5 * g * way * s / size;
            }
        }
    }

    /// `Wave::watch` backwards. Adds to what the loss wants of the curvature now and before.
    pub fn back(
        &mut self, before: &[F<L>; JOINTS], now: &[F<L>; JOINTS], keep: f32, want_now: &mut [F<L>; JOINTS],
        want_before: &mut [F<L>; JOINTS],
    ) {
        for j in 1..JOINTS - 1 {
            let p = (j - 1) * PARTS / (JOINTS - 2);
            for l in 0..L {
                let slope = now[j + 1][l] - now[j - 1][l];
                let rate = 100.0 * (now[j][l] - before[j][l]);
                let s = 2.0 * self.0.slope[p][l] * slope - self.0.push[p][l] * rate;
                let r = 100.0 * (2.0 * self.0.rate[p][l] * rate - self.0.push[p][l] * slope);
                want_now[j + 1][l] += s;
                want_now[j - 1][l] -= s;
                want_now[j][l] += r;
                want_before[j][l] -= r;
            }
        }
        for p in 0..PARTS {
            for l in 0..L {
                self.0.push[p][l] *= keep;
                self.0.slope[p][l] *= keep;
                self.0.rate[p][l] *= keep;
            }
        }
    }
}
