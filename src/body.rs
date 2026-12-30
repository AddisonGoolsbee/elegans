//! A 1 mm elastic body in 25 rigid links, moving with no inertia: every step, drag, elasticity,
//! internal viscosity and muscle must balance. Units are mm, seconds and micronewtons.
use crate::lanes::{F, ma, map, sin_cos};

pub const LINKS: usize = 25;
pub const JOINTS: usize = LINKS - 1;
pub const LINK: f32 = 1.0 / LINKS as f32;
const DOF: usize = LINKS + 2;

/// Fang-Yen et al. 2010: 9.5e-14 N m^2, and an upper bound of 5e-16 N m^2 s.
const STIFFNESS: f32 = 0.095;
const VISCOSITY: f32 = 5e-4;
/// Curvature a fully contracted side settles at, per mm.
pub const MAX_CURVATURE: f32 = 14.0;
pub const RADIUS: f32 = 0.04;
const WALL_STIFFNESS: f32 = 10_000.0;

/// Drag per mm of body, along and across it.
#[derive(Clone, Copy)]
pub struct Drag {
    pub along: f32,
    pub across: f32,
}
/// Niebur & Erdos 1991 and Berri et al. 2009, as used by Boyle et al. 2012.
pub const AGAR: Drag = Drag { along: 3.2, across: 128.0 };
/// Slender-body drag in water at 1 mPa s, ratio 1.5.
pub const WATER: Drag = Drag { along: 0.0022, across: 0.0033 };

#[derive(Clone)]
pub struct Body<const L: usize> {
    pub head: [F<L>; 2],
    pub angle: [F<L>; LINKS],
    pub cos: [F<L>; LINKS],
    pub sin: [F<L>; LINKS],
    /// Curvature at each joint, dorsal positive, per mm.
    pub curvature: [F<L>; JOINTS],
    /// Velocity of the body's center along its own axis, headward positive.
    pub speed: F<L>,
    pub center: [F<L>; 2],
    /// How hard each link is pressed into the wall.
    pub contact: [F<L>; LINKS],
}

pub fn thickness(s: f32) -> f32 {
    let head = ((s + 0.02) * 9.0).min(1.0).sqrt();
    let tail = ((1.02 - s) * 3.2).min(1.0).powf(0.8);
    head * tail
}

pub fn joint_stiffness() -> [f32; JOINTS] {
    std::array::from_fn(|i| thickness((i + 1) as f32 * LINK).powi(3).max(0.15) * STIFFNESS / LINK)
}

impl<const L: usize> Body<L> {
    pub fn new(x: F<L>, y: F<L>, heading: F<L>) -> Self {
        let mut b = Self {
            head: [x, y],
            angle: [heading; LINKS],
            cos: [[1.0; L]; LINKS],
            sin: [[0.0; L]; LINKS],
            curvature: [[0.0; L]; JOINTS],
            speed: [0.0; L],
            center: [[0.0; L]; 2],
            contact: [[0.0; L]; LINKS],
        };
        b.trig();
        b.center = b.find_center();
        b
    }

    fn trig(&mut self) {
        for i in 0..LINKS {
            for l in 0..L {
                (self.sin[i][l], self.cos[i][l]) = sin_cos(self.angle[i][l]);
            }
        }
        for i in 0..JOINTS {
            self.curvature[i] = map(|l| (self.angle[i][l] - self.angle[i + 1][l]) / LINK);
        }
    }

    fn find_center(&self) -> [F<L>; 2] {
        let (mut x, mut y) = ([0.0; L], [0.0; L]);
        for i in 0..LINKS {
            let w = (LINKS - i) as f32 - 0.5;
            for l in 0..L {
                x[l] = ma(w, self.cos[i][l], x[l]);
                y[l] = ma(w, self.sin[i][l], y[l]);
            }
        }
        let k = LINK / LINKS as f32;
        [map(|l| self.head[0][l] - k * x[l]), map(|l| self.head[1][l] - k * y[l])]
    }

    pub fn tail(&self) -> [F<L>; 2] {
        let (mut x, mut y) = self.head.into();
        for i in 0..LINKS {
            for l in 0..L {
                x[l] -= LINK * self.cos[i][l];
                y[l] -= LINK * self.sin[i][l];
            }
        }
        [x, y]
    }

    /// `pull` is dorsal minus ventral muscle activation at each joint, -1 to 1.
    pub fn step(&mut self, pull: &[F<L>; JOINTS], drag: &[F<L>; 2], wall: f32, dt: f32) {
        let k = joint_stiffness();
        let (c, s) = (&self.cos, &self.sin);
        let mut m = [[[0.0f32; L]; DOF]; DOF];
        let mut f = [[0.0f32; L]; DOF];

        // Drag on each link as a 2x2 matrix, plus an implicit spring where it touches the wall.
        let mut d = [[[0.0f32; L]; 3]; LINKS];
        let mut push = [[[0.0f32; L]; 2]; LINKS];
        let (mut px, mut py) = (self.head[0], self.head[1]);
        for i in 0..LINKS {
            for l in 0..L {
                let (ci, si) = (c[i][l], s[i][l]);
                let (a, n) = (LINK * drag[0][l], LINK * drag[1][l]);
                let (mx, my) = (px[l] - 0.5 * LINK * ci, py[l] - 0.5 * LINK * si);
                let r = (mx * mx + my * my).sqrt();
                let deep = (r - wall).max(0.0);
                let on = if deep > 0.0 { WALL_STIFFNESS * LINK * dt } else { 0.0 };
                let (ux, uy) = (mx / r.max(1e-6), my / r.max(1e-6));
                d[i][0][l] = n - (n - a) * ci * ci + on * ux * ux;
                d[i][1][l] = -(n - a) * ci * si + on * ux * uy;
                d[i][2][l] = n - (n - a) * si * si + on * uy * uy;
                push[i][0][l] = -WALL_STIFFNESS * LINK * deep * ux;
                push[i][1][l] = -WALL_STIFFNESS * LINK * deep * uy;
                self.contact[i][l] = deep;
                px[l] -= LINK * ci;
                py[l] -= LINK * si;
            }
        }

        // Moving angle a swings every link behind it, so sums run from the tail forward.
        let (x, y) = (LINKS, LINKS + 1);
        let mut acc = [[0.0f32; L]; 3];
        let mut force = [[0.0f32; L]; 2];
        for a in (0..LINKS).rev() {
            let mut half = [[0.0f32; L]; 3];
            for j in 0..3 {
                for l in 0..L {
                    half[j][l] = ma(0.5, d[a][j][l], acc[j][l]);
                }
            }
            for l in 0..L {
                let (nx, ny) = (-s[a][l], c[a][l]);
                let gx = LINK * (half[0][l] * nx + half[1][l] * ny);
                let gy = LINK * (half[1][l] * nx + half[2][l] * ny);
                m[x][a][l] = -gx;
                m[y][a][l] = -gy;
                let qx = ma(0.25, d[a][0][l], acc[0][l]) * nx + ma(0.25, d[a][1][l], acc[1][l]) * ny;
                let qy = ma(0.25, d[a][1][l], acc[1][l]) * nx + ma(0.25, d[a][2][l], acc[2][l]) * ny;
                let spin = LINK * drag[1][l] * LINK * LINK / 12.0;
                m[a][a][l] = LINK * LINK * (nx * qx + ny * qy) + spin;
                f[a][l] = -LINK
                    * (nx * ma(0.5, push[a][0][l], force[0][l]) + ny * ma(0.5, push[a][1][l], force[1][l]));
                force[0][l] += push[a][0][l];
                force[1][l] += push[a][1][l];
            }
            let (gx, gy) = (m[x][a], m[y][a]);
            for b in 0..a {
                for l in 0..L {
                    m[a][b][l] = LINK * (gx[l] * s[b][l] - gy[l] * c[b][l]);
                }
            }
            for j in 0..3 {
                for l in 0..L {
                    acc[j][l] += d[a][j][l];
                }
            }
        }
        for l in 0..L {
            m[x][x][l] = acc[0][l];
            m[y][x][l] = acc[1][l];
            m[y][y][l] = acc[2][l];
            f[x][l] = force[0][l];
            f[y][l] = force[1][l];
        }

        // Rewrite in joint angles, so stiffness sits on the diagonal and can't swamp weak drag.
        // Bending joint j turns every link behind it, which makes each entry a sum over tails.
        for a in (0..LINKS).rev() {
            for b in (0..=a).rev() {
                for l in 0..L {
                    let below = if a + 1 < LINKS { m[a + 1][b][l] } else { 0.0 };
                    let right = if b < a { m[a][b + 1][l] } else { below };
                    let both = if a + 1 < LINKS { m[a + 1][b + 1][l] } else { 0.0 };
                    m[a][b][l] += below + right - both;
                }
            }
            if a + 1 < LINKS {
                for l in 0..L {
                    m[x][a][l] += m[x][a + 1][l];
                    m[y][a][l] += m[y][a + 1][l];
                    f[a][l] += f[a + 1][l];
                }
            }
        }
        let mut q = [[[0.0f32; L]; DOF]; DOF];
        let mut g = [[0.0f32; L]; DOF];
        for i in 0..JOINTS {
            for j in 0..=i {
                q[i][j] = m[i + 1][j + 1];
            }
            let hold = k[i] * (VISCOSITY / STIFFNESS + dt);
            for l in 0..L {
                q[i][i][l] += hold;
                q[JOINTS][i][l] = -m[i + 1][0][l];
                q[x][i][l] = -m[x][i + 1][l];
                q[y][i][l] = -m[y][i + 1][l];
                g[i][l] = k[i] * LINK * (MAX_CURVATURE * pull[i][l] - self.curvature[i][l]) - f[i + 1][l];
            }
        }
        q[JOINTS][JOINTS] = m[0][0];
        q[x][JOINTS] = m[x][0];
        q[y][JOINTS] = m[y][0];
        q[x][x] = m[x][x];
        q[y][x] = m[y][x];
        q[y][y] = m[y][y];
        g[JOINTS] = f[0];
        g[x] = f[x];
        g[y] = f[y];
        solve(&mut q, &mut g);

        // Integrate the center, then hang the head off it. Integrating the head directly
        // drifts forward at large strokes.
        let mut turn = g[JOINTS];
        let (mut vx, mut vy) = (g[x], g[y]);
        for i in 0..LINKS {
            let w = LINK / LINKS as f32 * ((LINKS - i) as f32 - 0.5);
            for l in 0..L {
                if i > 0 {
                    turn[l] -= g[i - 1][l];
                }
                vx[l] += w * turn[l] * self.sin[i][l];
                vy[l] -= w * turn[l] * self.cos[i][l];
                self.angle[i][l] = ma(dt, turn[l], self.angle[i][l]);
            }
        }
        let was = self.center;
        self.trig();
        let rel = self.find_center();
        for l in 0..L {
            self.center[0][l] = ma(dt, vx[l], was[0][l]);
            self.center[1][l] = ma(dt, vy[l], was[1][l]);
            self.head[0][l] += self.center[0][l] - rel[0][l];
            self.head[1][l] += self.center[1][l] - rel[1][l];
        }
        let (mut ax, mut ay) = ([0.0; L], [0.0; L]);
        for i in 0..LINKS {
            for l in 0..L {
                ax[l] += self.cos[i][l];
                ay[l] += self.sin[i][l];
            }
        }
        for l in 0..L {
            let n = (ax[l] * ax[l] + ay[l] * ay[l]).sqrt().max(1e-6);
            let (dx, dy) = (self.center[0][l] - was[0][l], self.center[1][l] - was[1][l]);
            self.speed[l] = (dx * ax[l] + dy * ay[l]) / (n * dt);
        }
    }
}

/// Cholesky solve of the lower triangle, in place.
#[inline(always)]
fn solve<const L: usize>(m: &mut [[F<L>; DOF]; DOF], f: &mut [F<L>; DOF]) {
    let mut inv = [[0.0f32; L]; DOF];
    for j in 0..DOF {
        let (top, rest) = m.split_at_mut(j + 1);
        let row = &mut top[j];
        let mut p = row[j];
        for k in 0..j {
            for l in 0..L {
                p[l] = ma(-row[k][l], row[k][l], p[l]);
            }
        }
        inv[j] = map(|l| 1.0 / p[l].sqrt());
        for r in rest.iter_mut() {
            let mut v = r[j];
            for k in 0..j {
                for l in 0..L {
                    v[l] = ma(-r[k][l], row[k][l], v[l]);
                }
            }
            r[j] = map(|l| v[l] * inv[j][l]);
        }
    }
    for i in 0..DOF {
        let mut v = f[i];
        for k in 0..i {
            for l in 0..L {
                v[l] = ma(-m[i][k][l], f[k][l], v[l]);
            }
        }
        f[i] = map(|l| v[l] * inv[i][l]);
    }
    for i in (0..DOF).rev() {
        let mut v = f[i];
        for k in i + 1..DOF {
            for l in 0..L {
                v[l] = ma(-m[k][i][l], f[k][l], v[l]);
            }
        }
        f[i] = map(|l| v[l] * inv[i][l]);
    }
}
