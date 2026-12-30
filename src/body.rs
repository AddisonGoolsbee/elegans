//! A 1 mm elastic body in 25 rigid links, moving with no inertia: every step, drag, elasticity,
//! internal viscosity and muscle must balance. Units are mm, seconds and micronewtons.
use crate::lanes::{F, ma, map, sin_cos};

#[cfg(not(target_arch = "wasm32"))]
pub mod learn;

pub const LINKS: usize = 25;
pub const JOINTS: usize = LINKS - 1;
pub const LINK: f32 = 1.0 / LINKS as f32;
const HALF: f32 = 0.5 * LINK;

/// Bending stiffness inside the wide published range, 7.5e-16 to 2.6e-12 N m^2, and body viscosity
/// of 5e-16 N m^2 s, both as collected in Johnson, Lewis & Guy, arXiv 2006.10122.
const STIFFNESS: f32 = 0.095;
const VISCOSITY: f32 = 5e-4;
/// Curvature a fully contracted side settles at, per mm.
pub const MAX_CURVATURE: f32 = 14.0;
/// Bending rate at which muscle can pull no harder, per mm per s: six muscle lengths a second. A guess,
/// but swimming already needs about three.
const FASTEST: f32 = 150.0;
pub const RADIUS: f32 = 0.04;
/// Links this far apart along the body can touch.
const APART: usize = 6;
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
    stiffness: [f32; JOINTS],
    /// Force on each link from touching another part of the body.
    touch: [[F<L>; 2]; LINKS],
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
            stiffness: joint_stiffness(),
            touch: [[[0.0; L]; 2]; LINKS],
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

    /// Pushes apart links that overlap, which only a body curled back on itself can have.
    fn touch_self(&mut self, front: &[[F<L>; 2]; LINKS], drag: &F<L>, dt: f32) {
        let curled = (0..L).any(|l| {
            let a = self.angle.iter().map(|a| a[l]);
            a.clone().fold(f32::MIN, f32::max) - a.fold(f32::MAX, f32::min) > 2.5
        });
        self.touch = [[[0.0; L]; 2]; LINKS];
        if !curled {
            return;
        }
        for i in 0..LINKS {
            for j in i + APART..LINKS {
                let x: F<L> = map(|l| front[i][0][l] - front[j][0][l]);
                let y: F<L> = map(|l| front[i][1][l] - front[j][1][l]);
                let near = (0..L).fold(f32::MAX, |a, l| a.min(x[l] * x[l] + y[l] * y[l]));
                if near > 4.0 * RADIUS * RADIUS {
                    continue;
                }
                for l in 0..L {
                    let far = (x[l] * x[l] + y[l] * y[l]).sqrt().max(1e-4);
                    let push = 0.3 * drag[l] * LINK / dt * (2.0 * RADIUS - far).max(0.0) / far;
                    self.touch[i][0][l] += push * x[l];
                    self.touch[i][1][l] += push * y[l];
                    self.touch[j][0][l] -= push * x[l];
                    self.touch[j][1][l] -= push * y[l];
                }
            }
        }
    }

    /// `pull` is dorsal minus ventral muscle activation at each joint, -1 to 1. `tension` is their
    /// mean, which sets how much force is lost to fast bending.
    #[inline(always)]
    pub fn step(&mut self, pull: &[F<L>; JOINTS], tension: &[F<L>; JOINTS], drag: &[F<L>; 2], wall: f32, dt: f32) {
        let mut front = [self.head; LINKS];
        for i in 1..LINKS {
            for l in 0..L {
                front[i][0][l] = front[i - 1][0][l] - LINK * self.cos[i - 1][l];
                front[i][1][l] = front[i - 1][1][l] - LINK * self.sin[i - 1][l];
            }
        }
        self.touch_self(&front, &drag[1], dt);
        const WALL: f32 = WALL_STIFFNESS * LINK;
        let hold = holds(&self.stiffness, tension, dt);
        let torque: [F<L>; JOINTS] = std::array::from_fn(|i| {
            map(|l| self.stiffness[i] * LINK * (MAX_CURVATURE * pull[i][l] - self.curvature[i][l]))
        });
        let (cos, sin, touch, contact) = (&self.cos, &self.sin, &self.touch, &mut self.contact);
        let (spin, [mut vx, mut vy]) = balance(cos, sin, drag, &hold, &torque, |i, l| {
            let (mx, my) = (ma(-HALF, cos[i][l], front[i][0][l]), ma(-HALF, sin[i][l], front[i][1][l]));
            let r = (mx * mx + my * my).sqrt();
            let deep = (r - wall).max(0.0);
            contact[i][l] = deep;
            let on = if deep > 0.0 { WALL * dt } else { 0.0 };
            let far = 1.0 / r.max(1e-6);
            let (ux, uy) = (mx * far, my * far);
            let push = [touch[i][0][l] - WALL * deep * ux, touch[i][1][l] - WALL * deep * uy];
            Load { grip: [on * ux * ux, on * ux * uy, on * uy * uy], push, twist: 0.0 }
        });

        // Integrate the center, then hang the head off it. Integrating the head directly
        // drifts forward at large strokes.
        for i in 0..LINKS {
            let w = LINK / LINKS as f32 * ((LINKS - i) as f32 - 0.5);
            for l in 0..L {
                vx[l] += w * spin[i][l] * self.sin[i][l];
                vy[l] -= w * spin[i][l] * self.cos[i][l];
                self.angle[i][l] = ma(dt, spin[i][l], self.angle[i][l]);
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

/// What each joint resists bending with, per unit of bending rate.
#[inline(always)]
fn holds<const L: usize>(k: &[f32; JOINTS], tension: &[F<L>; JOINTS], dt: f32) -> [F<L>; JOINTS] {
    std::array::from_fn(|i| map(|l| k[i] * (VISCOSITY / STIFFNESS + dt + MAX_CURVATURE / FASTEST * tension[i][l])))
}

/// What acts on one link besides drag.
struct Load {
    /// Extra resistance to moving, as xx, xy, yy.
    grip: [f32; 3],
    push: [f32; 2],
    twist: f32,
}

/// Link spins and head velocity at which all forces cancel.
///
/// The balance is the minimum of a quadratic in the link velocities. Sweeping from the tail,
/// `m` and `f` hold the least cost of everything behind a link as a function of the velocity
/// (x, y, spin) of its front end, so each joint is eliminated once.
#[inline(always)]
fn balance<const L: usize>(
    c: &[F<L>; LINKS], s: &[F<L>; LINKS], drag: &[F<L>; 2], hold: &[F<L>; JOINTS], torque: &[F<L>; JOINTS],
    mut load: impl FnMut(usize, usize) -> Load,
) -> ([F<L>; LINKS], [F<L>; 2]) {
    // Symmetric 3x3 as xx, xy, yy, xw, yw, ww.
    let mut m = [[0.0f32; L]; 6];
    let mut f = [[0.0f32; L]; 3];
    // Each joint's rate as a function of the velocity of the link behind it.
    let mut rule = [[[0.0f32; L]; 4]; JOINTS];
    for i in (0..LINKS).rev() {
        if i < JOINTS {
            for l in 0..L {
                let hold = hold[i][l];
                let [xx, xy, yy, xw, yw, ww] = [m[0][l], m[1][l], m[2][l], m[3][l], m[4][l], m[5][l]];
                let inv = 1.0 / (hold + ww);
                let (rx, ry, rw, rt) = (xw * inv, yw * inv, ww * inv, (torque[i][l] - f[2][l]) * inv);
                rule[i][0][l] = rx;
                rule[i][1][l] = ry;
                rule[i][2][l] = rw;
                rule[i][3][l] = rt;
                let (xx, xy, yy) = (ma(-xw, rx, xx), ma(-xw, ry, xy), ma(-yw, ry, yy));
                let (xw, yw, ww) = (hold * rx, hold * ry, hold * rw);
                let (fx, fy, fw) = (ma(m[3][l], rt, f[0][l]), ma(m[4][l], rt, f[1][l]), ma(m[5][l], rt, f[2][l]));
                let (nx, ny) = (-LINK * s[i][l], LINK * c[i][l]);
                let (gx, gy) = (ma(xx, nx, xy * ny), ma(xy, nx, yy * ny));
                m[0][l] = xx;
                m[1][l] = xy;
                m[2][l] = yy;
                m[3][l] = xw - gx;
                m[4][l] = yw - gy;
                m[5][l] = ma(nx, gx - 2.0 * xw, ma(ny, gy - 2.0 * yw, ww));
                f[0][l] = fx;
                f[1][l] = fy;
                f[2][l] = ma(-nx, fx, ma(-ny, fy, fw));
            }
        }
        for l in 0..L {
            let (ci, si) = (c[i][l], s[i][l]);
            let (a, n) = (LINK * drag[0][l], LINK * drag[1][l]);
            let Load { grip, push: [px, py], twist } = load(i, l);
            let xx = n - (n - a) * ci * ci + grip[0];
            let xy = -(n - a) * ci * si + grip[1];
            let yy = n - (n - a) * si * si + grip[2];
            let (nx, ny) = (-HALF * si, HALF * ci);
            let (gx, gy) = (ma(xx, nx, xy * ny), ma(xy, nx, yy * ny));
            m[0][l] += xx;
            m[1][l] += xy;
            m[2][l] += yy;
            m[3][l] -= gx;
            m[4][l] -= gy;
            m[5][l] += nx * gx + ny * gy + n * LINK * LINK / 12.0;
            f[0][l] += px;
            f[1][l] += py;
            f[2][l] += twist - (nx * px + ny * py);
        }
    }

    let mut spin = [[0.0f32; L]; LINKS];
    let mut v = [[0.0f32; L]; 2];
    for l in 0..L {
        let [xx, xy, yy, xw, yw, ww] = [m[0][l], m[1][l], m[2][l], m[3][l], m[4][l], m[5][l]];
        let a = 1.0 / xx;
        let (hy, hw) = (xy * a, xw * a);
        let (yy, yw, ww) = (ma(-xy, hy, yy), ma(-xy, hw, yw), ma(-xw, hw, ww));
        let (fy, fw) = (ma(-hy, f[0][l], f[1][l]), ma(-hw, f[0][l], f[2][l]));
        let jw = yw / yy;
        spin[0][l] = ma(-jw, fy, fw) / ma(-yw, jw, ww);
        v[1][l] = ma(-yw, spin[0][l], fy) / yy;
        v[0][l] = a * ma(-xy, v[1][l], ma(-xw, spin[0][l], f[0][l]));
    }
    let [mut ux, mut uy] = v;
    for i in 0..JOINTS {
        let r = &rule[i];
        for l in 0..L {
            let w = spin[i][l];
            ux[l] += LINK * w * s[i][l];
            uy[l] -= LINK * w * c[i][l];
            spin[i + 1][l] = w - ma(r[0][l], ux[l], ma(r[1][l], uy[l], ma(r[2][l], w, r[3][l])));
        }
    }
    (spin, v)
}

pub const PARTS: usize = 3;

/// Which way bends travel along the front, middle and rear of the body. A traveling wave has slope
/// and rate of change locked together, a rocking body does not.
#[derive(Clone, Copy)]
pub struct Wave<const L: usize> {
    push: [F<L>; PARTS],
    slope: [F<L>; PARTS],
    rate: [F<L>; PARTS],
}

impl<const L: usize> Wave<L> {
    pub fn new() -> Self {
        Self { push: [[0.0; L]; PARTS], slope: [[0.0; L]; PARTS], rate: [[0.0; L]; PARTS] }
    }

    /// `keep` is how much of the past stays: 1 to sum everything, less for a running view.
    pub fn watch(&mut self, before: &[F<L>; JOINTS], now: &[F<L>; JOINTS], keep: f32) {
        for p in 0..PARTS {
            for l in 0..L {
                self.push[p][l] *= keep;
                self.slope[p][l] *= keep;
                self.rate[p][l] *= keep;
            }
        }
        for j in 1..JOINTS - 1 {
            let p = (j - 1) * PARTS / (JOINTS - 2);
            for l in 0..L {
                let slope = now[j + 1][l] - now[j - 1][l];
                let rate = 100.0 * (now[j][l] - before[j][l]);
                self.push[p][l] -= slope * rate;
                self.slope[p][l] += slope * slope;
                self.rate[p][l] += rate * rate;
            }
        }
    }

    /// 1 for a clean head-to-tail wave, 0 for rocking, -1 for tail-to-head.
    pub fn way(&self, part: usize, l: usize) -> f32 {
        self.push[part][l] / (self.slope[part][l] * self.rate[part][l] + 1e-6).sqrt()
    }

    pub fn overall(&self, l: usize) -> f32 {
        (0..PARTS).map(|p| self.way(p, l)).sum::<f32>() / PARTS as f32
    }
}
