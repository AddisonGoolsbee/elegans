use crate::rng::Mt;
use nalgebra::{DMatrix, DVector};

pub struct Cma {
    n: usize,
    lambda: usize,
    weights: Vec<f64>,
    mu_eff: f64,
    cc: f64,
    cs: f64,
    c1: f64,
    cmu: f64,
    damp: f64,
    chi: f64,
    mean: DVector<f64>,
    pub sigma: f64,
    cov: DMatrix<f64>,
    basis: DMatrix<f64>,
    scale: DVector<f64>,
    pc: DVector<f64>,
    ps: DVector<f64>,
    steps: DMatrix<f64>,
    gen_count: i32,
}

impl Cma {
    pub fn new(start: Vec<f64>, sigma: f64, lambda: usize) -> Self {
        let n = start.len();
        let nf = n as f64;
        let mu = lambda / 2;
        let raw: Vec<f64> = (1..=mu).map(|i| (mu as f64 + 0.5).ln() - (i as f64).ln()).collect();
        let sum: f64 = raw.iter().sum();
        let weights: Vec<f64> = raw.iter().map(|w| w / sum).collect();
        let me = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
        let cs = (me + 2.0) / (nf + me + 5.0);
        let c1 = 2.0 / ((nf + 1.3).powi(2) + me);
        Self {
            n,
            lambda,
            weights,
            mu_eff: me,
            cc: (4.0 + me / nf) / (nf + 4.0 + 2.0 * me / nf),
            cs,
            c1,
            cmu: (1.0 - c1).min(2.0 * (me - 2.0 + 1.0 / me) / ((nf + 2.0).powi(2) + me)),
            damp: 1.0 + 2.0 * (((me - 1.0) / (nf + 1.0)).sqrt() - 1.0).max(0.0) + cs,
            chi: nf.sqrt() * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf)),
            mean: DVector::from_vec(start),
            sigma,
            cov: DMatrix::identity(n, n),
            basis: DMatrix::identity(n, n),
            scale: DVector::from_element(n, 1.0),
            pc: DVector::zeros(n),
            ps: DVector::zeros(n),
            steps: DMatrix::zeros(n, lambda),
            gen_count: 0,
        }
    }

    pub fn mean(&self) -> Vec<f64> {
        self.mean.as_slice().to_vec()
    }

    pub fn ask(&mut self, rng: &mut Mt) -> Vec<Vec<f64>> {
        if self.gen_count % 5 == 0 && self.gen_count > 0 {
            let e = ((&self.cov + self.cov.transpose()) * 0.5).symmetric_eigen();
            self.scale = e.eigenvalues.map(|v| v.max(1e-12).sqrt());
            self.basis = e.eigenvectors;
        }
        let z = DMatrix::from_fn(self.n, self.lambda, |i, _| self.scale[i] * rng.normal());
        self.steps = &self.basis * z;
        self.steps
            .column_iter()
            .map(|y| (&self.mean + y * self.sigma).as_slice().to_vec())
            .collect()
    }

    pub fn tell(&mut self, fitness: &[f64]) {
        let mut order: Vec<usize> = (0..self.lambda).collect();
        order.sort_by(|&a, &b| fitness[b].total_cmp(&fitness[a]));
        let mu = self.weights.len();
        let elite = DMatrix::from_fn(self.n, mu, |i, j| self.steps[(i, order[j])]);
        let step = &elite * DVector::from_column_slice(&self.weights);
        self.mean += &step * self.sigma;
        let white = &self.basis * (self.basis.transpose() * &step).component_div(&self.scale);
        let (cs, cc) = (self.cs, self.cc);
        self.ps = &self.ps * (1.0 - cs) + white * (cs * (2.0 - cs) * self.mu_eff).sqrt();
        self.gen_count += 1;
        let settled = (1.0 - (1.0 - cs).powi(2 * self.gen_count)).sqrt();
        let h = self.ps.norm() / settled < (1.4 + 2.0 / (self.n as f64 + 1.0)) * self.chi;
        self.pc *= 1.0 - cc;
        if h {
            self.pc += &step * (cc * (2.0 - cc) * self.mu_eff).sqrt();
        }
        let weighted = DMatrix::from_fn(self.n, mu, |i, j| elite[(i, j)] * self.weights[j]);
        self.cov *= 1.0 - self.c1 - self.cmu;
        self.cov.ger(self.c1, &self.pc, &self.pc, 1.0);
        self.cov.gemm(self.cmu, &weighted, &elite.transpose(), 1.0);
        self.sigma *= (cs / self.damp * (self.ps.norm() / self.chi - 1.0)).exp();
    }
}
