//! In-plane reactions on a horizontal joint. A uniform shear field
//! carries the resultant, a tangential field carries its residual moment.
use super::{Course, Face, Footprint, xy};
use crate::Arch;
use glam::DVec2;

#[derive(Default, Debug, Clone, Copy)]
pub(super) struct Lateral {
    pub force: DVec2,
    pub moment: f64,
}

impl Lateral {
    pub fn apply_at(&mut self, point: DVec2, force: DVec2, couple: f64) {
        self.force += force;
        self.moment += point.perp_dot(force) + couple;
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Spread {
    left: usize,
    // Outward force per newton of crown load, divided over each bank.
    a: DVec2,
    b: DVec2,
}

impl Spread {
    pub fn new(c: &Course, arch: Arch, origin: DVec2) -> Option<Self> {
        let &[left, _] = c.footprint.supports.as_ref() else {
            return None;
        };
        let mut sums = [DVec2::ZERO; 2];
        let mut counts = [0.; 2];
        for f in c.faces.iter() {
            let bank = usize::from(f.below != left);
            sums[bank] += xy(f.at, origin);
            counts[bank] += 1.;
        }
        let axis = (sums[0] / counts[0] - sums[1] / counts[1]).normalize_or_zero();
        // The whole wall may share this rigid course. Only the clear
        // span of the uniformly distributed line load bears on the arch.
        let along = c.faces.iter().map(|f| xy(f.at, origin).dot(axis));
        let width =
            along.clone().fold(f64::NEG_INFINITY, f64::max) - along.fold(f64::INFINITY, f64::min);
        let fraction = arch.span / width.max(arch.span);
        let outward = axis * (fraction * 0.125 * (arch.span / arch.rise));
        Some(Self {
            left,
            a: outward / counts[0],
            b: -outward / counts[1],
        })
    }

    fn share(self, below: usize) -> DVec2 {
        if below == self.left { self.a } else { self.b }
    }
}

#[derive(Debug)]
pub(super) struct Field {
    mean: DVec2,
    spin: f64,
    spread: Option<(Spread, f64)>,
}

impl Field {
    pub fn new(c: &Course) -> Self {
        let Footprint {
            center,
            diagonal,
            spread,
            ..
        } = c.footprint;
        let lateral = c.lateral;
        let spin = (lateral.moment - center.perp_dot(lateral.force)) / diagonal.element_sum();
        Self {
            mean: lateral.force / c.faces.len() as f64,
            spin,
            spread: spread.map(|s| (s, c.weight)),
        }
    }

    pub(super) fn force(&self, face: &Face, offset: DVec2) -> DVec2 {
        let mut shear = self.mean + self.spin * offset.perp();
        if let Some((spread, weight)) = self.spread {
            shear += weight * spread.share(face.below);
        }
        shear
    }

    pub fn ratio(&self, face: &Face, offset: DVec2) -> f64 {
        // Furthest corner on a unit square. Use the geometric mean of
        // tensile and compressive ratings as the material's shear scale.
        let edge = self.force(face, offset).abs() + DVec2::splat(0.5 * self.spin.abs());
        edge.length() / (face.compression.sqrt() * face.tension.sqrt())
    }

    pub fn transmit(&self, face: &Face, point: DVec2, center: DVec2, receiver: &mut Course) {
        let f = self.force(face, point - center);
        // Include the unit square's intrinsic polar moment. Descending
        // one voxel converts horizontal force into overturning moment.
        receiver.lateral.apply_at(point, f, self.spin / 6.);
        receiver.moment += f;
    }
}
