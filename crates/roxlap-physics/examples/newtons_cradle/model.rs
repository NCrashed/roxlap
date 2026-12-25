//! Five point masses on one-metre rods, in the plane of the rail.
//! Each mass is 1 kg. Adjacent spherical surfaces can compress but cannot pull.
use glam::DVec2;

const DIAMETER: f64 = 0.25;
const G: f64 = 9.81;
const STIFFNESS: f64 = 1e9;
const H: f64 = 1e-5;

pub struct Cradle {
    pub angle: [f64; 5],
    speed: [f64; 5],
}

impl Cradle {
    pub fn new(lift: usize) -> Self {
        let mut angle = [0.; 5];
        angle[..lift].fill(-0.56);
        Self {
            angle,
            speed: [0.; 5],
        }
    }

    fn radial(&self) -> [DVec2; 5] {
        self.angle.map(|theta| {
            let (s, c) = theta.sin_cos();
            DVec2::new(s, c)
        })
    }

    fn acceleration(&self) -> [f64; 5] {
        let arms = self.radial();
        let mut a = arms.map(|r| -G * r.x);
        for i in 0..4 {
            let d = DVec2::X * DIAMETER + arms[i + 1] - arms[i];
            let length = d.length();
            let compression = DIAMETER - length;
            if compression > 0. {
                // Hertz's normal force projected onto each pendulum's tangent.
                let f = d * (STIFFNESS * compression * compression.sqrt() / length);
                a[i] -= f.perp_dot(arms[i]);
                a[i + 1] += f.perp_dot(arms[i + 1]);
            }
        }
        a
    }

    // One 40 ms GIF frame. Only these five angles pay for contact resolution.
    pub fn advance(&mut self) {
        let mut a = self.acceleration();
        for _ in 0..4000 {
            for ((angle, v), acc) in self.angle.iter_mut().zip(&mut self.speed).zip(a) {
                *v += 0.5 * H * acc;
                *angle += H * *v;
            }
            a = self.acceleration();
            for (v, acc) in self.speed.iter_mut().zip(a) {
                *v += 0.5 * H * acc;
            }
        }
    }

    #[cfg(test)]
    fn energy(&self) -> f64 {
        let mut energy = 0.;
        for (v, theta) in self.speed.iter().zip(self.angle) {
            energy += 0.5 * v * v + G * (1. - theta.cos());
        }
        for pair in self.radial().windows(2) {
            let delta = DIAMETER - (DVec2::X * DIAMETER + pair[1] - pair[0]).length();
            energy += 0.4 * STIFFNESS * delta.max(0.).powf(2.5);
        }
        energy
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_ball_launches_its_opposite_and_energy_is_bounded() {
        let mut toy = Cradle::new(1);
        let initial = toy.energy();
        let mut peak = 0.0_f64;
        for _ in 0..100 {
            toy.advance();
            peak = peak.max(toy.angle[4]);
            assert!((toy.energy() / initial - 1.).abs() < 0.001);
        }
        assert!(peak > 0.5);
    }
    #[test]
    fn two_balls_transfer_more_motion_to_the_penultimate_ball() {
        let mut one = Cradle::new(1);
        let mut two = Cradle::new(2);
        for _ in 0..24 {
            one.advance();
            two.advance();
        }
        assert!(two.angle[3] > one.angle[3] + 0.25);
        assert!(two.angle[4] > 0.48);
    }
}
