//! Retain a point on a bone so the grip follows the limb as it rotates.
use super::{
    DVec3, People, Pose,
    ragdoll::{BONES, radius},
};

#[derive(Clone, Copy)]
pub(crate) struct Grip {
    actor: usize,
    a: usize,
    b: usize,
    t: f64,
}

impl Grip {
    fn on(self, p: &Pose) -> DVec3 {
        p.0[self.a].lerp(p.0[self.b], self.t)
    }

    pub fn point(self, people: &People) -> Option<DVec3> {
        Some(self.on(&people.down[self.actor].as_ref()?.now))
    }

    pub fn pull(self, people: &mut People, goal: DVec3) {
        let Some(body) = &mut people.down[self.actor] else {
            return;
        };
        let point = self.on(&body.now);
        let velocity = point - self.on(&body.prev);
        // Apply a damped spring to the Verlet velocity. The normal constraints
        // and terrain contacts still run, including when a hand is held.
        let dv = ((goal - point) * 0.37 - velocity * 0.87).clamp_length_max(2.8);
        body.prev.0[self.a] -= dv * (1. - self.t);
        body.prev.0[self.b] -= dv * self.t;
        body.wake();
    }
}

impl People {
    pub fn pick(&self, eye: DVec3, dir: DVec3, limit: f64) -> Option<(Grip, f64)> {
        let mut nearest = limit;
        let mut hit = None;
        for (actor, body) in self.down.iter().enumerate() {
            let Some(body) = body else { continue };
            // Adjacent spheres overlap even along a forearm or shin.
            for (a, b, length) in BONES {
                let steps = length.ceil() as usize;
                for i in 0..=steps {
                    let t = i as f64 / steps as f64;
                    let grip = Grip { actor, a, b, t };
                    let r = radius(a) * (1. - t) + radius(b) * t;
                    let delta = grip.on(&body.now) - eye;
                    let depth = delta.dot(dir);
                    let chord = r * r - (delta - dir * depth).length_squared();
                    if chord >= 0. && depth > 0. && depth - chord.sqrt() < nearest {
                        nearest = depth - chord.sqrt();
                        hit = Some((grip, depth.min(limit)));
                    }
                }
            }
        }
        hit
    }
}
