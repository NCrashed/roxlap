//! A small Verlet skeleton with a braced rib cage and free elbows/knees.
//! It collides directly with the editable grid, even outside Rapier's
//! active regions. No extra physics anchors or debris slots per person.
use super::{DVec3, Pose};
type Contacts<'a> = roxlap_physics::JointContacts<'a, 15>;
use roxlap_physics::DT;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub(super) struct Doll {
    pub now: Pose,
    pub(super) prev: Pose,
    pub(super) age: u16,
}

pub(super) const BONES: [(usize, usize, f64); 23] = [
    (0, 1, 8.),
    (1, 2, 4.),
    (0, 2, 11.8),
    (1, 3, 4.),
    (1, 6, 4.),
    (3, 6, 8.),
    (0, 3, 8.95),
    (0, 6, 8.95),
    (0, 9, 2.),
    (0, 12, 2.),
    (9, 12, 4.),
    (3, 9, 8.25),
    (6, 12, 8.25),
    (3, 12, 10.),
    (6, 9, 10.),
    (3, 4, 5.),
    (4, 5, 5.),
    (6, 7, 5.),
    (7, 8, 5.),
    (9, 10, 5.9),
    (10, 11, 5.9),
    (12, 13, 5.9),
    (13, 14, 5.9),
];

impl Pose {
    // Joint spheres plus the midpoints of the spine and long bones.
    // The gap between neighbouring samples is smaller than the ball diameter.
    pub(super) fn contact(
        &self,
        scene: &roxlap_scene::Scene,
        from: DVec3,
        travel: DVec3,
    ) -> Option<DVec3> {
        let joints = self.0.iter().enumerate().map(|(i, &p)| (p, radius(i)));
        let bones = [
            (0, 1),
            (3, 4),
            (4, 5),
            (6, 7),
            (7, 8),
            (9, 10),
            (10, 11),
            (12, 13),
            (13, 14),
        ];
        let midpoints = bones.map(|(a, b)| (self.0[a].midpoint(self.0[b]), radius(b)));
        joints.chain(midpoints).find_map(|(p, r)| {
            let t = ((p - from).dot(travel) / travel.length_squared()).clamp(0., 1.);
            let center = from + travel * t;
            let offset = p - center;
            let d = offset.length();
            if d > crate::props::targets::BALL_RADIUS + r {
                return None;
            }
            // A thin wall can fit between the two spheres.
            (d < 1e-6 || scene.raycast(center, offset / d, d).is_none()).then_some(p)
        })
    }
}

pub(super) const MAX_TRAVEL: f64 = 3.8;

impl Doll {
    // Preserve the first half-second, which also times the other
    // gladiator's transition out of the bout.
    pub(super) fn wake(&mut self) {
        self.age = self.age.min(60);
    }

    pub(super) fn kick(&mut self, at: DVec3, travel: DVec3) {
        self.wake();
        let v = travel.clamp_length_max(3.);
        let impulse = v - DVec3::Z * (v.truncate().length() * 0.20);
        for (p, prev) in self.now.0.iter().zip(&mut self.prev.0) {
            let local = 1. / (1. + p.distance_squared(at) / 30.);
            *prev -= impulse * (0.72 + 0.60 * local);
        }
    }

    pub fn new(now: &Pose, mut prev: Pose, dir: DVec3, seed: usize) -> Self {
        let side = DVec3::Z.cross(dir);
        for (i, p) in prev.0.iter_mut().enumerate() {
            let flutter = (seed as f64 * 1.72 + i as f64 * 0.83).sin();
            let high = (now.0[0].z - now.0[i].z) / 12.;
            let velocity = (now.0[i] - *p).clamp_length_max(0.65)
                + dir * (0.91 + 0.41 * high)
                + side * flutter * 0.34
                - DVec3::Z * (0.57 + 0.19 * flutter) * dir.length();
            *p = now.0[i] - velocity;
        }
        Self {
            now: *now,
            prev,
            age: 0,
        }
    }

    pub fn valid(&self) -> bool {
        self.now
            .0
            .iter()
            .chain(&self.prev.0)
            .all(|p| p.is_finite() && p.abs().max_element() < 100_000.)
    }

    pub(super) fn step_on(
        &mut self,
        supports: &mut roxlap_physics::MovingSupports<15>,
        ground: &roxlap_scene::Grid,
        rubble: Option<&roxlap_scene::Grid>,
    ) {
        let contacts = supports.contacts(
            &self.now.0,
            std::array::from_fn(radius),
            MAX_TRAVEL + 2.,
            ground,
            rubble,
        );
        self.step(&contacts);
    }

    pub fn step(&mut self, contacts: &Contacts<'_>) {
        if self.age >= 240 && !contacts.moving() && self.resting(contacts) {
            return;
        }
        self.age = self.age.saturating_add(1);
        let before = self.now;
        for (i, p) in self.now.0.iter_mut().enumerate() {
            let velocity = (*p - self.prev.0[i]).clamp_length_max(MAX_TRAVEL);
            *p += velocity * 0.985 + DVec3::Z * (9.81 * crate::play::SCALE * DT * DT);
        }
        self.prev = before;
        for _ in 0..5 {
            for (a, b, length) in BONES {
                constrain(&mut self.now.0, a, b, length);
            }
            for (i, p) in self.now.0.iter_mut().enumerate() {
                contacts.resolve(i, p, &mut self.prev.0[i], 0.68);
                collide(contacts, before.0[i], p, &mut self.prev.0[i], radius(i));
            }
        }
    }

    fn resting(&self, contacts: &Contacts<'_>) -> bool {
        // Recheck the surface after later edits or a delayed stand collapse.
        [0, 1, 2].into_iter().any(|i| {
            let at = self.now.0[i] + DVec3::Z * (radius(i) + 0.4);
            contacts.supports(i, at)
        })
    }
}

pub(super) fn radius(i: usize) -> f64 {
    match i {
        0 | 1 => 2.35,
        2 => 3.,
        _ => 1.15,
    }
}

fn constrain(p: &mut [DVec3; 15], a: usize, b: usize, length: f64) {
    let delta = p[b] - p[a];
    let offset = (delta - delta.normalize_or_zero() * length) * 0.5;
    p[b] -= offset;
    p[a] += offset;
}

fn collide(contacts: &Contacts<'_>, start: DVec3, p: &mut DVec3, old: &mut DVec3, r: f64) {
    // Resolve side contacts independently so the limbs slide along a wall.
    if contacts.solid(*p) {
        p.x = old.x;
        p.y = old.y;
    }
    let foot = DVec3::Z * r;
    if let Some(top) = contacts.floor_z(start + foot, *p + foot) {
        p.z = top - r;
        old.z = p.z;
        *old = old.lerp(*p, 0.22);
    }
}
