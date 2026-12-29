//! Swept debris contacts against the occupied cells, even when Rapier is
//! using a reduced pile collider. No permanent colliders on the actors.
use super::{Cue, DVec3, N, People, Pose, ragdoll::radius};
use crate::{
    edit::{PIVOT, Volume},
    play::SCALE,
    props::{Kind, Works},
};
use roxlap_physics::{BodyState, DT, PhysicsWorld};

impl People {
    // Props cannot be added or retired between these two samples. Rebuild
    // the list on retries, before fracture processing changes that ordering.
    pub fn before_step(&mut self, works: &Works, world: &PhysicsWorld) {
        self.moving.clear();
        for (index, prop) in works.props.iter().enumerate() {
            if matches!(prop.kind, Kind::DEBRIS | Kind::BOMB)
                && let Some(body) = world.body(prop.id)
            {
                self.moving.push((index, body));
            }
        }
    }

    pub fn after_step(&mut self, works: &Works, world: &PhysicsWorld, out: &mut Vec<Cue>) {
        self.supports.clear();
        self.rubble = works.rubble.as_ref().map(|p| p.layer.grid());
        if self.moving.is_empty() {
            return;
        }
        let poses: [Pose; N] = std::array::from_fn(|i| self.pose(i));
        while let Some((index, before)) = self.moving.pop() {
            let prop = &works.props[index];
            let Some(after) = world.body(prop.id) else {
                continue;
            };
            self.supports.add(&prop.volume.shape, before, after);
            let Some(flight) = Flight::new(&prop.volume, before, after) else {
                continue;
            };
            for (i, pose) in poses.iter().enumerate() {
                if self.down[i].is_none()
                    && let Some((at, travel)) = flight.hit(pose)
                {
                    self.knock(i, at, travel, out);
                }
            }
        }
    }
}

struct Flight<'a> {
    piece: &'a Volume,
    before: BodyState,
    after: BodyState,
    reach: f64,
    min_travel: f64,
}

impl<'a> Flight<'a> {
    fn new(piece: &'a Volume, before: BodyState, after: BodyState) -> Option<Self> {
        // Require both a closing speed and enough kinetic energy. A tiny
        // chip or a slowly settling block should not topple a passer-by.
        let mass = piece.kg_per_cell * f64::from(piece.shape.count());
        let min_travel = (6. / mass).sqrt().max(2.) * SCALE * DT;
        let [lo, hi] = piece.shape.local_bounds();
        let r = lo.abs().max(hi.abs()).length();
        let distance = after.position.distance(before.position);
        let turn = after.rotation.angle_between(before.rotation);
        if distance + r * turn < min_travel {
            return None;
        }
        Some(Self {
            piece,
            before,
            after,
            reach: r + distance + 19.,
            min_travel,
        })
    }

    fn hit(&self, pose: &Pose) -> Option<(DVec3, DVec3)> {
        if self.after.position.distance_squared(pose.0[0]) > self.reach * self.reach {
            return None;
        }
        for (joint, &at) in pose.0.iter().enumerate() {
            // Carry the stationary joint backwards through the rotating
            // model. This also catches the tip of a toppling beam.
            let local = |b: BodyState| b.rotation.conjugate() * (at - b.position);
            let (a, b) = (local(self.before), local(self.after));
            if a.distance(b) >= self.min_travel && self.touches(a, b, radius(joint)) {
                return Some((at, self.after.rotation * (a - b)));
            }
        }
        None
    }

    fn touches(&self, start: DVec3, end: DVec3, radius: f64) -> bool {
        let scale = self.piece.scale;
        let a = PIVOT.as_dvec3() + start / scale;
        let b = PIVOT.as_dvec3() + end / scale;
        let pad = DVec3::splat(radius / scale);
        let lo = (a.min(b) - pad).floor().as_ivec3();
        let hi = (a.max(b) + pad).floor().as_ivec3();
        let d = b - a;
        self.piece.grid.cells_in_box(lo, hi).any(|(cell, _)| {
            let min = cell.as_dvec3();
            let t = ((min + DVec3::splat(0.5) - a).dot(d) / d.length_squared()).clamp(0., 1.);
            let point = a + t * d;
            point.distance_squared(point.clamp(min, min + DVec3::ONE)) <= pad.x * pad.x
        })
    }
}

#[test]
fn the_threshold_speed_counts_and_a_turning_beam_can_hit_with_its_tip() {
    use crate::architecture::paint;
    use glam::{DQuat, IVec3};
    let beam = Volume::new([10, 1, 1], 1., 12., None, |g| {
        g.set_rect(
            PIVOT - IVec3::X * 10,
            PIVOT + IVec3::X * 10,
            Some(paint(0x99_99_99)),
        );
    })
    .unwrap();
    let after = BodyState {
        position: DVec3::ZERO,
        rotation: DQuat::IDENTITY,
        velocity: DVec3::ZERO,
        sleeping: false,
        suspended: false,
    };
    let on_axis = Pose([DVec3::ZERO; 15]);
    let before = BodyState {
        position: -DVec3::Y * (2. * SCALE * DT),
        ..after
    };
    assert!(
        Flight::new(&beam, before, after)
            .unwrap()
            .hit(&on_axis)
            .is_some()
    );
    let turn = BodyState {
        rotation: DQuat::from_rotation_z(0.45),
        ..after
    };
    let flight = Flight::new(&beam, turn, after).unwrap();
    assert!(flight.hit(&on_axis).is_none());
    assert!(flight.hit(&Pose([DVec3::X * 9.; 15])).is_some());
}
