use super::{Contact, Cue, Strongest, Surface, Thresholds};
use glam::DVec3;
use roxlap_physics::{BodyId, Impacts, PhysicsWorld, TerrainImpact};

fn local(world: &PhysicsWorld, id: BodyId, at: DVec3) -> Option<DVec3> {
    let pose = world.body(id)?;
    Some(pose.rotation.conjugate() * (at - pose.position))
}

/// Owned results of a physics tick. They can be read separately or
/// iterated in playback order, even after the world changes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cues {
    /// Strongest strike from the designated projectile.
    pub projectile: Option<Cue>,
    /// Strongest eligible debris contact.
    pub landing: Option<Cue>,
}

impl IntoIterator for Cues {
    type Item = Cue;
    type IntoIter = std::iter::Flatten<std::array::IntoIter<Option<Cue>, 2>>;
    fn into_iter(self) -> Self::IntoIter {
        [self.projectile, self.landing].into_iter().flatten()
    }
}

fn moving_contact(
    world: &PhysicsWorld,
    h: &roxlap_physics::Impact,
    other: BodyId,
    body: &impl Fn(BodyId, DVec3) -> Option<(Surface, f64)>,
) -> Option<Contact> {
    let a = body(h.body, h.point)?;
    let pose = world.body(h.body)?;
    let at = pose.position + pose.rotation * h.point;
    let b = body(other, local(world, other, at)?)?;
    Contact::between(a, b, at)
}

impl Thresholds {
    /// Resolve one physics tick before editing bodies or terrain. Emits at most
    /// one hit from the designated projectile, then one independent landing.
    /// Requires the `physics` feature.
    ///
    /// The body callback receives a body ID and a point relative to its
    /// pivot in local axes, in world units. Return a surface and mass in kg
    /// or `None` to skip this body. For a voxel object sample
    /// [`contact_material`](roxlap_physics::VoxelVolume::contact_material)
    /// at `pivot + local_point / voxel_size`. The terrain callback receives
    /// the struck grid and cell through [`TerrainImpact`]. An unclassified
    /// surface still allows a projectile's own hard attack.
    ///
    /// The result holds no world or callback borrows.
    #[must_use]
    pub fn cues(
        &self,
        world: &PhysicsWorld,
        hits: &Impacts,
        projectile: Option<BodyId>,
        body: impl Fn(BodyId, DVec3) -> Option<(Surface, f64)>,
        terrain: impl Fn(&TerrainImpact) -> Option<Surface>,
    ) -> Cues {
        let strike = projectile.and_then(|id| self.shot(world, hits, id, &body, &terrain));
        let mut best = Strongest::new(*self);
        for h in hits.terrain().iter().filter(|h| Some(h.body) != projectile) {
            best.consider(h.speed, h.impulse, || {
                let moving = body(h.body, local(world, h.body, h.point)?)?;
                Contact::fixed(moving, terrain(h)?, h.point)
            });
        }
        for h in hits.as_slice() {
            let Some(other) = h.other else { continue };
            if projectile == Some(h.body) || projectile == Some(other) {
                continue;
            }
            best.consider(h.speed, h.impulse, || {
                moving_contact(world, h, other, &body)
            });
        }
        Cues {
            projectile: strike,
            landing: best.cue(),
        }
    }

    fn shot(
        &self,
        world: &PhysicsWorld,
        hits: &Impacts,
        id: BodyId,
        body: &impl Fn(BodyId, DVec3) -> Option<(Surface, f64)>,
        terrain: &impl Fn(&TerrainImpact) -> Option<Surface>,
    ) -> Option<Cue> {
        let hit = hits
            .as_slice()
            .iter()
            .filter(|h| h.body == id && h.speed >= self.min_speed)
            .max_by(|a, b| a.impulse.total_cmp(&b.impulse))?;
        let pose = world.body(id)?;
        let at = pose.position + pose.rotation * hit.point;
        let target = match hit.other {
            Some(other) => local(world, other, at)
                .and_then(|p| body(other, p))
                .map(|(surface, _)| surface),
            None => hits
                .terrain()
                .iter()
                .filter(|h| h.body == id && h.speed >= self.min_speed)
                .max_by(|a, b| a.impulse.total_cmp(&b.impulse))
                .and_then(terrain),
        };
        self.projectile(hit.speed, hit.impulse, target, at)
    }
}

#[cfg(test)]
mod tests {
    use crate::impact::{Effect, Pair, Size, Surface, Thresholds};
    use glam::{DVec3, IVec3};
    use roxlap_physics::{Anchor, Body, Config, Impacts, PhysicsWorld};
    use roxlap_scene::{GridTransform, Scene, VoxColor};
    use std::time::{Duration, Instant};

    #[test]
    fn one_solver_contact_can_drive_a_strike_or_a_landing_but_never_both() {
        for fixed in [false, true] {
            let mut world = PhysicsWorld::new(Config::default()).unwrap();
            let mut scene = Scene::new();
            let grid = scene.add_grid(GridTransform::identity());
            if fixed {
                scene.grid_mut(grid).unwrap().set_rect(
                    IVec3::new(-2, -2, 0),
                    IVec3::new(2, 2, 1),
                    Some(VoxColor::rgb(40, 40, 40)),
                );
            } else {
                world.spawn(Body::ball(DVec3::Z, 1., 2.)).unwrap();
            }
            let mut ball = Body::ball(-DVec3::Z * 0.8, 0.5, 2.);
            ball.velocity = DVec3::Z * 6.;
            let id = world.spawn(ball).unwrap();
            let mut hits = Impacts::default();
            let start = Instant::now();
            let anchors = [Anchor {
                center: DVec3::ZERO,
                radius: 5.,
            }];
            while hits.as_slice().is_empty() {
                assert!(start.elapsed() < Duration::from_secs(8));
                if !world
                    .step_with_impacts(&scene, &anchors, &mut hits)
                    .unwrap()
                    .advanced
                {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            let body = |who, point: DVec3| {
                let surface = if who == id {
                    assert!(point.z > 0.);
                    Surface::Ceramic
                } else {
                    assert!(point.z < 0.);
                    Surface::Glass
                };
                Some((surface, 2.))
            };
            for projectile in [None, Some(id)] {
                let cues: Vec<_> = Thresholds::default()
                    .cues(&world, &hits, projectile, body, |h| {
                        assert_eq!(h.grid, grid);
                        Some(Surface::Glass)
                    })
                    .into_iter()
                    .collect();
                assert_eq!(cues.len(), 1);
                let expected = if projectile.is_some() {
                    Effect::Strike(Pair::GlassStone)
                } else {
                    Effect::Contact(Pair::GlassCeramic, Size::Chip)
                };
                assert_eq!(cues[0].effect, expected);
                assert!(cues[0].at.z.abs() < 0.2);
            }
        }
    }
}
