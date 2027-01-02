//! Only the window owns renderer instances. A drawing contains all poses,
//! plus exactly the voxel pages changed since the preceding publication.
use super::*;
use roxlap_physics::BodyState;
use roxlap_render::{ParticleEmitterDef, Rgb, TileDelta, TiledSprites};
use roxlap_scene_demo::sand::{Spray, SprayView};
use std::collections::HashMap;

#[derive(Default)]
pub struct Drawing {
    pub(crate) sand: Option<(Spray, f32)>,
    pub(crate) flood: Option<std::sync::Arc<city::flood::Sheet>>,
    pub(crate) water: Option<std::sync::Arc<crate::breach::Surface>>,
    pub(crate) people: Vec<city::people::Pose>,
    bodies: HashMap<BodyId, (BodyState, f64)>,
    pages: HashMap<BodyId, TileDelta>,
    cables: HashMap<JointId, [DVec3; 2]>,
    shot: Option<(BodyId, BodyState)>,
    pub(crate) dust: Vec<(DynSpriteTransform, Rgb, u8, u8)>,
}

impl Drawing {
    fn same_water(&self, old: &Self) -> bool {
        match (&self.water, &old.water) {
            (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        }
    }

    fn effects_active(&self) -> bool {
        !self.dust.is_empty()
            || self.shot.is_some()
            || self.sand.as_ref().is_some_and(|(p, _)| !p.is_empty())
    }

    // Compare both snapshots before draining page updates. A changing pair
    // also means that interpolation can move a sprite between snapshots.
    fn unchanged(&self, old: &Self) -> bool {
        self.same_water(old)
            && self.flood.as_ref().map(std::sync::Arc::as_ptr)
                == old.flood.as_ref().map(std::sync::Arc::as_ptr)
            && self.pages.is_empty()
            && !self.effects_active()
            && !old.effects_active()
            && self.people == old.people
            && self.cables == old.cables
            && self.bodies.len() == old.bodies.len()
            && self.bodies.iter().all(|(id, (now, scale))| {
                old.bodies.get(id).is_some_and(|(then, size)| {
                    size == scale && now.position == then.position && now.rotation == then.rotation
                })
            })
    }
}

pub struct Models {
    sand: SprayView,
    water: Option<crate::breach::WaterView>,
    costumes: city::people::costume::Costumes,
    bodies: TiledSprites<BodyId>,
    cables: HashMap<JointId, SpriteInstanceId>,
    shot: Option<SpriteInstanceId>,
    dust: Vec<SpriteInstanceId>,
    emitter: ParticleEmitterDef,
    previous: Drawing,
    current: Drawing,
}

impl Works {
    pub fn register(&mut self, r: &mut SceneRenderer) -> Models {
        self.backend = Some(r.backend());
        let dust = stonework::Dust::new(r);
        let emitter = dust.small.clone();
        self.dust = Some(dust);
        let cable = r.add_sprite_model(&cable_mesh());
        let cables = self
            .cables
            .iter()
            .map(|&id| {
                (
                    id,
                    r.add_sprite_instance_posed(cable, DynSpriteTransform::default())
                        .unwrap(),
                )
            })
            .collect();
        let mut bodies = TiledSprites::default();
        let mut crate_model = None;
        for p in &mut self.props {
            if p.volume.tiled() {
                continue;
            }
            let model = if p.kind == Kind::CARGO {
                *crate_model.get_or_insert_with(|| p.volume.register(r))
            } else {
                p.volume.register(r)
            };
            assert!(bodies.attach(r, p.id, model));
        }
        Models {
            sand: SprayView::default(),
            water: None,
            costumes: city::people::costume::Costumes::default(),
            bodies,
            cables,
            emitter,
            shot: None,
            dust: Vec::new(),
            previous: Drawing::default(),
            current: Drawing::default(),
        }
    }

    pub fn drawing(&mut self, world: &PhysicsWorld) -> Drawing {
        let mut frame = Drawing::default();
        for p in &mut self.props {
            let v = &mut p.volume;
            frame
                .bodies
                .insert(p.id, (world.body(p.id).unwrap(), v.scale));
            if let Some(changes) = v
                .tiles
                .publish(&v.grid, self.backend.expect("registered scene"))
            {
                frame.pages.insert(p.id, changes);
            }
        }
        frame.cables = self
            .cables
            .iter()
            .filter_map(|&id| Some((id, world.joint_points(id)?)))
            .collect();
        frame.shot = self.shot.and_then(|id| Some((id, world.body(id)?)));
        if let Some(dust) = &self.dust {
            frame.dust = dust
                .pool
                .particles()
                .iter()
                .map(|p| (p.transform(), p.tint, p.alpha, 0))
                .collect();
        }
        frame
    }
}

fn blend(previous: Option<BodyState>, mut body: BodyState, alpha: f64) -> BodyState {
    if let Some(old) = previous {
        body.position = old.position.lerp(body.position, alpha);
        body.rotation = old.rotation.slerp(body.rotation, alpha);
    }
    body
}

fn shot_model() -> roxlap_render::Kv6 {
    roxlap_render::Kv6::from_fn(6, 6, 6, |x, y, z| {
        let v = DVec3::new(x as f64, y as f64, z as f64) - DVec3::splat(2.5);
        (v.length_squared() <= 9.).then(|| paint(if z == 2 { GOLD } else { IRON }))
    })
}

impl Models {
    pub fn flood(&self) -> Option<&std::sync::Arc<city::flood::Sheet>> {
        self.current.flood.as_ref()
    }

    pub fn accept(&mut self, mut frame: Drawing, r: &mut SceneRenderer) -> bool {
        let unchanged = frame.unchanged(&self.current);
        if !frame.same_water(&self.current)
            && let Some(s) = frame.water.as_deref()
        {
            self.water
                .get_or_insert_with(|| crate::breach::WaterView::new(r))
                .draw(r, s);
        }
        self.bodies.retain(r, |id| frame.bodies.contains_key(&id));
        self.cables.retain(|id, instance| {
            let keep = frame.cables.contains_key(id);
            if !keep {
                r.remove_sprite_instance(*instance);
            }
            keep
        });
        self.bodies.apply(r, std::mem::take(&mut frame.pages));
        self.dust(&frame.dust, r);
        self.previous = std::mem::replace(&mut self.current, frame);
        unchanged
    }

    // A dust slot can switch between debris and windblown sand. Slots are
    // reusable even when the particle pool swap-removes a dead grain.
    fn dust(&mut self, particles: &[(DynSpriteTransform, Rgb, u8, u8)], r: &mut SceneRenderer) {
        while self.dust.len() > particles.len() {
            r.remove_sprite_instance(self.dust.pop().unwrap());
        }
        for (index, &(xf, tint, alpha, material)) in particles.iter().enumerate() {
            let id = if let Some(&id) = self.dust.get(index) {
                r.set_sprite_instance_transform(id, xf);
                id
            } else {
                let id = r.add_sprite_instance_posed(self.emitter.model, xf).unwrap();
                r.set_sprite_instance_lighting(id, self.emitter.lighting);
                r.set_sprite_instance_shadow_flags(id, self.emitter.shadows);
                self.dust.push(id);
                id
            };
            r.set_sprite_instance_tint(id, tint);
            r.set_sprite_instance_alpha(id, alpha);
            r.set_sprite_instance_material(id, material);
        }
    }

    pub fn pose_sand(&mut self, eye: [f64; 3], alpha: f64, r: &mut SceneRenderer) {
        if let Some((spray, half)) = &self.current.sand {
            self.sand
                .draw(r, spray, f32::midpoint(*half, alpha as f32), eye);
        }
    }

    pub fn pose(&mut self, alpha: f64, r: &mut SceneRenderer) {
        self.costumes
            .draw(&self.previous.people, &self.current.people, alpha, r);
        for (id, &(body, scale)) in &self.current.bodies {
            let old = self.previous.bodies.get(id).map(|p| p.0);
            let pose = blend(old, body, alpha);
            self.bodies.set_pose(
                r,
                *id,
                GridTransform {
                    origin: pose.position,
                    rotation: pose.rotation,
                    voxel_world_size: scale,
                },
            );
        }
        for (id, points) in &self.current.cables {
            let old = self.previous.cables.get(id).unwrap_or(points);
            let ends = std::array::from_fn(|i| old[i].lerp(points[i], alpha));
            r.set_sprite_instance_transform(self.cables[id], cable_pose(ends));
        }
        if let Some((id, body)) = self.current.shot {
            let old = self
                .previous
                .shot
                .filter(|(prev, _)| *prev == id)
                .map(|p| p.1);
            self.pose_shot(blend(old, body, alpha), r);
        }
    }

    fn pose_shot(&mut self, body: BodyState, r: &mut SceneRenderer) {
        let xf = pose(body.position, body.rotation, 1.);
        if let Some(id) = self.shot {
            r.set_sprite_instance_transform(id, xf);
        } else {
            let model = r.add_sprite_model(&shot_model());
            self.shot = r.add_sprite_instance_posed(model, xf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_unchanged_poses_and_geometry_can_reuse_a_frame() {
        let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
        let body = world
            .spawn(roxlap_physics::Body::ball(DVec3::ZERO, 1., 1.))
            .unwrap();
        let state = world.body(body).unwrap();
        let mut old = Drawing::default();
        let mut new = Drawing::default();
        assert!(new.unchanged(&old));
        new.bodies.insert(body, (state, 1.));
        assert!(!new.unchanged(&old));
        old.bodies.insert(body, (state, 1.));
        assert!(new.unchanged(&old));
        new.bodies.get_mut(&body).unwrap().0.position.x += 0.1;
        assert!(!new.unchanged(&old));
        new.bodies.insert(body, (state, 2.));
        assert!(!new.unchanged(&old));
        new.bodies.insert(body, (state, 1.));
        new.shot = Some((body, state));
        assert!(!new.unchanged(&old) && !old.unchanged(&new));
        new.shot = None;
        new.dust
            .push((DynSpriteTransform::default(), Rgb(0), 255, 0));
        assert!(!new.unchanged(&old) && !old.unchanged(&new));
        new.dust.clear();
        let mut tiles = roxlap_render::VoxelTiles::new(PIVOT, &[]);
        let replacement = tiles.publish(&[][..], roxlap_render::Backend::Cpu).unwrap();
        new.pages.insert(body, replacement);
        assert!(!new.unchanged(&old));
    }

    #[test]
    fn drawing_publishes_only_the_edited_crate_and_resolves_live_cables() {
        let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
        let mut works = Works {
            backend: Some(roxlap_render::Backend::Cpu),
            ..Works::default()
        };
        works.stack_cargo(&mut world).unwrap();
        let id = works.props[0].id;
        let point = world.body(id).unwrap().position;
        let tie = world.pin_at(id, point, Joint::Ball).unwrap();
        works.cables.push(tie);
        let before = works.drawing(&world);
        assert!(before.pages.is_empty());
        assert_eq!(before.cables[&tie], [point, point]);

        let v = &mut works.props[0].volume;
        let corner = IVec3::splat(25);
        assert!(v.grid.set_voxel(corner, None));
        v.tiles.changed([corner]);
        let edited = works.drawing(&world);
        assert_eq!(edited.pages.len(), 1);
        assert!(edited.pages[&id].replaces_all());
        assert_eq!(edited.pages[&id].keys().collect::<Vec<_>>(), [[0; 3]]);
        assert!(!edited.unchanged(&before));

        assert!(world.disconnect(tie));
        let next = works.drawing(&world);
        assert!(next.pages.is_empty());
        assert!(next.cables.is_empty());
        assert!(works.drawing(&world).unchanged(&next));
    }

    #[test]
    fn interpolate_existing_bodies_and_snap_new_ones() {
        let a = BodyState {
            position: DVec3::ZERO,
            rotation: DQuat::IDENTITY,
            velocity: DVec3::ZERO,
            sleeping: false,
            suspended: false,
        };
        let b = BodyState {
            position: DVec3::X * 6.,
            rotation: DQuat::from_rotation_z(1.2),
            ..a
        };
        let mid = blend(Some(a), b, 0.5);
        assert!(mid.position.distance(DVec3::X * 3.) < 1e-8);
        assert!(mid.rotation.angle_between(DQuat::from_rotation_z(0.6)) < 1e-6);
        let spawned = blend(None, b, 0.);
        assert_eq!(spawned.position, b.position);
        assert_eq!(spawned.rotation, b.rotation);
    }
}
