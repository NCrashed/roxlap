//! One billow profile for the KV6 plume, bomb trails and the depth
//! slices of the surge. Tint and extinction control heat and age.
use super::{Eruption, VENT, paint};
use crate::props::{city::eruption::SURGE, pose};
use glam::{DQuat, DVec3};
use roxlap_render::{
    Kv6, Material, Rgb, SceneRenderer, ShadowFlags, SpriteInstanceId, SpriteModelId,
};

mod slices;

const ASH: u8 = 3;
const FIRE: u8 = 4;

const RADIUS: f64 = 4.2;

fn sample(p: DVec3) -> Option<u32> {
    let lobes = (p.x * 1.1).cos() * (p.y * 0.88).sin() + (p.y * 0.71 + p.z).cos() * 0.72;
    let light = (195. + p.z * 8. + lobes * 17.).clamp(124., 255.) as u32;
    (p.length() + 0.68 * lobes < RADIUS).then_some(light)
}

fn billow() -> Kv6 {
    Kv6::from_fn_keep_interior(
        10,
        10,
        10,
        |x, y, z| {
            let p = DVec3::new(f64::from(x), f64::from(y), f64::from(z)) - DVec3::splat(4.5);
            sample(p).map(|light| paint(light * 0x01_01_01))
        },
        |_| true,
    )
}

// A coarse glowing skin hugs the actual ridges. Only the hot channels are
// populated, so the cone still occludes the far side of the eruption.
const LAVA_TOP: i32 = -76;
fn lava() -> Kv6 {
    let mut flows = vec![None; 104 * 104];
    for x in 0..104 {
        for y in 0..104 {
            let (dx, dy) = (2 * x - 104, 2 * y - 104);
            let r = f64::from(dx).hypot(f64::from(dy));
            let a = f64::from(dy).atan2(f64::from(dx));
            let lane =
                (a * 7. + 0.46 * (0.16 * r + 3. * a).sin() + 0.23 * (0.38 * r - 9. * a).cos())
                    .sin()
                    .abs();
            let limit = 79. + 21. * (5. * a).sin();
            if r > limit || (r > 27. && lane * r > 21. - 0.16 * r) {
                continue;
            }
            let (z, _) = crate::props::city::eruption::slope_at(dx, dy);
            let color = if lane < 0.13 { 0xff_b4_34 } else { 0xff_3c_05 };
            flows[(x * 104 + y) as usize] = Some(((z - LAVA_TOP) / 2, paint(color)));
        }
    }
    Kv6::from_fn(104, 104, 104, |x, y, z| {
        let (top, c) = flows[(104 * x + y) as usize]?;
        (top.abs_diff(z as i32) <= 2).then_some(c)
    })
}

struct Puff {
    at: DVec3,
    radius: f64,
    angle: f64,
    color: u32,
    alpha: f64,
    material: u8,
}

impl Puff {
    fn smoke(at: DVec3, radius: f64, angle: f64, color: u32, alpha: f64) -> Self {
        Self {
            at,
            radius,
            angle,
            color,
            alpha,
            material: ASH,
        }
    }

    fn fire(at: DVec3, radius: f64, angle: f64, alpha: f64) -> Self {
        Self {
            material: FIRE,
            ..Self::smoke(at, radius, angle, 0xff_82_17, alpha)
        }
    }
}

fn ramp(v: f64) -> f64 {
    v.clamp(0., 1.)
}

fn plume(out: &mut Vec<Puff>, tick: f64) {
    let heat = ramp(tick / 34.) * ramp((990. - tick) / 320.);
    if heat <= 0. {
        return;
    }
    out.push(Puff::fire(
        VENT,
        45. + 6. * (tick * 0.14).sin(),
        tick * 0.02,
        heat,
    ));
    for i in 0..28 {
        let age = (tick - f64::from(i) * 6.).rem_euclid(168.);
        if age > tick {
            continue;
        }
        let a = f64::from(i) * 2.39996;
        let spread = 7. + age * 0.44;
        let p = VENT + DVec3::new(spread * a.cos() - age * 0.17, spread * a.sin(), -age * 1.65);
        let opacity = ramp((168. - age) / 52.) * heat;
        let color = if age < 40. { 0xff_67_1c } else { 0x61_4a_51 };
        out.push(Puff::smoke(
            p,
            19. + age * 0.38,
            a + age * 0.016,
            color,
            opacity,
        ));
    }
    // A fan of ballistic incandescent ejecta, distinct from the solid bombs.
    for i in 0..35 {
        let age = (tick - f64::from(i) * 3.).rem_euclid(105.);
        if age > tick {
            continue;
        }
        let a = f64::from(i) * 2.4;
        let speed = 1.2 + 0.65 * (a * 5.).cos();
        let delta = DVec3::new(
            speed * a.cos(),
            speed * a.sin(),
            0.029 * age - 2.7 - a.sin() * 0.62,
        );
        out.push(Puff::fire(
            VENT + delta * age,
            4. + a.sin() * 1.7,
            a,
            heat * ramp((105. - age) / 30.),
        ));
    }
}

fn surge(out: &mut Vec<Puff>, tick: f64) {
    let radius = tick - SURGE as f64;
    let strength = ramp(radius / 75.) * ramp((865. - radius) / 140.);
    if strength <= 0. {
        return;
    }
    // Fan out from the vent, then wrap around the terraces on the same
    // circle as the pressure front.
    let extent = (radius * 0.037).clamp(7., 16.);
    for i in -16..=16 {
        let lane = f64::from(i);
        if lane.abs() >= extent {
            continue;
        }
        let a = lane * (34. / radius).min(0.15);
        let dir = DVec3::new(a.cos(), a.sin(), 0.);
        let at = VENT + dir * radius;
        let floor = f64::from(crate::props::city::height(at.x as i32, at.y as i32));
        let ground = (-63. + (radius - 23.).max(0.) * 1.95).min(floor);
        let phase = tick * 0.045 + lane * 2.39 + 0.8 * (lane * 3.1).cos();
        let base = at.with_z(ground - 11.) + dir * (phase.sin() * 8.);
        let alpha = strength * ramp((extent - lane.abs()) * 0.51);
        out.push(Puff::fire(
            base - dir * 4.,
            20. + phase.cos() * 6.,
            phase,
            alpha * 0.67,
        ));
        out.push(Puff::smoke(
            base,
            26. + 5. * phase.sin(),
            phase,
            0xfb_67_27,
            alpha * 0.69,
        ));
        let curl = base - dir * (19. + 8. * phase.cos()) - DVec3::Z * (25. + phase.sin() * 12.);
        out.push(Puff::smoke(
            curl,
            38. + phase.cos() * 9.,
            phase * 0.7,
            0xc3_74_51,
            alpha * 0.67,
        ));
        if i % 2 == 0 {
            let tower = base - dir * 36. - DVec3::Z * (57. + (phase * 0.61).sin() * 22.);
            out.push(Puff::smoke(
                tower,
                49. + phase.cos() * 13.,
                phase * 0.56,
                0x63_47_4b,
                alpha * 0.58,
            ));
        }
        let spark =
            base + dir * (26. + 13. * phase.cos()) - DVec3::Z * (21. + 21. * (phase * 2.).sin());
        out.push(Puff::fire(spark, 2.7, phase, alpha));
    }
}

fn trails(out: &mut Vec<Puff>, event: &Eruption) {
    for bomb in &event.bombs {
        let v = bomb.velocity;
        for i in 1..=7 {
            let time = f64::from(i) * 0.043;
            let at =
                bomb.position - v * time + DVec3::Z * 0.5 * 9.81 * crate::play::SCALE * time * time;
            let density = 1. - f64::from(i) * 0.11;
            let angle = f64::from(i) * 2.4 + event.tick as f64 * 0.05;
            if i < 4 {
                out.push(Puff::fire(at, 11., angle, density));
            } else {
                out.push(Puff::smoke(
                    at,
                    12. + f64::from(i),
                    angle,
                    0x73_4b_49,
                    density,
                ));
            }
        }
    }
}

#[derive(Default)]
struct Windfall(std::collections::HashMap<glam::IVec3, (SpriteModelId, SpriteInstanceId)>);

impl Windfall {
    fn retain(&mut self, r: &mut SceneRenderer, keep: impl Fn(glam::IVec3) -> bool) {
        self.0.retain(|&root, &mut (model, instance)| {
            if keep(root) {
                return true;
            }
            r.remove_sprite_instance(instance);
            r.remove_sprite_model(model);
            false
        });
    }

    fn draw(&mut self, r: &mut SceneRenderer, event: &Eruption) {
        self.retain(r, |root| event.trees.iter().any(|t| t.root == root));
        for tree in &event.trees {
            let root = tree.root.as_dvec3() + DVec3::new(0.5, 0.5, 0.);
            let away = (root - VENT).with_z(0.).normalize_or_zero();
            let t = tree.age as f64;
            let turn = ramp(t / 42.);
            let rot = DQuat::from_axis_angle(DVec3::NEG_Z.cross(away), 1.49 * turn.powf(1.6));
            let slide = (t - 17.).max(0.);
            let xf = pose(root + away * slide * 0.47, rot, 1.);
            let (_, instance) = *self.0.entry(tree.root).or_insert_with(|| {
                let model = r.add_sprite_model(&tree.model);
                (model, r.add_sprite_instance_posed(model, xf).unwrap())
            });
            r.set_sprite_instance_transform(instance, xf);
            r.set_sprite_instance_alpha(
                instance,
                (255. * ramp((crate::props::city::FALL_TICKS as f64 - t) / 23.)) as u8,
            );
        }
    }
}

pub(super) struct Clouds {
    trees: Windfall,
    bank: Option<slices::Bank>,
    model: SpriteModelId,
    lava: (SpriteModelId, SpriteInstanceId),
    slots: Vec<SpriteInstanceId>,
    puffs: Vec<Puff>,
    tick: Option<usize>,
}

impl Clouds {
    pub fn new(r: &mut SceneRenderer) -> Self {
        r.define_material(ASH, Material::volumetric(32).with_emissive(46));
        r.define_material(FIRE, Material::volumetric(56).with_emissive(255));
        let rock = r.add_sprite_model(&lava());
        let id = r
            .add_sprite_instance_posed(
                rock,
                pose(VENT.with_z(f64::from(LAVA_TOP + 104)), DQuat::IDENTITY, 2.),
            )
            .unwrap();
        r.set_sprite_instance_shadow_flags(
            id,
            ShadowFlags {
                casts: false,
                receives: false,
            },
        );
        r.set_sprite_instance_material(id, FIRE);
        Self {
            trees: Windfall::default(),
            bank: slices::Bank::new(r),
            lava: (rock, id),
            model: r.add_sprite_model(&billow()),
            slots: Vec::new(),
            puffs: Vec::new(),
            tick: None,
        }
    }

    pub fn draw(&mut self, r: &mut SceneRenderer, event: &Eruption) {
        if self.tick == Some(event.tick) {
            return;
        }
        self.tick = Some(event.tick);
        self.trees.draw(r, event);
        self.puffs.clear();
        let t = event.tick as f64;
        let heat = ramp(t / 80.) * ramp((990. - t) / 250.);
        r.set_sprite_instance_alpha(self.lava.1, (heat * 255.) as u8);
        plume(&mut self.puffs, t);
        if let Some(bank) = &mut self.bank {
            bank.puffs.clear();
            surge(&mut bank.puffs, t);
        } else {
            surge(&mut self.puffs, t);
        }
        trails(&mut self.puffs, event);
        for id in self.slots.drain(self.puffs.len().min(self.slots.len())..) {
            r.remove_sprite_instance(id);
        }
        for (i, p) in self.puffs.iter().enumerate() {
            let rot = DQuat::from_rotation_z(p.angle * 0.31) * DQuat::from_rotation_y(p.angle);
            let xf = pose(p.at, rot, p.radius / RADIUS);
            if i == self.slots.len() {
                let id = r.add_sprite_instance_posed(self.model, xf).unwrap();
                r.set_sprite_instance_shadow_flags(
                    id,
                    ShadowFlags {
                        casts: false,
                        receives: false,
                    },
                );
                self.slots.push(id);
            }
            let id = self.slots[i];
            r.set_sprite_instance_transform(id, xf);
            r.set_sprite_instance_tint(id, Rgb(p.color));
            r.set_sprite_instance_material(id, p.material);
            r.set_sprite_instance_alpha(id, (255. * p.alpha) as u8);
        }
    }

    pub fn draw_surge(&self, r: &mut SceneRenderer, camera: &roxlap_core::Camera) {
        if let Some(bank) = &self.bank {
            bank.draw(r, camera);
        }
    }

    pub fn clear(&mut self, r: &mut SceneRenderer) {
        if let Some(bank) = self.bank.take() {
            bank.clear(r);
        }
        self.trees.retain(r, |_| false);
        for id in self.slots.drain(..) {
            r.remove_sprite_instance(id);
        }
        r.remove_sprite_model(self.model);
        r.remove_sprite_instance(self.lava.1);
        r.remove_sprite_model(self.lava.0);
    }
}

#[test]
fn city_surge_tracks_the_damage_circle_and_clears_after_the_coast() {
    let mut clouds = Vec::new();
    surge(&mut clouds, SURGE as f64);
    assert!(clouds.is_empty());
    let radius = 500.;
    surge(&mut clouds, SURGE as f64 + radius);
    let at_square = clouds
        .iter()
        .any(|p| p.material == ASH && p.at.x.abs() < 9. && p.at.y.abs() < 1.);
    assert!(at_square);
    assert!(
        clouds
            .iter()
            .all(|p| p.alpha > 0. && p.alpha <= 1. && p.radius > 0.)
    );
    clouds.clear();
    surge(&mut clouds, super::END as f64 - 1.);
    plume(&mut clouds, super::END as f64 - 1.);
    assert!(clouds.is_empty());
    assert_eq!([0, 96, super::END].map(super::shade), [0, 24, 0]);
}

#[test]
fn city_ash_layers_keep_a_dense_core_and_clear_corners() {
    for z in -1..=1 {
        let texture = slices::section(z);
        let centre = (10 * 20 + 10) * 4;
        if z == 0 {
            assert_eq!(texture[centre + 3], 255);
        }
        assert!(texture[centre + 3] > 170);
        assert!(texture[3] == 0 && texture[79] == 0);
        assert!(
            texture
                .as_chunks::<4>()
                .0
                .iter()
                .any(|p| p[3] > 0 && p[3] < 255)
        );
    }
}
