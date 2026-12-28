//! Pose the same small KV6 meshes on every frame. All colours are baked
//! into the shared meshes, including sashes, bronze edging and sandals.
use super::Pose;
use crate::{architecture::paint, props::pose};
use glam::{DMat3, DQuat, DVec3, Vec3};
use roxlap_render::{Kv6, SceneRenderer, SpriteInstanceId, SpriteModelId};
use std::collections::HashMap;

const GOLD: u32 = 0xff_c2_42;
const BRONZE: u32 = 0xb3_65_27;
const LEATHER: u32 = 0x63_32_1e;
const LINEN: u32 = 0xff_eb_ae;
const CLOTH: [u32; 8] = [
    0xa6_28_25, 0x1e_80_77, 0x27_52_9d, 0xe2_74_21, 0x84_37_6c, 0x46_69_45, 0xc0_26_19, 0x1c_57_a4,
];

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Part {
    Head,
    Chest,
    Sleeve,
    Arm,
    Thigh,
    Shin,
    Shield,
    Sword,
}

fn outfit(i: usize) -> usize {
    match i {
        12 => 6,
        13 => 7,
        _ => (i * 5 + i / 3) % 6,
    }
}

mod portrait;

// Four cells per world voxel. Carve once per outfit, then move the same
// rigid pieces on the animated skeleton and the falling one.
const STEP: f32 = 0.25;

fn carve(dims: [u32; 3], sculpt: impl Fn(Vec3) -> Option<u32>) -> Kv6 {
    let [x, y, z] = dims;
    let centre = (glam::UVec3::from_array(dims).as_vec3() - Vec3::ONE) * 0.5;
    Kv6::from_fn_shaded(x, y, z, |i, j, k| {
        let p = (glam::uvec3(i, j, k).as_vec3() - centre) * STEP;
        let rgb = sculpt(p)?;
        let shade = (0.91 + 0.032 * p.x - 0.016 * p.z - 0.012 * p.y.abs()).clamp(0.7, 1.);
        let channel = |shift: u32| (((rgb >> shift & 255) as f32 * shade) as u32) << shift;
        Some(paint(channel(16) | channel(8) | channel(0)))
    })
}

fn mesh(part: Part, k: usize) -> Kv6 {
    let cloth = CLOTH[k];
    let skin = [0xcb_83_5b, 0xf2_b4_78, 0xa2_5a_37, 0xe7_a4_6f][k % 4];
    let fighter = k >= 6;
    match part {
        Part::Chest => chest(cloth, skin, fighter),
        Part::Head => portrait::head(k, skin),
        Part::Shield => shield(cloth),
        Part::Sword => sword(),
        Part::Sleeve => sleeve(cloth, skin, fighter),
        Part::Arm => forearm(skin),
        Part::Thigh => thigh(cloth, skin),
        Part::Shin => shin(skin, fighter),
    }
}

fn sleeve(cloth: u32, skin: u32, fighter: bool) -> Kv6 {
    carve([16, 16, 32], |p| {
        let radius = p.x.hypot(p.y);
        let edge = (p.z.abs() - 2.).max(0.);
        if radius.hypot(edge) > 1.36 - 0.103 * p.z {
            return None;
        }
        Some(match p.z {
            ..-0.18 if fighter => BRONZE,
            ..-0.18 => cloth,
            ..0.31 => GOLD,
            _ => skin,
        })
    })
}

fn forearm(skin: u32) -> Kv6 {
    carve([12, 12, 30], |p| {
        let arm = p.x.hypot(p.y).hypot((p.z.abs() - 2.).max(0.));
        let fist = p.x.hypot(p.y * 1.24).hypot(p.z - 2.45);
        if arm > 1.04 - 0.09 * p.z && fist > 1.13 {
            return None;
        }
        Some(match p.z {
            0.1..0.42 | 1.17..1.46 => GOLD,
            0.42..1.17 => LEATHER,
            _ => skin,
        })
    })
}

fn thigh(cloth: u32, skin: u32) -> Kv6 {
    carve([16, 16, 36], |p| {
        let r = p.x.hypot(p.y).hypot((p.z.abs() - 2.6).max(0.));
        (r < 1.53 - 0.105 * p.z).then_some(match p.z {
            ..0.25 => cloth,
            ..0.7 => GOLD,
            _ => skin,
        })
    })
}

fn drape(p: Vec3, cloth: u32, fighter: bool) -> u32 {
    let sash = p.y + (p.z + 1.7) * 0.77;
    let neck = p.z + 4.9 - 0.58 * p.x;
    match p.z {
        5.12.. => GOLD,
        2. ..3.18 => LEATHER,
        _ if neck.abs() < 0.33 => GOLD,
        _ if sash.abs() < 0.73 => LINEN,
        _ if sash.abs() < 1.05 => GOLD,
        _ if fighter && p.z <= 2. => BRONZE,
        _ => cloth,
    }
}

fn chest(cloth: u32, skin: u32, fighter: bool) -> Kv6 {
    carve([24, 40, 52], |p| {
        if p.z < -4.1 && p.x.hypot(p.y) < 1.35 {
            return Some(skin);
        }
        let skirt = (p.z - 2.6).max(0.);
        let fold = (12. * p.y.atan2(p.x) + 0.22 * p.z).cos();
        let width = 3.45 - 0.132 * p.z + skirt * (0.45 + 0.09 * fold);
        let round = (-p.z - 4.06).max(0.) / 1.75;
        let oval = (p.x / (1.9 + width * 0.14)).hypot(p.y / width);
        (oval.hypot(round) < 1. && p.z < 5.65 + 0.21 * fold).then(|| drape(p, cloth, fighter))
    })
}

fn sandal(x: f32, z: f32, skin: u32) -> u32 {
    if x.abs() < 0.6 || (x - 1.87).abs() < 0.35 || z > 3.35 {
        LEATHER
    } else {
        skin
    }
}

fn shin(skin: u32, fighter: bool) -> Kv6 {
    let mut m = carve([21, 12, 33], |p| {
        let x = p.x + 1.;
        let sole = ((x - 1.) / 2.33).hypot(p.y / 1.21);
        if sole < 1. && p.z > 2.35 {
            return Some(sandal(x, p.z, skin));
        }
        let width = 1.07 - 0.09 * p.z;
        if x.hypot(p.y).hypot((-p.z - 2.6).max(0.)) > width {
            return None;
        }
        Some(match p.z {
            1.52.. => LEATHER,
            -2.91..-2.53 if fighter => GOLD,
            _ if fighter => BRONZE,
            _ => skin,
        })
    });
    m.xpiv -= 4.;
    m
}

fn shield(dye: u32) -> Kv6 {
    carve([13, 44, 52], |p| {
        let r = p.y.hypot(p.z * 0.86);
        let relief = p.x + r * r * 0.044;
        if p.length() < 1.5 {
            return Some(GOLD);
        }
        if r > 5.45 || relief.abs() > 0.5 {
            return None;
        }
        let star = (p.y.atan2(p.z) * 8.).cos();
        Some(match r {
            4.86.. => GOLD,
            4.52.. => LEATHER,
            _ if r < 2.82 + 1.52 * star => LINEN,
            _ => dye,
        })
    })
}

fn sword() -> Kv6 {
    let mut m = carve([6, 22, 72], |p| {
        let y = p.y.abs();
        let colour = match p.z {
            ..5. if y < ((p.z + 9.) * 0.31).min(1.05) && p.x.abs() < 0.3 => {
                if y < 0.41 {
                    0x99_b2_c0
                } else {
                    0xf6_ff_ff
                }
            }
            5. ..5.86 if p.x.abs() < 0.55 => GOLD,
            5.86..8. if p.x.hypot(y) < 0.49 => LEATHER,
            8. .. if p.x.hypot(y) < 0.69 => GOLD,
            _ => return None,
        };
        Some(colour)
    });
    m.zpiv += 28.;
    m
}

#[derive(Default)]
pub(crate) struct Costumes {
    models: HashMap<(usize, Part), SpriteModelId>,
    instances: Vec<SpriteInstanceId>,
}

impl Costumes {
    pub fn draw(&mut self, old: &[Pose], current: &[Pose], alpha: f64, r: &mut SceneRenderer) {
        let mut next = 0;
        for (i, p) in current.iter().enumerate() {
            let prev = old.get(i).unwrap_or(p);
            let joints = std::array::from_fn(|j| prev.0[j].lerp(p.0[j], alpha));
            let k = outfit(i);
            dress(&joints, k >= 6, |part, at, orientation| {
                let xf = pose(at, orientation, f64::from(STEP));
                if let Some(&id) = self.instances.get(next) {
                    r.set_sprite_instance_transform(id, xf);
                } else {
                    let model = *self
                        .models
                        .entry((k, part))
                        .or_insert_with(|| r.add_sprite_model(&mesh(part, k)));
                    self.instances
                        .push(r.add_sprite_instance_posed(model, xf).unwrap());
                }
                next += 1;
            });
        }
        for id in self.instances.drain(next..) {
            r.remove_sprite_instance(id);
        }
    }
}

fn dress(j: &[DVec3; 15], fighter: bool, mut draw: impl FnMut(Part, DVec3, DQuat)) {
    use Part::{Arm, Chest, Head, Shield, Shin, Sleeve, Sword, Thigh};
    let down = (j[0] - j[1]).normalize_or(DVec3::Z);
    let forward = (j[6] - j[3]).cross(down).normalize_or(DVec3::X);
    let rot = DQuat::from_mat3(&DMat3::from_cols(forward, down.cross(forward), down));
    draw(Chest, j[1] + down * 4.45, rot);
    draw(Head, j[2], rot);
    for (a, part) in [
        (3, Sleeve),
        (4, Arm),
        (6, Sleeve),
        (7, Arm),
        (9, Thigh),
        (10, Shin),
        (12, Thigh),
        (13, Shin),
    ] {
        let dir = (j[a + 1] - j[a]).normalize_or(down);
        let q = DQuat::from_rotation_arc(down, dir) * rot;
        draw(part, (j[a] + j[a + 1]) * 0.5, q);
    }
    if fighter {
        draw(Shield, j[5] + forward * 1.35, rot);
        let arm = j[8] - j[6];
        let thrust = (arm.dot(forward) - 1.) * 0.154;
        let lowered = ((arm.dot(down) - 3.) / 5.).clamp(0., 1.);
        let angle = thrust + (2.31 - thrust) * lowered;
        draw(Sword, j[8], rot * DQuat::from_rotation_y(-angle));
    }
}

#[cfg(test)]
mod tests {
    use super::super::{N, motion};
    use super::*;
    #[test]
    fn cheeks_and_helmet_taper_above_and_below_the_eyes() {
        for k in 0..8 {
            let face = mesh(Part::Head, k);
            // The profile narrows from the temples to the chin and crown.
            let mut widths = vec![0; face.zsiz as usize];
            for v in &face.voxels {
                widths[v.z as usize] += 1;
            }
            let widest = *widths.iter().max().unwrap();
            assert!(widths.last().unwrap() * 2 < widest);
            assert!(widths[0] * 2 < widest);
            // Only a helmet crest rises more than five units above the eyes.
            let crest = face
                .voxels
                .iter()
                .any(|v| f32::from(v.z) < face.zpiv - 5. / STEP);
            assert_eq!(crest, k >= 6);
            assert!(face.voxels.iter().any(|v| v.dir != 255));
        }
    }

    #[test]
    fn standing_down_points_the_blade_at_the_sand() {
        for i in [12, 13] {
            let joints = motion::stand_down(i, 150, 40).pose();
            let mut blade = None;
            dress(&joints.0, true, |part, _, rotation| {
                if matches!(part, Part::Sword) {
                    blade = Some(rotation * DVec3::NEG_Z);
                }
            });
            assert!(blade.unwrap().z > 0.4);
        }
    }

    #[test]
    fn everyone_has_visible_limbs_but_only_the_two_fighters_carry_weapons() {
        let mut weapons = 0;
        for i in 0..N {
            let k = outfit(i);
            let joints = motion::actor(i, 36, false).pose();
            let mut pieces = 0;
            dress(&joints.0, k >= 6, |part, at, orientation| {
                assert!(at.is_finite() && orientation.is_normalized());
                assert!(!mesh(part, k).voxels.is_empty());
                if matches!(part, Part::Sword | Part::Shield) {
                    assert!((12..14).contains(&i));
                    weapons += 1;
                }
                pieces += 1;
            });
            assert!(pieces >= 10);
        }
        assert_eq!(weapons, 4);
    }
}
