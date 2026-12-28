//! A sheet of painted water intersects both islands at one elevation.
//! All tiles use the same world coordinates. The last strokes dissolve into
//! the lower half of the sky before the outside edge of the sheet.
use super::{coast::grain, country, eruption};
use crate::{architecture::paint, props::pose, view::mix};
use glam::{DQuat, DVec3};
use roxlap_render::{Kv6, Material, Rgb, SceneRenderer, ShadowFlags, SpriteInstanceId};

const WATER: u8 = 5;
const LEVEL: i32 = 206;
const SIDE: i32 = 192;
const CELL: i32 = 2;
const WIDTH: i32 = SIDE * CELL;
const OFFSET: i32 = -128;
const REACH: i32 = WIDTH * 3;
const SWELL: i32 = 2 * REACH / SIDE;
const FAR: [f64; 3] = [25., 108., 174.];

pub(super) fn horizon(v: f64) -> [f64; 3] {
    mix(FAR, [111., 183., 208.], (1. + v * 28.).max(0.).powi(2))
}

fn rgb(colour: [f64; 3]) -> u32 {
    let [r, g, b] = colour.map(|c| c as u8);
    u32::from_be_bytes([0, r, g, b])
}

fn offshore(x: i32, y: i32) -> f64 {
    let land = 1 - country::bank(x, y);
    let dx = x - eruption::VENT.x as i32;
    let r = f64::from(dx).hypot(f64::from(y));
    let cone = if r < 245. {
        let (z, _) = eruption::slope_at(dx, y);
        (f64::from(z - LEVEL) * 0.72).max(r - 202.)
    } else {
        r - 185.
    };
    f64::from(land).min(cone)
}

fn surf(sea: [f64; 3], distance: f64, curl: f64, noise: f64) -> [f64; 3] {
    // If an edit exposes a submerged tile, only the coastline carries foam.
    let distance = distance.abs();
    let d = distance + curl * 2.4;
    let shallow = mix(sea, [35., 219., 204.], (74. - d + 8. * curl) / 81.);
    let lace = (1. - (d - 9.).abs() / 2.8) * (noise + 0.2);
    let foam = ((5. - distance) * 0.28 + noise * 0.27).max(lace);
    mix(shallow, [211., 255., 235.], foam)
}

// Both resolutions sample the same swell in the transition band. Fade
// the last long waves into the horizon before the outer tiles end.
fn swell(x: i32, y: i32) -> [f64; 3] {
    let (a, b) = ((x - OFFSET).div_euclid(SWELL), y.div_euclid(SWELL));
    let (u, v) = (f64::from(a), f64::from(b));
    let curl = (v * 0.29 - u * 0.13).cos() + (u * 0.48 + v * 0.15).sin();
    let fold = (u * 1.33 + v * 0.39 + 1.26 * curl).cos();
    let bank = (u * 0.23 + v * 0.17).sin() + (v * 0.27 - u * 0.13).cos();
    let light = f64::from(grain(a, b.div_euclid(2))) / 255.;
    let c = mix(
        [8., 85., 156.],
        [27., 164., 212.],
        0.39 + 0.115 * fold + 0.069 * bank + 0.19 * light,
    );
    let wave = mix(c, [161., 224., 245.], (light + 0.18 * fold - 1.04) * 2.4);
    let distance = u.hypot(v) * f64::from(SWELL);
    mix(wave, FAR, (distance - 1360.) / 2020.)
}

fn pigment(x: i32, y: i32) -> u32 {
    let edge = f64::from((x - OFFSET).abs().max(y.abs()));
    if edge > 1100. {
        return rgb(swell(x, y));
    }
    let (u, v) = (f64::from(x), f64::from(y));
    let bend = (v * 0.049 + u * 0.021).sin() + 0.54 * (v * 0.14).cos();
    let fold = (u * 0.153 + v * 0.054 + bend).cos() + 0.51 * (v * 0.079 - u * 0.12).sin();
    let bank = (u * 0.023 + v * 0.017).sin() + (v * 0.009 + bend * 0.25).cos();
    let noise = f64::from(grain(x, y.div_euclid(9))) / 255.;
    let sea = mix(
        [5., 83., 164.],
        [8., 187., 212.],
        0.48 + 0.11 * bank + 0.14 * fold + 0.16 * noise,
    );
    let light = ((fold + noise * 0.84) - 1.94).max(0.) * 1.22;
    let flecks = ((noise - 0.981) * 20.).max(light);
    let water = mix(sea, [177., 245., 244.], flecks);
    let water = surf(water, offshore(x, y), bend, noise);
    let weight = (edge - 690.) / 410.;
    if weight > 0. {
        return rgb(mix(water, swell(x, y), weight));
    }
    rgb(water)
}

#[derive(Clone, Copy)]
struct Tile {
    x: i32,
    y: i32,
    cell: i32,
}

fn tiles() -> impl Iterator<Item = Tile> {
    let near = (-3..3).flat_map(|i| {
        (-3..3).map(move |j| Tile {
            x: i * WIDTH + OFFSET,
            y: j * WIDTH,
            cell: CELL,
        })
    });
    let far = (-1..=1).flat_map(|i| {
        (-1..=1)
            .filter(move |&j| (i, j) != (0, 0))
            .map(move |j| Tile {
                x: (2 * i - 1) * REACH + OFFSET,
                y: (2 * j - 1) * REACH,
                cell: SWELL,
            })
    });
    near.chain(far)
}

impl Tile {
    fn model(self) -> Kv6 {
        Kv6::from_fn(SIDE as u32, SIDE as u32, 1, |x, y, _| {
            let at = |origin: i32, i: u32| origin + i as i32 * self.cell + self.cell / 2;
            Some(paint(pigment(at(self.x, x), at(self.y, y))))
        })
    }

    fn register(self, r: &mut SceneRenderer) -> SpriteInstanceId {
        let centre = |n| f64::from(n + self.cell * SIDE / 2);
        let at = DVec3::new(centre(self.x), centre(self.y), f64::from(LEVEL) + 0.5);
        let mut xf = pose(at, DQuat::IDENTITY, f64::from(self.cell));
        xf.forward[2] = 1.;
        let model = r.add_sprite_model(&self.model());
        let id = r.add_sprite_instance_posed(model, xf).unwrap();
        r.set_sprite_instance_shadow_flags(
            id,
            ShadowFlags {
                casts: false,
                receives: false,
            },
        );
        r.set_sprite_instance_material(id, WATER);
        id
    }
}

fn boat() -> Kv6 {
    Kv6::from_fn_shaded(13, 45, 37, |x, y, z| {
        let beam = x.abs_diff(6);
        let bow = y.abs_diff(22);
        let rise = 36 - z;
        let colour = match rise {
            0..=5 if beam * 4 + bow <= 25 + rise => 0x92_48_2e,
            _ if beam <= 1 && y == 22 => 0x7d_4e_2b,
            8..=34 if beam == 0 && bow * 3 + rise * 2 <= 70 => {
                if y < 22 {
                    0xff_f2_cc
                } else {
                    0xf6_b1_55
                }
            }
            _ => return None,
        };
        Some(paint(colour))
    })
}

pub(crate) struct Sea(Vec<SpriteInstanceId>);

impl Sea {
    pub fn new(r: &mut SceneRenderer) -> Self {
        r.define_material(WATER, Material::glow(1));
        let sea = Self(tiles().map(|t| t.register(r)).collect());
        let ship = r.add_sprite_model(&boat());
        for (x, y, angle, size) in [
            (633., -269., 0.22, 1.35),
            (826., 302., -0.1, 1.),
            (710., 384., -0.34, 0.82),
            (138., -747., 1.16, 1.54),
            (-119., 796., 1.85, 1.2),
            (-855., 214., 0.12, 1.12),
        ] {
            let at = DVec3::new(x, y, f64::from(LEVEL) - 17. * size);
            r.add_sprite_instance_posed(ship, pose(at, DQuat::from_rotation_z(angle), size))
                .unwrap();
        }
        sea
    }

    pub fn tint(&self, r: &mut SceneRenderer, heat: f64) {
        let tint = Rgb(rgb(mix([255.; 3], [255., 87., 112.], heat)));
        for &id in &self.0 {
            r.set_sprite_instance_tint(id, tint);
        }
    }
}

#[test]
fn city_surf_marks_both_islands_and_dissolves_before_the_last_tile() {
    for (x, y) in [(0, 0), (-500, 0)] {
        assert!(offshore(x, y) < 0.);
        assert!(pigment(x, y) >> 16 < 120);
        let first = (x..=880).find(|&x| offshore(x, y) >= 0.).unwrap();
        let foam = pigment(first, y);
        assert!(foam >> 16 > 75 && (foam >> 8 & 255) > 180);
        assert!(offshore(first + 12, y) > 5.);
    }
    // Equal total area alone could hide a missing tile and an overlap.
    let mut filled = std::collections::HashSet::new();
    for tile in tiles() {
        let m = tile.model();
        let Tile { x, y, cell } = tile;
        let lo = cell / 2;
        let hi = cell * SIDE - lo;
        let n = cell * SIDE / WIDTH;
        for i in 0..n {
            for j in 0..n {
                let x = (tile.x - OFFSET) / WIDTH + i;
                let y = tile.y / WIDTH + j;
                assert!((-9..9).contains(&x) && (-9..9).contains(&y));
                assert!(filled.insert((x, y)), "two tiles cover ({x}, {y})");
            }
        }
        assert_eq!(m.voxels.len(), (SIDE * SIDE) as usize);
        assert_eq!(m.voxels[0].col, paint(pigment(x + lo, y + lo)).0);
        assert_eq!(
            m.voxels.last().unwrap().col,
            paint(pigment(x + hi, y + hi)).0
        );
    }
    assert_eq!(filled.len(), 18 * 18);
    assert_ne!(pigment(1023, 354), rgb(horizon(-0.2)));
    assert_eq!(pigment(OFFSET + 3 * REACH - 1, 354), rgb(horizon(-0.2)));
    assert_eq!(pigment(-713, -3 * REACH + 1), rgb(horizon(-0.2)));
    let sail = boat();
    assert!(sail.voxels.iter().any(|v| v.z == 36));
    assert!(sail.voxels.iter().any(|v| v.z < 4));
}
