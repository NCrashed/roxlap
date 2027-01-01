use super::{
    super::hall::{FLOOR, paint},
    wadi::{H, W},
};
use glam::{DVec3, IVec3};
use roxlap_fluids::{flow::FULL, granular::Bank};
use roxlap_scene::{ColumnSpan, GridId, GridTransform, Scene, VoxColor};

pub const SIZE: i32 = 4;
pub const X: i32 = -(W as i32 * SIZE) / 2;
pub const Y: i32 = -120;
const BASE: i32 = 128;

pub fn address(p: DVec3) -> Option<[usize; 2]> {
    let cell = |v: f64, origin: i32| ((v.floor() as i32 - origin).div_euclid(SIZE)) as usize;
    let (x, y) = (cell(p.x, X), cell(p.y, Y));
    (x < W && y < H).then_some([x, y])
}
pub fn height(q: u32) -> f32 {
    q as f32 * (SIZE as f32 / FULL as f32)
}

#[derive(Default, PartialEq, Eq, Clone, Copy)]
struct Top {
    h: i32,
    wet: usize,
}

fn colour(x: i32, y: i32, h: i32, wet: usize) -> VoxColor {
    let n = (x * 37 + y * 97 + (x * y * 7).rem_euclid(19)).rem_euclid(37);
    let wave = (y + h * 3 + ((x as f32 * 0.17).cos() * 3.) as i32).rem_euclid(19);
    let palette = [
        [0xe8_99_49, 0xf4_b2_5b, 0xff_c9_6c],
        [0xc1_6e_37, 0xd4_8a_45, 0xe1_9f_51],
        [0x9b_54_31, 0xb7_6a_3a, 0xc0_78_45],
        [0x0077_4332, 0x93_56_36, 0xa9_67_43],
    ];
    let i = match (n, wave) {
        (0, _) | (_, 0..=1) => 0,
        (1, _) | (_, 2) => 2,
        _ => 1,
    };
    paint(palette[wet][i])
}

pub struct Ground {
    pub id: GridId,
    old: Vec<Top>,
}
impl Ground {
    pub fn new(scene: &mut Scene) -> Self {
        let id = scene.add_grid(GridTransform::at_scale(
            DVec3::new(X as f64, Y as f64, (FLOOR - BASE) as f64),
            1.,
        ));
        let chunks = |n: usize| (n as u32 * SIZE as u32).div_ceil(roxlap_scene::CHUNK_SIZE_XY);
        scene.grid_mut(id).unwrap().gpu_residency_hint = Some(([0; 3], [chunks(W), chunks(H), 1]));
        Self {
            id,
            old: vec![Top::default(); W * H],
        }
    }
    pub fn sync(&mut self, scene: &mut Scene, cells: &[Bank]) {
        let mut cuts = Vec::new();
        let mut fill = Vec::new();
        for (i, (b, old)) in cells.iter().zip(&mut self.old).enumerate() {
            let h = height(b.surface().floor());
            // Hysteresis keeps a settling face on one shadow voxel.
            let now = Top {
                h: if (h - old.h as f32).abs() > 0.64 {
                    h.round() as i32
                } else {
                    old.h
                },
                wet: (b.saturation()
                    * (3.5 - height(b.surface().floor().saturating_sub(b.table())) * 0.8).max(0.))
                    as usize,
            };
            if now != *old {
                reshape(i, *old, now, &mut cuts, &mut fill);
                *old = now;
            }
        }
        let g = scene.grid_mut(self.id).unwrap();
        g.carve_cells_with_colfunc(&cuts, |p| colour(p.x, p.y, BASE - p.z, 1));
        g.set_columns(&fill);
    }
}
// Low reeds live on the waterline. Rebuild them with their supporting
// voxel so digging under a tuft never leaves foliage hanging in space.
fn reeds(x: i32, y: i32, h: i32) -> i32 {
    if y < 192 || !(24..=28).contains(&h) {
        return 0;
    }
    let patch = (x / 7 * 43 + y / 5 * 53 + (x / 7) * (y / 5)).rem_euclid(11);
    if patch > 2 {
        return 0;
    }
    (x * 37 + y * 83 + x * y * 7)
        .rem_euclid(9)
        .saturating_sub(2)
        .max(0)
}

fn reshape(i: usize, old: Top, now: Top, cuts: &mut Vec<IVec3>, fill: &mut Vec<ColumnSpan>) {
    let ox = (i % W) as i32 * SIZE;
    let oy = (i / W) as i32 * SIZE;
    let keep = (now.h - 1).min(old.h);
    for y in oy..oy + SIZE {
        for x in ox..ox + SIZE {
            for z in BASE - old.h - reeds(x, y, old.h)..BASE - keep {
                cuts.push(IVec3::new(x, y, z));
            }
            let blade = reeds(x, y, now.h);
            if blade > 0 {
                let colour = [0x4c_80_3e, 0x93_aa_39, 0xec_c3_4d, 0x27_65_40]
                    [(x + y * 11).rem_euclid(4) as usize];
                fill.push(ColumnSpan {
                    x,
                    y,
                    z0: BASE - now.h - blade,
                    z1: BASE - now.h - 1,
                    color: paint(colour),
                });
            }
            fill.push(ColumnSpan {
                x,
                y,
                z0: BASE - now.h,
                z1: BASE - keep - 1,
                color: colour(x, y, now.h, now.wet),
            });
        }
    }
}
