use super::{
    super::{
        desert::*,
        hall::{FLOOR, block, paint},
    },
    house::*,
    plot::*,
};
use glam::IVec3;
use roxlap_scene::{GridId, GridTransform, Scene, SpanOp};

pub fn build(plan: Shell) -> (Scene, GridId) {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    block(g, [-480, -449, -10], [479, 441, -1], 0x00ea_ab64);
    g.set_rect_with_colfunc(
        IVec3::new(-168, -144, FLOOR),
        IVec3::new(167, 223, FLOOR + 1),
        SpanOp::Insert,
        |x, y, _| paint(paving(x, y)),
    );
    horizon(g);
    outskirts(g);
    passage(g, -110, -181);
    passage(g, 97, -181);
    for (y, rise) in stairs() {
        let h = rise * PITCH;
        block(g, [56, 4 * y, 1], [83, 4 * y + 3, h - 1], 0xca_75_43);
        block(g, [56, 4 * y, h], [83, 4 * y + 3, h], WHITE);
    }
    stamp(g, plan);
    for (x, y) in PALMS {
        palm(g, x * 4 + 2, y * 4 + 2, x + 2 * y);
    }
    for (x, y) in [
        (-164, -140),
        (142, -110),
        (180, 140),
        (-211, 111),
        (-110, -239),
    ] {
        palm(g, x, y, x);
    }
    (scene, id)
}
