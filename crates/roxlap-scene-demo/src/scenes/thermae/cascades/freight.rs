//! Cargo and timbers keep their sprite instances as the wave passes.
use super::{
    cargo::{CRATES, Cargo},
    hall::{GOLD, IRON},
    parts::{model, pose},
    store,
};
use roxlap_render::{SceneRenderer, SpriteInstanceId, SpriteModelId};
use roxlap_scene::GridTransform;

pub struct Freight {
    wooden: SpriteModelId,
    board: SpriteModelId,
    bar: SpriteModelId,
    braces: Option<[SpriteInstanceId; 2]>,
    instances: Vec<SpriteInstanceId>,
}

fn wood(x: i32, y: i32, z: i32) -> u32 {
    let mut a = [x.abs(), y.abs(), z.abs()];
    a.sort_unstable();
    match a {
        [5, 5, 5] => GOLD,
        [_, 5, 5] => IRON,
        [_, 4, 5] => 0xff_b6_4a,
        [u, v, 5] if u == v => 0xff_dd_91,
        _ if (x + y + z).rem_euclid(5) == 0 => 0x0093_4016,
        _ => 0xcd_65_22,
    }
}
impl Freight {
    pub fn new(r: &mut SceneRenderer) -> Self {
        Self {
            wooden: r.add_sprite_model(&model([11; 3], |x, y, z| Some(wood(x, y, z)))),
            board: r.add_sprite_model(&model([4, 18, 18], |_, y, h| {
                Some(store::timber(y + 9, h + 8))
            })),
            bar: r.add_sprite_model(&model([4, 46, 5], |_, y, h| {
                Some(match y.abs() {
                    0..=2 | 17..=20 => GOLD,
                    _ if h.abs() == 2 => IRON,
                    _ => 0x22_b9_ac,
                })
            })),
            braces: None,
            instances: vec![],
        }
    }
    // The latch is a valve lock. Adding a bar does not replace terrain
    // under moving cargo or displace any water near the door.
    pub fn set_braces(&mut self, r: &mut SceneRenderer, enabled: bool) {
        if let Some(old) = self.braces.take() {
            for id in old {
                r.remove_sprite_instance(id);
            }
        }
        if enabled {
            self.braces = Some([19., 41.].map(|h| {
                let p = pose(
                    (store::X + 4) as f32,
                    (store::Y + store::PANEL) as f32,
                    h,
                    0.,
                );
                r.add_sprite_instance_posed(self.bar, p).unwrap()
            }));
        }
    }

    pub fn draw(&mut self, cargo: &Cargo, r: &mut SceneRenderer) {
        for (i, s) in cargo.states().enumerate() {
            let pose = GridTransform {
                origin: s.position,
                rotation: s.rotation,
                voxel_world_size: 1.,
            }
            .into();
            if i == self.instances.len() {
                let model = if i < CRATES { self.wooden } else { self.board };
                self.instances
                    .push(r.add_sprite_instance_posed(model, pose).unwrap());
            } else {
                r.set_sprite_instance_transform(self.instances[i], pose);
            }
        }
    }
}
