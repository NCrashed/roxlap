use super::{
    super::{
        hall::{BRASS, GOLD, IRON},
        parts::{model, pose, spawn},
    },
    art,
    bin::*,
    yard::{JADE, RED},
};
use roxlap_render::{Kv6, SceneRenderer, SpriteInstanceId as Part, SpriteModelId};

// Opaque models bypass alpha blending. Hide them by detaching the
// instance, preserving the model and any cuts made during the cutaway.
struct Toggle {
    model: SpriteModelId,
    part: Option<Part>,
    pose: roxlap_render::DynSpriteTransform,
}
impl Toggle {
    fn new(r: &mut SceneRenderer, kv: &Kv6, pose: roxlap_render::DynSpriteTransform) -> Self {
        Self {
            model: r.add_sprite_model(kv),
            part: None,
            pose,
        }
    }
    fn show(&mut self, r: &mut SceneRenderer, visible: bool) {
        match (self.part, visible) {
            (None, true) => self.part = r.add_sprite_instance_posed(self.model, self.pose),
            (Some(id), false) => {
                r.remove_sprite_instance(id);
                self.part = None;
            }
            _ => {}
        }
    }
}

fn add(r: &mut SceneRenderer, kv: &Kv6, x: f32, y: f32, h: f32) -> SpriteModelId {
    let model = r.add_sprite_model(kv);
    r.add_sprite_instance_posed(model, pose(x, y, h, 0.))
        .unwrap();
    model
}

pub struct Display {
    x: f32,
    contents: SpriteModelId,
    wall: Toggle,
    wagon: SpriteModelId,
    shutter: Part,
    needle: Part,
    selected: Toggle,
    revision: u32,
    face: u32,
    tip: i32,
}

impl Display {
    pub fn new(r: &mut SceneRenderer, x: f32, b: &Bin) -> Self {
        let contents = add(r, &art::contents(b), x, (END + BACK) as f32, -TOP as f32);
        let wall = Toggle::new(r, &art::facade(b), pose(x, 14., 60., 0.));
        let wagon = add(r, &art::tray(0), x, 0., 19.);
        for side in [-19., 19.] {
            for y in [-7., 7.] {
                spawn(r, &art::wheel(), pose(x + side, y, 6., 0.));
            }
        }
        let shutter = spawn(
            r,
            &model([30, 7, 2], |u, _, _| {
                Some(if u % 5 == 0 { BRASS } else { IRON })
            }),
            pose(x + 10., 0., 39., 0.),
        );
        let selected = Toggle::new(
            r,
            &model([11, 3, 7], |u, _, h| (u.abs() - h <= 2).then_some(GOLD)),
            pose(x, 18., 105., 0.),
        );
        spawn(r, &art::dial(), pose(x - 24., 19., 24., 0.));
        let needle = spawn(
            r,
            &model([15, 1, 3], |u, _, h| {
                (u >= 0 && h == 0).then_some(if u <= 1 { JADE } else { RED })
            }),
            pose(x - 24., 21., 24., 0.),
        );
        Self {
            x,
            contents,
            wall,
            wagon,
            shutter,
            needle,
            selected,
            revision: 0,
            face: 0,
            tip: 0,
        }
    }

    pub fn sync(&mut self, r: &mut SceneRenderer, b: &Bin, selected: bool, open: bool) {
        if self.revision != b.revision {
            self.revision = b.revision;
            r.refresh_sprite_model(self.contents, &art::contents(b));
        }
        if self.face != b.face {
            self.face = b.face;
            r.refresh_sprite_model(self.wall.model, &art::facade(b));
        }
        if self.tip != b.tip {
            self.tip = b.tip;
            r.refresh_sprite_model(self.wagon, &art::tray(b.tip));
        }
        self.wall.show(r, !open);
        self.selected.show(r, selected);
        r.set_sprite_instance_transform(
            self.shutter,
            pose(self.x + 10. + 2. * b.gate as f32, 0., 39., 0.),
        );
        let angle = std::f32::consts::PI * (1. - (b.kg(b.read.cart) / 4000.).min(1.) as f32);
        r.set_sprite_instance_transform(self.needle, pose(self.x - 24., 21., 24., angle));
    }
}
