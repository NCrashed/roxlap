//! A visual current meter. Its blades coast after the stream dries up.
use super::{
    basin::Basin,
    hall::{BRASS, FLOOR, GOLD, IRON},
    parts::model,
    valley::SIZE,
};
use roxlap_fluids::flow::FluidWorld;
use roxlap_render::{DynSpriteTransform as Pose, SceneRenderer, SpriteInstanceId};

pub struct Wheel {
    id: SpriteInstanceId,
    x: i32,
    angle: f32,
    speed: f32,
}

fn paddle(x: i32, y: i32, z: i32) -> Option<u32> {
    let radius = x * x + z * z;
    let spoke = x.abs().min(z.abs()).min((x.abs() - z.abs()).abs());
    let blade = ((x as f32).atan2(z as f32) * 8.).sin().abs() < 0.45;
    match radius {
        0..=9 => Some(if y.abs() == 5 { GOLD } else { IRON }),
        10..=120 if spoke <= 1 && y.abs() == 3 => Some(0x89_3d_1d),
        121..=170 if y.abs() == 3 => Some(BRASS),
        144..=225 if blade && y.abs() <= 4 => Some(0xac_4d_22),
        _ => None,
    }
}

impl Wheel {
    pub fn pair(r: &mut SceneRenderer) -> [Self; 2] {
        let rotor = r.add_sprite_model(&model([31, 11, 31], paddle));
        [-10, 10].map(|x| Self {
            id: r.add_sprite_instance_posed(rotor, Pose::default()).unwrap(),
            x,
            angle: 0.,
            speed: 0.,
        })
    }
    pub fn step(&mut self, basin: &Basin) {
        let current = basin.current(self.x, 0);
        let target = (current * 6.).sqrt().min(1.) * 3.1;
        self.speed += (target - self.speed) * 0.065;
        self.angle = (self.angle - self.speed * FluidWorld::STEP as f32) % std::f32::consts::TAU;
    }
    pub fn draw(&self, r: &mut SceneRenderer) {
        let (s, c) = self.angle.sin_cos();
        r.set_sprite_instance_transform(
            self.id,
            Pose {
                pos: [(self.x * SIZE) as f32, 16., (FLOOR - 41) as f32],
                right: [0., c, s],
                up: [-1., 0., 0.],
                forward: [0., -s, c],
            },
        );
    }
}
