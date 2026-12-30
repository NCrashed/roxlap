//! Bounded cosmetic spray and fragments. Fluid mass stays in the solver.
use super::{
    basin::DAM,
    hall::{FLOOR, paint},
    valley::SIZE,
};
use roxlap_render::{
    BillboardLighting, CollisionMode, EmitterId, EmitterShape, Kv6, ParticleEmitterDef,
    ParticleSystem, SceneRenderer, VelocityDef,
};

pub struct Effects {
    pub particles: ParticleSystem,
    spray: EmitterId,
    rubble: EmitterId,
}
impl Effects {
    pub fn new(r: &mut SceneRenderer) -> Self {
        let mut particles = ParticleSystem::new(0x0c_a5_ca_de);
        particles.set_max_particles(440);
        let drop = r.add_sprite_model(&Kv6::solid_cube(1, paint(0xdb_ff_fc)));
        let spray = particles.add_emitter(ParticleEmitterDef {
            shape: EmitterShape::Box {
                half: [3., 1.4, 1.],
            },
            velocity: VelocityDef {
                base: [0., 8., -23.],
                spread: 20.,
                ..Default::default()
            },
            lifetime: 0.22..0.55,
            gravity: [0., 0., 96.],
            scale: 1.55,
            scale_end: Some(0.25),
            lighting: BillboardLighting::FullBright,
            ..ParticleEmitterDef::new(drop)
        });
        let chip = r.add_sprite_model(&Kv6::solid_cube(4, paint(0xe4_ae_75)));
        let rubble = particles.add_emitter(ParticleEmitterDef {
            shape: EmitterShape::Box { half: [3., 1., 3.] },
            velocity: VelocityDef {
                base: [0., 39., -11.],
                spread: 41.,
                ..Default::default()
            },
            lifetime: 0.7..1.35,
            gravity: [0., 0., 146.],
            collision: CollisionMode::Bounce { restitution: 0.23 },
            spin: -8.0..8.0,
            scale_end: Some(0.22),
            ..ParticleEmitterDef::new(chip)
        });
        Self {
            particles,
            spray,
            rubble,
        }
    }
    pub fn smash(&mut self, x: i32, h: i32, n: usize) {
        for j in 0..n as i32 {
            self.particles.set_emitter_pos(
                self.rubble,
                [
                    (x * SIZE) as f32,
                    (DAM * SIZE + 4) as f32,
                    (FLOOR - (h + j) * SIZE - 3) as f32,
                ],
            );
            self.particles.burst(self.rubble, 2);
        }
    }
    pub fn splash(&mut self, x: f32, y: f32, h: f32) {
        self.particles
            .set_emitter_pos(self.spray, [x, y, FLOOR as f32 - h - 0.8]);
        self.particles.burst(self.spray, 1);
    }
}
