//! Only changes to the measured inventory produce dust and sound.
use super::{
    super::hall::{FLOOR, paint},
    bin::Bin,
    latch::CENTRES,
};
use roxlap_fluids::granular::FULL;
use roxlap_render::{
    BillboardLighting, CollisionMode, EmitterId, EmitterShape, Kv6, Material, ParticleEmitterDef,
    ParticleSystem, SceneRenderer, VelocityDef,
};

pub struct Effects {
    pub particles: ParticleSystem,
    dust: EmitterId,
    chips: EmitterId,
    face: [u32; 2],
    #[cfg(feature = "foundry-audio")]
    pub sound: super::sound::Sound,
}

impl Effects {
    pub fn new(r: &mut SceneRenderer) -> Self {
        let mut particles = ParticleSystem::new(0xb4_71_0c);
        particles.set_max_particles(100);
        r.define_material(3, Material::alpha_blend(39));
        let puff = r.add_sprite_model(&Kv6::solid_cube(1, paint(0xff_d8_99)));
        let dust = particles.add_emitter(ParticleEmitterDef {
            shape: EmitterShape::Box { half: [6., 3., 1.] },
            velocity: VelocityDef {
                base: [3., 6., -9.],
                spread: 9.,
                ..Default::default()
            },
            lifetime: 0.38..0.94,
            gravity: [0., 0., -3.],
            scale: 2.,
            scale_end: Some(9.),
            fade_in_frac: 0.12,
            fade_out_frac: 0.85,
            spin: -2.0..2.0,
            material: 3,
            lighting: BillboardLighting::FullBright,
            ..ParticleEmitterDef::new(puff)
        });
        let wood = r.add_sprite_model(&Kv6::from_fn(6, 1, 2, |x, _, _| {
            Some(paint(if x == 1 { 0x70_34_22 } else { 0xcd_7d_42 }))
        }));
        let chips = particles.add_emitter(ParticleEmitterDef {
            shape: EmitterShape::Box { half: [5., 1., 3.] },
            velocity: VelocityDef {
                base: [0., 37., -6.],
                spread: 28.,
                ..Default::default()
            },
            lifetime: 0.65..1.32,
            gravity: [0., 0., 152.],
            spin: -9.0..9.0,
            collision: CollisionMode::Bounce { restitution: 0.19 },
            scale_end: Some(0.35),
            ..ParticleEmitterDef::new(wood)
        });
        Self {
            particles,
            dust,
            chips,
            face: [0; 2],
            #[cfg(feature = "foundry-audio")]
            sound: super::sound::Sound::new(),
        }
    }

    pub fn step(&mut self, i: usize, b: &Bin) {
        let x = CENTRES[i] as f32;
        let [dx, h] = b.cut_at;
        let cut = [x + dx, 17., FLOOR as f32 - h];
        let cracked = b.face != self.face[i];
        if cracked {
            self.face[i] = b.face;
            self.particles.set_emitter_pos(self.chips, cut);
            self.particles
                .burst(self.chips, if b.broken { 24 } else { 6 });
        }
        let floor = b.flow.floor > b.flow.tray;
        let pos = if floor {
            [x + dx, 21., FLOOR as f32 - 5.]
        } else {
            [x, 3., FLOOR as f32 - 14.]
        };
        let impact = b.flow.floor + b.flow.tray;
        if b.tick.is_multiple_of(3) && impact > u64::from(FULL) / 8 {
            self.particles.set_emitter_pos(self.dust, pos);
            self.particles
                .burst(self.dust, 1 + u32::from(impact > u64::from(FULL) * 10));
        }
        #[cfg(feature = "foundry-audio")]
        self.sound.step(i, b, pos, cracked.then_some(cut));
    }
}
