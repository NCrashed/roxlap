//! Wind lifts short-lived wisps where the visible surface has receded.
//! Cosmetic particles never participate in the sand balance.
use super::{super::hall::paint, Yard};
use roxlap_render::{
    BillboardLighting, CollisionMode, EmitterId, Kv6, Material, ParticleEmitterDef, ParticleSystem,
    SceneRenderer, VelocityDef,
};

pub struct Dust {
    particles: ParticleSystem,
    gust: [EmitterId; 2],
}

impl Dust {
    pub fn new(r: &mut SceneRenderer) -> Self {
        r.clear_sprites();
        let mut particles = ParticleSystem::new(0x71_33_04);
        particles.set_max_particles(136);
        r.define_material(3, Material::alpha_blend(35));
        let puff = r.add_sprite_model(&Kv6::solid_cube(1, paint(0xff_da_93)));
        let gust = [-1., 1.].map(|sign| {
            particles.add_emitter(ParticleEmitterDef {
                velocity: VelocityDef {
                    base: [4., sign * 57., -11.],
                    spread: 9.,
                    ..Default::default()
                },
                lifetime: 0.36..1.12,
                gravity: [1., 0., -5.],
                collision: CollisionMode::Kill,
                scale: 2.5,
                scale_end: Some(14.),
                spin: -1.5..1.5,
                material: 3,
                fade_in_frac: 0.16,
                fade_out_frac: 0.75,
                lighting: BillboardLighting::FullBright,
                ..ParticleEmitterDef::new(puff)
            })
        });
        Self { particles, gust }
    }

    pub fn update(&mut self, r: &mut SceneRenderer, y: &mut Yard, dt: f64) {
        let wind = y.plot.wind;
        self.particles.update_with_scene(dt, &y.scene);
        let sites = &mut y.surface.lifted;
        if wind != 0 && !sites.is_empty() {
            let id = self.gust[usize::from(wind > 0)];
            let count = sites.len().div_ceil(75).min(9);
            for k in 0..count {
                let i = (k * sites.len() / count
                    + (y.plot.tick as usize).wrapping_mul(43) % sites.len())
                    % sites.len();
                self.particles.set_emitter_pos(id, sites[i]);
                self.particles.burst(id, 1);
            }
        }
        sites.clear();
        self.particles.sync(r);
    }
}
