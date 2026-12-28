//! The running game: one update and one render per frame.

use std::f32::consts::TAU;

use glam::{DVec3, IVec3, Vec3};
use roxlap_core::{Engine, OpticastSettings};
use roxlap_render::{
    CollisionMode, DebrisSystem, DynSpriteTransform, FrameParams, Kv6, Material,
    ParticleEmitterDef, ParticleSystem, SceneRenderer, SpriteInstanceId, SpriteModelId, Tint,
};
use roxlap_scene::islands::FracturePattern;
use roxlap_scene::{BakeMode, Grid, GridId, MoveMode, Rgb, Scene, VoxColor};

use crate::bullet::{self, Bullet, Flight};
use crate::carve::Carver;
use crate::player::Player;
use crate::world::{
    self, CRYSTAL_MATERIAL, Preset, WATER_COLOR, WATER_MATERIAL, WATERLINE_Z, is_water,
};

/// Distance in voxels at which the fog hides everything.
const FOG_DISTANCE: i32 = 128;
const FOG_COLOR: u32 = 0x0090_98B0;
/// Colours the whole picture while the eye is under water.
const UNDERWATER_TINT: Tint = Tint {
    color: Rgb(0x000F_3A55),
    strength: 0.45,
};

/// Longest time one frame may simulate, so a stall doesn't make the player
/// jump.
const MAX_FRAME_SECONDS: f64 = 0.1;

/// Every falling rock has its own sprite model. The renderer frees removed
/// ones only when told to, after this many landings.
const LANDINGS_PER_COMPACTION: u32 = 32;

/// Slowest speed, in voxels per second, that splashes.
const SPLASH_SPEED: f64 = 2.0;
const SPLASH_DROPS: u32 = 12;

/// The cave game, without a window or input.
///
/// Call [`Self::attach`] once with a new renderer, then [`Self::update`] and
/// [`Self::render`] every frame.
pub struct CaveGame {
    /// The player, for passing on input.
    pub player: Player,
    engine: Engine,
    scene: Scene,
    grid: GridId,
    preset: Preset,
    seed: u64,
    carver: Carver,
    bullets: Vec<(Bullet, SpriteInstanceId)>,
    debris: DebrisSystem,
    particles: ParticleSystem,
    landings: u32,
    /// Whether the player's feet were in the water in the last frame.
    feet_wet: bool,
    submerged: bool,
    models: Option<Models>,
    #[cfg(feature = "audio")]
    audio: Option<crate::CaveAudio>,
}

/// The sprite models registered with the renderer.
#[derive(Clone, Copy)]
struct Models {
    bullet: SpriteModelId,
    /// One white voxel, tinted for every particle.
    particle: SpriteModelId,
}

impl CaveGame {
    /// Generate the first cave.
    #[must_use]
    pub fn new(preset: Preset, carver: Carver) -> Self {
        let seed = preset.default_seed();
        let (scene, grid) = world::build_scene(preset, seed);
        let mut engine = Engine::new();
        engine.set_fog(FOG_COLOR, FOG_DISTANCE);
        Self {
            player: Player::new(),
            engine,
            scene,
            grid,
            preset,
            seed,
            carver,
            bullets: Vec::new(),
            debris: new_debris(),
            particles: ParticleSystem::new(0xCA5E),
            landings: 0,
            feet_wet: false,
            submerged: false,
            models: None,
            #[cfg(feature = "audio")]
            audio: None,
        }
    }

    /// Set up a new renderer. Bullets and debris in flight disappear, since
    /// their sprites were in the old one.
    pub fn attach(&mut self, renderer: &mut SceneRenderer) {
        self.bullets.clear();
        self.debris = new_debris();
        self.particles = ParticleSystem::new(0xCA5E);
        self.landings = 0;
        self.models = Some(Models {
            bullet: renderer.add_sprite_model(&bullet::model()),
            particle: renderer.add_sprite_model(&Kv6::solid_cube(1, VoxColor(0x80FF_FFFF))),
        });
        // Rock shows through the crystals, which glow at full brightness.
        renderer.define_material(
            CRYSTAL_MATERIAL,
            Material::alpha_blend(180).with_emissive(255),
        );
        // Clear when looking straight down, opaque at a flat angle.
        renderer.define_material(WATER_MATERIAL, Material::volumetric(70));
        renderer.set_terrain_materials(&world::material_map());
    }

    /// Open the audio device, if that hasn't happened yet. Browsers allow
    /// it only while handling a click or touch.
    ///
    /// # Errors
    ///
    /// Fails without a usable device. The game then stays silent.
    #[cfg(feature = "audio")]
    pub fn enable_audio(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if self.audio.is_none() {
            self.audio = Some(crate::CaveAudio::new()?);
        }
        Ok(())
    }

    /// The current cave's colours and seed.
    #[must_use]
    pub fn cave(&self) -> (Preset, u64) {
        (self.preset, self.seed)
    }

    /// The world, for picking.
    #[must_use]
    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    /// Distance in voxels at which the fog hides everything.
    #[must_use]
    pub fn fog_distance(&self) -> i32 {
        FOG_DISTANCE
    }

    /// Rebuild the cave in the other colours.
    pub fn next_preset(&mut self, renderer: &mut SceneRenderer) {
        self.preset = self.preset.next();
        self.regenerate(renderer);
    }

    /// Build the cave of the next seed.
    pub fn next_seed(&mut self, renderer: &mut SceneRenderer) {
        self.seed = self.seed.wrapping_add(1);
        self.regenerate(renderer);
    }

    /// Falling rock keeps falling, in the new cave.
    fn regenerate(&mut self, renderer: &mut SceneRenderer) {
        for (_, sprite) in self.bullets.drain(..) {
            renderer.remove_sprite_instance(sprite);
        }
        self.carver.reset();
        #[cfg(feature = "audio")]
        if let Some(audio) = &mut self.audio {
            audio.reset();
        }
        let grid = self.scene.grid_mut(self.grid).expect("the cave's grid");
        world::install_cave(grid, self.preset, self.seed);
        self.player.respawn();
        self.feet_wet = false;
    }

    /// Fire a bullet where the camera looks.
    pub fn fire(&mut self, renderer: &mut SceneRenderer) {
        let Some(models) = self.models else {
            return;
        };
        let camera = self.player.camera();
        let bullet = Bullet::new(camera.pos.into(), camera.forward.into());
        let Some(sprite) = renderer.add_sprite_instance_posed(models.bullet, bullet.pose()) else {
            return;
        };
        self.bullets.push((bullet, sprite));
        #[cfg(feature = "audio")]
        if let Some(audio) = &mut self.audio {
            audio.fire(bullet.pos, &self.scene, camera.pos.into());
        }
    }

    /// Advance the game by `dt` seconds.
    pub fn update(&mut self, renderer: &mut SceneRenderer, dt: f64) {
        let dt = dt.clamp(0.0, MAX_FRAME_SECONDS);
        self.player.update(&self.scene, dt);
        let craters = self.move_bullets(renderer, dt);
        self.boom(&craters);
        self.carver.enqueue(&craters);
        self.carve();
        let landings = self.move_debris(renderer, dt);
        self.boom(&landings);
        self.splash();
        // The picture and the sound both use this one check.
        self.submerged = self.player.body().eye_in_water(&self.scene);
        #[cfg(feature = "audio")]
        if let Some(audio) = &mut self.audio {
            let grid = self.scene.grid(self.grid).expect("the cave's grid");
            let camera = self.player.camera();
            audio.update(dt, &self.scene, grid, &camera, self.submerged);
        }
    }

    /// Draw and show one frame.
    pub fn render(&mut self, renderer: &mut SceneRenderer, settings: &OpticastSettings) {
        let mut frame = FrameParams::new(settings);
        frame.sky_color = Rgb(self.engine.sky_color());
        frame.sky = self.engine.sky();
        frame.fog_color = Rgb(self.engine.fog_color());
        frame.fog_max_scan_dist = self.engine.fog_max_scan_dist();
        frame.side_shades = self.engine.side_shades();
        frame.tint = self.submerged.then_some(UNDERWATER_TINT);
        renderer.render(&mut self.scene, &self.player.camera(), &frame);
        renderer.present();
    }

    /// Returns the voxels that were hit.
    fn move_bullets(&mut self, renderer: &mut SceneRenderer, dt: f64) -> Vec<IVec3> {
        let grid = self.scene.grid(self.grid).expect("the cave's grid");
        let mut hits = Vec::new();
        self.bullets.retain_mut(|(bullet, sprite)| {
            let flight = bullet.advance(grid, dt);
            if let Flight::Hit(voxel) = flight {
                hits.push(voxel);
            }
            if flight != Flight::Flying {
                renderer.remove_sprite_instance(*sprite);
            }
            flight == Flight::Flying
        });
        let poses: Vec<(SpriteInstanceId, DynSpriteTransform)> = self
            .bullets
            .iter()
            .map(|(bullet, sprite)| (*sprite, bullet.pose()))
            .collect();
        renderer.set_sprite_instance_transforms(&poses);
        hits
    }

    fn carve(&mut self) {
        let grid = self.scene.grid_mut(self.grid).expect("the cave's grid");
        for island in self.carver.pump(grid) {
            self.debris
                .spawn_island(&mut self.scene, self.grid, island, BakeMode::PointLights);
        }
    }

    /// Move falling rock, and break what landed into particles. Returns the
    /// landing places.
    fn move_debris(&mut self, renderer: &mut SceneRenderer, dt: f64) -> Vec<IVec3> {
        self.debris.tick(renderer, &self.scene, dt);
        let mut places = Vec::new();
        if let Some(models) = self.models {
            for landing in self.debris.drain_impacts() {
                let kick = landing.speed as f32 * 0.25;
                self.particles.voxel_debris(
                    &landing.burst_sites(),
                    landing.pos.as_vec3().to_array(),
                    (2.0 + 0.5 * kick)..(5.0 + kick),
                    &ParticleEmitterDef {
                        lifetime: 0.6..1.4,
                        drag: 0.4,
                        collision: CollisionMode::Bounce { restitution: 0.35 },
                        fade_out_frac: 0.4,
                        scale_end: Some(0.4),
                        ..ParticleEmitterDef::new(models.particle)
                    },
                );
                places.push(landing.pos.floor().as_ivec3());
                self.landings += 1;
            }
        }
        self.particles.tick_with_scene(renderer, dt, &self.scene);
        if self.landings >= LANDINGS_PER_COMPACTION {
            renderer.compact_sprite_models();
            self.landings = 0;
        }
        places
    }

    /// Throw up a ring of drops when walking feet cross the water surface.
    fn splash(&mut self) {
        let body = self.player.body();
        let walking = body.mode() == MoveMode::Walk;
        let feet = body.pos();
        let speed = body.vel().length();
        let wet = walking && self.scene.in_water(feet);
        let crossed = std::mem::replace(&mut self.feet_wet, wet) != wet;
        if !crossed || !walking || speed < SPLASH_SPEED {
            return;
        }
        let grid = self.scene.grid(self.grid).expect("the cave's grid");
        let Some(models) = self.models.filter(|_| has_surface(grid, feet)) else {
            return;
        };

        let centre = feet.with_z(f64::from(WATERLINE_Z)).as_vec3();
        let drops: Vec<([f32; 3], Rgb)> = (0..SPLASH_DROPS)
            .map(|i| {
                let (sin, cos) = (i as f32 / SPLASH_DROPS as f32 * TAU).sin_cos();
                let drop = centre + Vec3::new(cos, sin, 0.0) * 0.5;
                (drop.to_array(), WATER_COLOR.rgb_part())
            })
            .collect();
        let kick = (speed as f32 * 0.4).min(6.0);
        self.particles.voxel_debris(
            &drops,
            centre.to_array(),
            (1.0 + 0.3 * kick)..(2.5 + kick),
            &ParticleEmitterDef {
                lifetime: 0.25..0.6,
                drag: 1.2,
                fade_out_frac: 0.6,
                scale_end: Some(0.3),
                ..ParticleEmitterDef::new(models.particle)
            },
        );
    }

    #[cfg(feature = "audio")]
    fn boom(&mut self, places: &[IVec3]) {
        if let Some(audio) = &mut self.audio {
            let listener = self.player.body().eye_pos();
            audio.impacts(places, &self.scene, listener);
        }
    }

    #[cfg(not(feature = "audio"))]
    #[allow(clippy::unused_self)]
    fn boom(&mut self, _places: &[IVec3]) {}
}

/// Whether the water has a visible surface above or below `pos`. Craters
/// and sealed pockets don't have one.
fn has_surface(grid: &Grid, pos: DVec3) -> bool {
    let column = pos.floor().as_ivec3();
    [WATERLINE_Z, WATERLINE_Z + 1]
        .into_iter()
        .any(|z| grid.voxel_color(column.with_z(z)).is_some_and(is_water))
}

/// Rock breaks into lumps and crystal into glowing plates. Water has no
/// pattern and falls in one piece.
fn new_debris() -> DebrisSystem {
    let mut debris = DebrisSystem::new();
    debris.solidity.passable = Some(is_water);
    debris.set_fracture_patterns(
        &world::material_map(),
        &[
            (0, FracturePattern::Chunks { cell: 6 }),
            (CRYSTAL_MATERIAL, FracturePattern::Shards { plates: 3 }),
        ],
    );
    debris
}
