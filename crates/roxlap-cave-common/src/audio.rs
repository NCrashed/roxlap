//! Sound: shots, booms and humming crystals, muffled by the rock in the
//! way, with reverb that follows the size of the cavity around the player.
//!
//! Only the nearest [`MAX_HUMS`] crystals hum, so that shots and booms
//! always find a free voice.

use std::collections::{HashMap, HashSet};
use std::error::Error;

use glam::{DVec3, IVec3};
use roxlap_audio::{
    AcousticsConfig, AudioOut, CavityConfig, CavityEstimator, DEFAULT_POOL, DEFAULT_SPEED_OF_SOUND,
    KiraAudio, LISTENER_LOWPASS_OPEN_HZ, LISTENER_LOWPASS_SUBMERGED_HZ, SoundKey, SourceId,
    doppler_factor, listener_orientation, source_acoustics, synth,
};
use roxlap_core::Camera;
use roxlap_scene::{Grid, Scene};

use crate::world::{WATER_MATERIAL, material_map};

const SAMPLE_RATE: u32 = 44_100;
/// Crystals that hum at once, out of a pool of 24 voices.
const MAX_HUMS: usize = 8;
/// A crystal starts to hum within `HUM_ENTER` voxels and stops past
/// `HUM_EXIT`, so it doesn't flicker at the edge.
const HUM_ENTER: f64 = 80.0;
const HUM_EXIT: f64 = 92.0;
/// A humming crystal counts as this much nearer when the [`MAX_HUMS`]
/// nearest are chosen, so a slightly nearer one doesn't replace it.
const HUM_CAP_HYSTERESIS: f64 = 6.0;

/// Seconds between two estimates of the reverb.
const REVERB_PERIOD: f64 = 0.5;
/// Seconds between two choices of the nearest crystals.
const NEAREST_PERIOD: f64 = 0.2;
/// Seconds between two checks of what muffles the humming crystals.
const MUFFLE_PERIOD: f64 = 0.25;

/// Booms that may start in one frame.
const MAX_BOOMS_PER_FRAME: usize = 2;
/// Muffling by a voxel of water, where rock is 1.
const WATER_ABSORPTION: f32 = 0.5;
/// A listener faster than this, in voxels per second, was teleported.
const MAX_LISTENER_SPEED: f64 = 200.0;

/// The sounds of the cave.
pub struct CaveAudio {
    out: KiraAudio,
    shot: SoundKey,
    impact: SoundKey,
    hum: SoundKey,
    acoustics: AcousticsConfig,
    cavity: CavityEstimator,
    /// The humming crystals, by index into the grid's bake lights.
    hums: HashMap<usize, SourceId>,
    reverb_timer: Timer,
    nearest_timer: Timer,
    muffle_timer: Timer,
    /// Where the listener was in the last frame.
    listener: Option<DVec3>,
}

/// Fires at once, then every `period` seconds.
struct Timer {
    period: f64,
    elapsed: f64,
}

impl Timer {
    fn new(period: f64) -> Self {
        Self {
            period,
            elapsed: period,
        }
    }

    fn due(&mut self, dt: f64) -> bool {
        self.elapsed += dt;
        let due = self.elapsed >= self.period;
        if due {
            self.elapsed = 0.0;
        }
        due
    }
}

impl CaveAudio {
    /// Open the audio device.
    ///
    /// # Errors
    ///
    /// Fails if there is no usable device.
    pub fn new() -> Result<Self, Box<dyn Error>> {
        let mut out = KiraAudio::with_options(DEFAULT_POOL, true)?;
        Ok(Self {
            shot: out.register(&synth::shot(SAMPLE_RATE)),
            impact: out.register(&synth::impact(SAMPLE_RATE)),
            hum: out.register(&synth::hum(SAMPLE_RATE)),
            out,
            acoustics: AcousticsConfig {
                material_map: material_map().to_vec(),
                absorption: vec![(WATER_MATERIAL, WATER_ABSORPTION)],
                ..AcousticsConfig::default()
            },
            cavity: CavityEstimator::new(CavityConfig::default()),
            hums: HashMap::new(),
            reverb_timer: Timer::new(REVERB_PERIOD),
            nearest_timer: Timer::new(NEAREST_PERIOD),
            muffle_timer: Timer::new(MUFFLE_PERIOD),
            listener: None,
        })
    }

    /// Play a shot.
    pub(crate) fn fire(&mut self, muzzle: DVec3, scene: &Scene, listener: DVec3) {
        self.play(self.shot, muzzle, scene, listener);
    }

    /// Play a boom at these voxels, or at the first few of them.
    pub(crate) fn impacts(&mut self, voxels: &[IVec3], scene: &Scene, listener: DVec3) {
        for voxel in voxels.iter().take(MAX_BOOMS_PER_FRAME) {
            let centre = voxel.as_dvec3() + DVec3::splat(0.5);
            self.play(self.impact, centre, scene, listener);
        }
    }

    /// Short sounds are over before muffling could fade in, so they start
    /// with it.
    fn play(&mut self, sound: SoundKey, pos: DVec3, scene: &Scene, listener: DVec3) {
        let muffled = source_acoustics(scene, pos, listener, &self.acoustics);
        self.out.play(sound, pos, Some(&muffled));
    }

    /// Stop the hums and forget the reverb, because the cave is replaced.
    pub(crate) fn reset(&mut self) {
        for (_, source) in self.hums.drain() {
            self.out.stop(source);
        }
        self.cavity.reset();
        self.reverb_timer = Timer::new(REVERB_PERIOD);
        self.nearest_timer = Timer::new(NEAREST_PERIOD);
        self.muffle_timer = Timer::new(MUFFLE_PERIOD);
        self.listener = None;
    }

    /// Follow the listener for one frame of `dt` seconds. `grid` is the
    /// cave, where world and voxel coordinates are the same.
    pub(crate) fn update(
        &mut self,
        dt: f64,
        scene: &Scene,
        grid: &Grid,
        camera: &Camera,
        submerged: bool,
    ) {
        let listener = DVec3::from(camera.pos);
        let facing = listener_orientation(
            camera.right.into(),
            camera.down.into(),
            camera.forward.into(),
        );
        self.out.set_listener(listener, facing);
        self.out.set_listener_lowpass(if submerged {
            LISTENER_LOWPASS_SUBMERGED_HZ
        } else {
            LISTENER_LOWPASS_OPEN_HZ
        });

        // A camera inside rock would sound like a tiny sealed box.
        if self.reverb_timer.due(dt) && !grid.voxel_solid(listener.floor().as_ivec3()) {
            let environment = self.cavity.update(scene, listener);
            self.out.apply_listener(&environment);
        }

        let crystal = |i: usize| grid.bake_lights[i].pos.as_dvec3();
        if self.nearest_timer.due(dt) {
            let crystals: Vec<DVec3> = (0..grid.bake_lights.len()).map(crystal).collect();
            let active: HashSet<usize> = self.hums.keys().copied().collect();
            let near = select_near(&crystals, listener, &active);
            self.hums.retain(|i, source| {
                let keep = near.contains(i);
                if !keep {
                    self.out.stop(*source);
                }
                keep
            });
            for &i in near.difference(&active) {
                let muffled = source_acoustics(scene, crystals[i], listener, &self.acoustics);
                if let Some(source) = self.out.play_loop(self.hum, crystals[i], Some(&muffled)) {
                    self.hums.insert(i, source);
                }
            }
        }

        if self.muffle_timer.due(dt) {
            for (&i, &source) in &self.hums {
                let muffled = source_acoustics(scene, crystal(i), listener, &self.acoustics);
                self.out.apply_source(source, &muffled);
            }
        }

        // Flying past a crystal bends its pitch.
        let velocity = self.listener_velocity(listener, dt);
        for (&i, &source) in &self.hums {
            let pitch = doppler_factor(
                crystal(i),
                DVec3::ZERO,
                listener,
                velocity,
                DEFAULT_SPEED_OF_SOUND,
            );
            self.out.set_source_pitch(source, pitch);
        }
    }

    fn listener_velocity(&mut self, listener: DVec3, dt: f64) -> DVec3 {
        match self.listener.replace(listener) {
            Some(last) if dt > 1e-4 => {
                let velocity = (listener - last) / dt;
                if velocity.length() > MAX_LISTENER_SPEED {
                    DVec3::ZERO
                } else {
                    velocity
                }
            }
            _ => DVec3::ZERO,
        }
    }
}

/// The nearest [`MAX_HUMS`] crystals within earshot. Those already humming
/// are preferred a little.
fn select_near(crystals: &[DVec3], listener: DVec3, active: &HashSet<usize>) -> HashSet<usize> {
    let mut near: Vec<(usize, f64)> = crystals
        .iter()
        .enumerate()
        .filter_map(|(i, crystal)| {
            let distance = crystal.distance(listener);
            if active.contains(&i) {
                (distance <= HUM_EXIT).then_some((i, distance - HUM_CAP_HYSTERESIS))
            } else {
                (distance <= HUM_ENTER).then_some((i, distance))
            }
        })
        .collect();
    near.sort_by(|a, b| a.1.total_cmp(&b.1));
    near.into_iter().take(MAX_HUMS).map(|(i, _)| i).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xs(coords: &[f64]) -> Vec<DVec3> {
        coords.iter().map(|&x| DVec3::new(x, 0.0, 0.0)).collect()
    }

    #[test]
    fn caps_to_nearest_max() {
        // 10 crystals all within HUM_ENTER; only the nearest MAX_HUMS win.
        let pos = xs(&[5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0]);
        let sel = select_near(&pos, DVec3::ZERO, &HashSet::new());
        assert_eq!(sel.len(), MAX_HUMS);
        // The two farthest (indices 8, 9) are excluded.
        assert!(!sel.contains(&8) && !sel.contains(&9));
        assert!(sel.contains(&0) && sel.contains(&7));
    }

    #[test]
    fn radius_hysteresis_holds_a_boundary_crystal() {
        let pos = xs(&[85.0]); // between HUM_ENTER (80) and HUM_EXIT (92)
        // Inactive at 85 ⇒ NOT admitted (past the 80 enter radius).
        assert!(select_near(&pos, DVec3::ZERO, &HashSet::new()).is_empty());
        // Already active at 85 ⇒ HELD (within the 92 exit radius).
        let active: HashSet<usize> = [0].into_iter().collect();
        assert!(select_near(&pos, DVec3::ZERO, &active).contains(&0));
        // Only past HUM_EXIT does it finally drop.
        let far = xs(&[95.0]);
        assert!(select_near(&far, DVec3::ZERO, &active).is_empty());
    }

    #[test]
    fn cap_hysteresis_keeps_active_over_marginal_newcomer() {
        // Cap of MAX_HUMS filled: an active hum at the cap edge must not
        // be evicted by a newcomer only slightly closer.
        // MAX_HUMS active crystals at 10,20,...; plus a newcomer 1 unit
        // nearer than the farthest active one.
        let mut coords: Vec<f64> = (0..MAX_HUMS).map(|i| 10.0 + i as f64 * 5.0).collect();
        let farthest_active_d = *coords.last().unwrap();
        coords.push(farthest_active_d - 1.0); // newcomer, marginally closer
        let pos = xs(&coords);
        let active: HashSet<usize> = (0..MAX_HUMS).collect();
        let sel = select_near(&pos, DVec3::ZERO, &active);
        assert_eq!(sel.len(), MAX_HUMS);
        // The newcomer (last index) does NOT displace the active edge hum.
        assert!(!sel.contains(&MAX_HUMS), "marginal newcomer must not evict");
        assert!(sel.contains(&(MAX_HUMS - 1)), "active edge hum held");
    }

    #[test]
    fn empty_and_far_select_nothing() {
        assert!(select_near(&[], DVec3::ZERO, &HashSet::new()).is_empty());
        let pos = xs(&[500.0, 1000.0]);
        assert!(select_near(&pos, DVec3::ZERO, &HashSet::new()).is_empty());
    }
}
