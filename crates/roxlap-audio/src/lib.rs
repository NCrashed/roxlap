//! Voxel-aware acoustics for the roxlap engine (stage AU —
//! `docs/porting/PORTING-AUDIO.md`).
//!
//! The core computes **acoustic parameters** without a device or worker.
//! Native hosts can opt into device recovery through the `output` module.
//! Feed the numbers into any playback stack (such as
//! the optional `kira` backend): per sound source an occlusion-driven
//! gain + lowpass cutoff + reverb send, and per listener a cavity-driven
//! reverb feedback/mix.
//!
//! The occlusion model follows the convergent games recipe (Sound
//! Physics, Teardown, Overwatch — see the entry doc): a small fan of
//! rays from the source to the listener, each accumulating the **solid
//! path length** it crosses (voxel units, exact segment lengths from a
//! DDA march — not a boolean hit test), averaged into a `0..=1`
//! *transmission*. Thickness matters: one voxel of wall muffles less
//! than five, and a doorway passes some rays untouched, so sound leaks
//! around corners instead of gating on/off.
//!
//! Everything here is pure and deterministic — the jitter fan is a
//! fixed ring, not RNG — so tests pin exact values and hosts can call
//! it from any thread.
//!
//! For collision and destruction sounds use [`impact`]. Its optional
//! `physics` feature reads solver contacts, independently of `kira`.

use glam::{DMat3, DQuat, DVec3};
use roxlap_formats::material::material_for_color;
use roxlap_scene::{Rgb, VoxColor};

mod backend;
#[cfg(feature = "capture")]
pub mod capture;
mod cavity;
mod doppler;
pub mod impact;
#[cfg(feature = "kira")]
mod kira_out;
mod occlusion;
#[cfg(not(target_arch = "wasm32"))]
pub mod output;
pub mod synth;

pub use backend::{
    AudioOut, LISTENER_LOWPASS_OPEN_HZ, LISTENER_LOWPASS_SUBMERGED_HZ, SoundKey, SourceId,
    SourcePool,
};
#[cfg(feature = "capture")]
pub use capture::{MixBlock, MixCapture};
pub use cavity::{CavityConfig, CavityEstimator, CavityProbe, ListenerAcoustics, probe_cavity};
pub use doppler::{DEFAULT_SPEED_OF_SOUND, doppler_factor};
#[cfg(feature = "kira")]
pub use kira_out::{DEFAULT_POOL, KiraAudio};
pub use occlusion::{
    AcousticsConfig, SourceAcoustics, hear_source, path_thickness, path_thickness_weighted,
    source_acoustics,
};
pub use synth::SoundBuffer;

/// The listener orientation for [`AudioOut::set_listener`], from a
/// camera's `right` / `down` / `forward` basis. The listener looks along
/// its local `-z` with `+y` up.
///
/// The basis must be orthonormal and right-handed (`right × down =
/// forward`), as built by `Camera::from_yaw_pitch`, `orbit` or
/// `look_at`. `Camera::default()` is left-handed and gives a quaternion
/// that isn't unit length.
#[must_use]
pub fn listener_orientation(right: DVec3, down: DVec3, forward: DVec3) -> DQuat {
    DQuat::from_mat3(&DMat3::from_cols(right, -down, -forward))
}

/// The ONE definition of a fully-open (no muffle) lowpass cutoff,
/// shared by every path that needs "not occluded / not submerged":
/// [`AcousticsConfig::default`]'s `open_cutoff_hz`, the listener
/// lowpass ([`LISTENER_LOWPASS_OPEN_HZ`] is this constant), and the
/// kira backend's per-source filter rest position. One constant so
/// the three can't drift apart silently.
pub const OPEN_CUTOFF_HZ: f32 = 20_000.0;

/// The value `table` gives the material of a voxel colour, or `default`.
/// Colours missing from `map` are material `0`.
fn material_value(map: &[(Rgb, u8)], table: &[(u8, f32)], color: VoxColor, default: f32) -> f32 {
    let id = material_for_color(map, color.0);
    table
        .iter()
        .find(|&&(material, _)| material == id)
        .map_or(default, |&(_, value)| value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_listener_looks_along_minus_z_with_y_up() {
        let (right, down, forward) = (DVec3::Y, DVec3::Z, DVec3::X);
        let q = listener_orientation(right, down, forward);
        for (local, world) in [
            (DVec3::X, right),
            (DVec3::Y, -down),
            (DVec3::NEG_Z, forward),
        ] {
            assert!((q * local).abs_diff_eq(world, 1e-12));
        }
    }
}
