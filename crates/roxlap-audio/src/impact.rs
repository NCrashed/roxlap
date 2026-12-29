//! Material sounds for rigid contacts, projectile strikes and collapsing masonry.
//! Resolve surfaces before mutating the world. Keep one [`Strongest`] per
//! simulation tick, then feed the selected cues to [`Bank::play_frame`].
//! Positions and listener coordinates must use the same world units.
//! With the optional `physics` feature, `Thresholds::cues` accepts
//! `roxlap_physics::Impacts` directly. Use `kira` for native playback.
//! Both the solver and playback backend are optional.
//!
//! ```
//! use glam::DVec3;
//! use roxlap_audio::impact::{Bank, Contact, Strongest, Surface};
//! use std::time::Duration;
//!
//! // Once at load time. In a game, use |clip| audio.register(&clip).
//! let mut bank = Bank::new(|clip| clip);
//! let mut tick = Strongest::default();
//! tick.consider(5., 8., || {
//!     Contact::fixed((Surface::Glass, 0.4), Surface::Wood, DVec3::X)
//! });
//! let mut heard = false;
//! bank.play_frame(DVec3::ZERO, Duration::ZERO, tick.cue(), |voice| {
//!     heard = true;
//!     assert_eq!(voice.sound.sample_rate, 48_000);
//!     assert!(voice.gain > 0.);
//! });
//! assert!(heard);
//! ```

mod bank;
mod contact;
#[cfg(feature = "physics")]
mod physics;
#[cfg(feature = "physics")]
pub use physics::Cues;
#[cfg(test)]
mod tests;

pub use crate::synth::contact::Pair;
pub use bank::{Bank, Frame, Mix, Voice};
pub use contact::{Contact, Strongest, Surface, Thresholds};
use glam::DVec3;

/// Size class selected from the effective mass of the contact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Size {
    /// A small, bright fragment.
    Chip,
    /// A heavier, longer impact.
    Block,
}

/// The sound and voice budget requested by an event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effect {
    /// Two surfaces meeting under motion.
    Contact(Pair, Size),
    /// A projectile exciting a resonant target. Shares takes with blocks.
    Strike(Pair),
    /// The sharp crack of a hard projectile against masonry.
    Projectile,
    /// A sequence of falling stone courses with a low rumble.
    Collapse,
}

/// A position and linear source gain. Safe to pass from a simulation
/// worker to live playback or an offline mix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cue {
    /// Which voice to request.
    pub effect: Effect,
    /// Source position in world units.
    pub at: DVec3,
    /// Linear amplitude before attenuation.
    pub gain: f32,
}

impl Cue {
    /// A structural failure at the point selected by the application.
    #[must_use]
    pub fn collapse(at: DVec3) -> Self {
        Self {
            effect: Effect::Collapse,
            at,
            gain: 0.43,
        }
    }
}
