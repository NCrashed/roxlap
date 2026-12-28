//! The game behind roxlap's cave demos: `roxlap-cave-demo` on the desktop
//! and `roxlap-cave-web` in the browser.
//!
//! [`CaveGame`] holds everything the two share: the cave, the player,
//! plasma bullets, falling rock, water and sound. The demos themselves
//! open a window or canvas and pass on input.

#[cfg(feature = "audio")]
mod audio;
mod bullet;
mod carve;
mod game;
mod player;
mod world;

#[cfg(feature = "audio")]
pub use audio::CaveAudio;
pub use carve::Carver;
pub use game::CaveGame;
pub use player::{Key, Player};
pub use world::Preset;
