//! Drop the same piece on different surfaces, then hear a masonry collapse.
//! Run with `cargo run --release -p roxlap-audio --features kira --example material_impacts`.
use glam::{DQuat, DVec3};
use roxlap_audio::{
    AcousticsConfig, AudioOut, KiraAudio, SourceAcoustics,
    impact::{Bank, Contact, Cue, Strongest, Surface},
};
use std::time::{Duration, Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // ANCHOR: bank
    let mut audio = KiraAudio::new()?;
    let mut bank = Bank::new(|clip| audio.register(&clip));
    let eye = DVec3::ZERO;
    audio.set_listener(eye, DQuat::IDENTITY);
    let start = Instant::now();
    // ANCHOR_END: bank

    let at = DVec3::NEG_Z * 2.;
    let clear = SourceAcoustics::clear(&AcousticsConfig::default());
    let mut play = |cue: Option<Cue>| {
        // ANCHOR: play
        bank.play_frame(eye, start.elapsed(), cue, |voice| {
            let mut params = clear;
            params.gain_db += 20. * voice.gain.log10();
            audio.play(*voice.sound, voice.at, Some(&params));
        });
        // ANCHOR_END: play
    };

    for (piece, floor) in [
        (Surface::Wood, Surface::Granite),
        (Surface::Wood, Surface::Soil),
        (Surface::Ceramic, Surface::Wood),
        (Surface::Glass, Surface::Wood),
        (Surface::Granite, Surface::Sandstone),
    ] {
        println!("{piece:?} on {floor:?}");
        // ANCHOR: contact
        let mut tick = Strongest::default();
        tick.consider(6., 12., || Contact::fixed((piece, 2.), floor, at));
        play(tick.cue());
        // ANCHOR_END: contact
        std::thread::sleep(Duration::from_millis(1150));
    }
    println!("Masonry collapse");
    play(Some(Cue::collapse(at)));
    std::thread::sleep(Duration::from_secs(3));
    Ok(())
}
