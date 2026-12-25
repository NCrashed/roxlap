//! Headless CPU frames. The examples share no physics state.
use gif::{Encoder, Frame, Repeat};
use glam::IVec3;
use roxlap_core::{Camera, opticast::OpticastSettings};
use roxlap_scene::{
    Grid, Scene, VoxColor,
    render::{CpuFog, render_scene_composed},
};
use std::{error::Error, fs::File, io::BufWriter};

const W: u16 = 512;
const H: u16 = 320;
const SKY: u32 = 0x0013_2030;

pub fn block(grid: &mut Grid, lo: [i32; 3], hi: [i32; 3], rgb: u32) {
    grid.set_rect(
        IVec3::from_array(lo),
        IVec3::from_array(hi),
        Some(VoxColor(0x8000_0000 | rgb)),
    );
}

pub struct Film {
    camera: Camera,
    settings: OpticastSettings,
    encoder: Encoder<BufWriter<File>>,
}

impl Film {
    pub fn new(
        path: &str,
        eye: [f64; 3],
        target: [f64; 3],
        fov: f32,
    ) -> Result<Self, Box<dyn Error>> {
        let mut encoder = Encoder::new(BufWriter::new(File::create(path)?), W, H, &[])?;
        encoder.set_repeat(Repeat::Infinite)?;
        let settings = OpticastSettings::for_oracle_framebuffer(W.into(), H.into())
            .with_fov_y(fov.to_radians());
        Ok(Self {
            camera: Camera::look_at(eye, target),
            settings,
            encoder,
        })
    }

    pub fn frame(&mut self, scene: &mut Scene, delay: u16) -> Result<(), Box<dyn Error>> {
        let n = usize::from(W) * usize::from(H);
        let mut pixels = vec![SKY; n];
        let mut depth = vec![f32::INFINITY; n];
        render_scene_composed(
            &mut pixels,
            &mut depth,
            W.into(),
            W.into(),
            H.into(),
            CpuFog::default(),
            scene,
            &self.camera,
            &self.settings,
            SKY,
            None,
        );
        let rgb: Vec<_> = pixels
            .into_iter()
            .flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, p as u8])
            .collect();
        let mut frame = Frame::from_rgb_speed(W, H, &rgb, 10);
        frame.delay = delay;
        self.encoder.write_frame(&frame)?;
        Ok(())
    }
}
