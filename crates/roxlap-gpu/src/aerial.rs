//! Directional airlight. The host samples the diffuse sky, excluding discs
//! and stars, so opaque silhouettes still occult bright light sources.
use glam::Vec3;
use roxlap_formats::color::Rgb;

/// Optional colour and height profile for distance fog. World Z points down.
/// The ordinary fog colour remains the colour looking down into the haze.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AerialFog {
    /// Diffuse sky colours at elevations with sine 0, 0.16, 0.32 and 0.48.
    /// The last stop extends to the zenith.
    pub sky: [Rgb; 4],
    /// World Z of the densest layer, for example the water surface.
    pub base_z: f32,
    /// Height in world units above the base where extra density falls to zero.
    pub layer_height: f32,
    /// Extra optical thickness at the base. Zero gives uniform density.
    pub extra_density: f32,
    /// Direction from the eye to the light, in world space. Zero disables glow.
    pub light_dir: [f32; 3],
    /// Tint of the broad halo toward the light.
    pub light_color: Rgb,
    /// Peak strength of the halo, between zero and one.
    pub glow: f32,
}

impl AerialFog {
    pub(crate) fn packed(profile: Option<Self>) -> [[f32; 4]; 6] {
        let Some(p) = profile else {
            return [[0.; 4]; 6];
        };
        let [a, b, c, d] = p.sky.map(rgb);
        [
            a.extend(p.base_z).to_array(),
            b.extend(p.layer_height.max(0.001).recip()).to_array(),
            c.extend(p.extra_density.max(0.)).to_array(),
            d.extend(1.).to_array(),
            Vec3::from(p.light_dir)
                .normalize_or_zero()
                .extend(p.glow.clamp(0., 1.))
                .to_array(),
            rgb(p.light_color).extend(0.).to_array(),
        ]
    }
}

fn rgb(color: Rgb) -> Vec3 {
    let [_, r, g, b] = color.0.to_be_bytes();
    Vec3::new(f32::from(r), f32::from(g), f32::from(b)) / 255.
}

impl crate::GpuRenderer {
    /// Set the directional profile for subsequent fogged frames.
    /// Pass `None` to restore the default constant-colour linear fog.
    pub fn set_aerial_fog(&mut self, profile: Option<AerialFog>) {
        self.aerial = AerialFog::packed(profile);
    }
}
