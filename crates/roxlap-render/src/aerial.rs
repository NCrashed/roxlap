//! Software counterpart of common.wgsl. Use the final world depth so
//! moving grids, sprites and terrain share the same height and direction.
use crate::{AerialFog, OpticastSettings, Rgb};
use glam::Vec3;
use rayon::prelude::*;
use roxlap_core::{Camera, camera_math, dda::pixel_ray};

fn unpack(c: Rgb) -> Vec3 {
    Vec3::from_array(crate::gpu::unpack_rgb(c.0).map(f32::from))
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn pack(c: Vec3, alpha: u8) -> u32 {
    let [r, g, b] = c.round().to_array().map(|v| v as u8);
    u32::from_be_bytes([alpha, r, g, b])
}

fn smooth(t: f32) -> f32 {
    let v = t.clamp(0., 1.);
    v * v * (3. - 2. * v)
}

fn gradient(sky: [Vec3; 4], below: Vec3, up: f32) -> Vec3 {
    let h = up * 6.25;
    let [horizon, lower, middle, high] = sky;
    below
        .lerp(horizon, smooth(1. + h / 0.65))
        .lerp(lower, h.clamp(0., 1.))
        .lerp(middle, (h - 1.).clamp(0., 1.))
        .lerp(high, (h - 2.).clamp(0., 1.))
}

/// Colour of fully opaque aerial fog in a given direction. Pass the sine
/// of elevation (negative world Z of a unit ray). Use this to continue
/// the same horizon into a sky panorama beyond the edge of geometry.
#[must_use]
pub fn aerial_color(sky: [Rgb; 4], below: Rgb, up: f32) -> Rgb {
    Rgb(pack(gradient(sky.map(unpack), unpack(below), up), 0))
}

struct Air {
    sky: [Vec3; 4],
    below: Vec3,
    direction: Vec3,
    light: Vec3,
    glow: f32,
    base_z: f32,
    inv_height: f32,
    density: f32,
    inv_far: f32,
}

impl Air {
    fn new(profile: AerialFog, below: Rgb, far: f32) -> Self {
        Self {
            sky: profile.sky.map(unpack),
            below: unpack(below),
            direction: Vec3::from(profile.light_dir).normalize_or_zero(),
            light: unpack(profile.light_color),
            glow: profile.glow.clamp(0., 1.),
            base_z: profile.base_z,
            inv_height: profile.layer_height.max(0.001).recip(),
            density: profile.extra_density.max(0.),
            inv_far: far.recip(),
        }
    }

    fn shade(&self, color: u32, dir: Vec3, distance: f32, eye_z: f32) -> u32 {
        let height = (self.base_z - eye_z - distance * dir.z) * self.inv_height;
        let bank = 1. - smooth(height);
        let path = (distance * self.inv_far * (1. + self.density * bank)).clamp(0., 1.);
        let opacity = path * (0.25 + 0.75 * path);
        let air = gradient(self.sky, self.below, -dir.z);
        let halo = self.glow * dir.dot(self.direction).max(0.).powi(8) * (1. - opacity);
        let result = unpack(Rgb(color)).lerp(air.lerp(self.light, halo), opacity);
        pack(result, color.to_be_bytes()[0])
    }
}

/// The CPU z-buffer stores forward depth. Convert once per visible pixel
/// to the unit world ray and radial distance used by both GPU marchers.
#[allow(clippy::cast_possible_truncation)]
pub(super) fn composite(
    pixels: &mut [u32],
    depths: &[f32],
    camera: &Camera,
    settings: &OpticastSettings,
    profile: AerialFog,
    below: Rgb,
    far: f32,
) {
    let air = Air::new(profile, below, far);
    let s = settings;
    let cam = camera_math::derive(camera, s.xres, s.yres, s.hx, s.hy, s.hz);
    let width = s.xres as usize;
    pixels
        .par_chunks_mut(width)
        .zip(depths.par_chunks(width))
        .enumerate()
        .for_each(|(y, (row, zs))| {
            for (x, (pixel, &depth)) in row.iter_mut().zip(zs).enumerate() {
                if depth.is_finite() {
                    let (_, ray) = pixel_ray(&cam, s, x as u32, y as u32);
                    let ray = Vec3::from(ray);
                    let length = ray.length();
                    *pixel = air.shade(*pixel, ray / length, depth * length / s.hz, cam.pos[2]);
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    const SKY: [Rgb; 4] = [
        Rgb(0x00ff_cc88),
        Rgb(0x0077_99bb),
        Rgb(0x0033_5599),
        Rgb(0x0011_2266),
    ];
    fn layer() -> AerialFog {
        AerialFog {
            sky: SKY,
            base_z: 0.,
            layer_height: 100.,
            extra_density: 0.5,
            light_dir: [1., 0., 0.],
            light_color: Rgb::WHITE,
            glow: 0.,
        }
    }

    fn view(air: AerialFog, z: f64, yaw: f64, pitch: f64, depth: f32) -> u32 {
        let camera = Camera::from_yaw_pitch([0., 0., z], yaw, pitch);
        let settings = OpticastSettings::for_oracle_framebuffer(2, 2);
        let mut pixels = [0x8012_3456; 4];
        pixels[3] = 0x8000_0000;
        composite(
            &mut pixels,
            &[f32::INFINITY, f32::INFINITY, f32::INFINITY, depth],
            &camera,
            &settings,
            air,
            Rgb(0x0022_5544),
            100.,
        );
        assert_eq!(pixels[0], 0x8012_3456);
        pixels[3] & 0x00ff_ffff
    }

    #[test]
    fn only_geometry_fades_to_the_sky_at_its_own_elevation() {
        for (i, band) in [0_f64, 0.16, 0.32, 0.48].into_iter().zip(SKY) {
            assert_eq!(view(layer(), 0., 0., -i.asin(), 130.), band.0);
        }
        assert_eq!(view(layer(), 0., 0., 1., 130.), 0x0022_5544);
        assert_eq!(view(layer(), 0., 0., 0., 0.), 0);
    }

    #[test]
    fn panorama_matches_fully_fogged_geometry_on_both_sides_of_the_horizon() {
        let sea = Rgb(0x0022_5544);
        assert_eq!(aerial_color(SKY, Rgb(0x0011_3444), -0.052).0, 0x0088_8066);
        assert_eq!(aerial_color(SKY, sea, 0.08).0, 0x00bb_b3a2);
        for up in [-0.08_f32, 0., 0.11, 0.27, 0.39, 0.82] {
            let pixel = view(layer(), 0., 0., -f64::from(up).asin(), 120.);
            assert_eq!(aerial_color(SKY, sea, up).0, pixel);
        }
    }

    #[test]
    fn clear_air_above_the_bank_and_a_broad_glow_toward_the_light() {
        let mut profile = layer();
        profile.light_dir = Vec3::X.to_array();
        profile.glow = 1.;
        let back = std::f64::consts::PI;
        let low = view(profile, 0., back, 0., 50.);
        let high = view(profile, -100., back, 0., 50.);
        assert!(low > high);
        let lit = view(profile, -100., 0., 0., 50.);
        assert!((lit & 255) > (high & 255));
        assert_eq!(view(profile, 0., 0., 0., 100.), SKY[0].0);
    }

    #[test]
    fn a_downward_ray_meets_the_dense_bank_even_from_a_high_eye() {
        let water = view(layer(), 0., 0., 0.6, 50.);
        assert_eq!(view(layer(), -20., 0., 0.6, 50.), water);
        assert_ne!(view(layer(), -65., 0., 0.6, 50.), water);
    }

    #[test]
    fn oblique_and_central_rays_agree_at_the_same_distance_in_the_bank() {
        let camera = Camera::from_yaw_pitch([0., 0., -50.], 0., 0.);
        let settings = OpticastSettings::for_oracle_framebuffer(8, 2);
        let mut pixels = [0x8000_0000; 16];
        let mut depth = [f32::INFINITY; 16];
        // Three pixels off centre at focal length four gives a 3:4:5 ray.
        depth[9] = 40.;
        depth[12] = 50.;
        composite(
            &mut pixels,
            &depth,
            &camera,
            &settings,
            layer(),
            Rgb(0),
            100.,
        );
        // Halfway up the bank, path = 0.625 and opacity = 0.44921875.
        assert_eq!(pixels[12], 0x8073_5c3d);
        assert_eq!(pixels[9], pixels[12]);
        let mut glowing = layer();
        glowing.glow = 1.;
        pixels.fill(0);
        composite(
            &mut pixels,
            &depth,
            &camera,
            &settings,
            glowing,
            Rgb(0),
            100.,
        );
        assert!((pixels[9] & 255) < (pixels[12] & 255));
    }
}
