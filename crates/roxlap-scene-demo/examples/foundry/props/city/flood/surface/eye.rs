//! Test the actual interpolated eye against the sloping sheets of the
//! published frame. A tank, a channel and a street can share an XY column.
use super::{Pose, Sheet};
use roxlap_render::{FrameParams, Rgb, Tint};

pub(crate) struct Immersion {
    pub level: f32,
    depth: f32,
    time: f32,
}

impl Sheet {
    pub(crate) fn immersion(&self, eye: [f64; 3]) -> Option<Immersion> {
        let eye = eye.map(|c| c as f32);
        let level = self
            .water
            .iter()
            .filter_map(|(p, _)| surface(p, eye))
            .min_by(f32::total_cmp)?;
        Some(Immersion {
            level,
            depth: eye[2] - level,
            time: self.time,
        })
    }
}

// Pose vectors here have only vertical shear. The nearest of both
// overlapping triangles is the upper envelope used by Patch::skins.
fn surface(p: &Pose, [x, y, z]: [f32; 3]) -> Option<f32> {
    let dx = x - p.pos[0];
    let dy = y - p.pos[1];
    if dx.abs() > 0.5 * p.right[0] || dy.abs() > 0.5 * p.up[1] {
        return None;
    }
    let top = p.pos[2] - 0.5 * p.forward[2] + dx / p.right[0] * p.right[2] + dy / p.up[1] * p.up[2];
    (z >= top && z <= top + p.forward[2]).then_some(top)
}

// Keep the underside above the surface so the ray origin cannot land
// inside an opaque slab on the first frame below the waterline.
pub(super) fn ceiling(mut p: Pose) -> Pose {
    p.pos[2] -= 0.5 * p.forward[2] + 0.12;
    p.forward[2] = 0.22;
    p
}

pub(super) fn sunlit(tint: u32) -> u32 {
    ((tint >> 1) & 0x7f_7f_7f) + 0x43_77_7e
}

impl Immersion {
    pub fn light(&self, frame: &mut FrameParams<'_>) {
        let deep = (self.depth / 85.).clamp(0., 1.);
        frame.fog_color = Rgb(0x10_78_89);
        frame.fog_max_scan_dist = (300. - 120. * deep) as i32;
        frame.tint = Some(Tint {
            color: Rgb(0x08_77_94),
            strength: 0.14 + deep * 0.13,
        });
        frame.caustics = Some(roxlap_core::Caustics {
            time: self.time,
            surface_z: self.level,
            spacing: 22.,
            half_depth: 65.,
            color: [0.36, 0.65, 0.72],
        });
        if let Some(lights) = &mut frame.lights {
            lights.ambient = [0.35 - deep * 0.12, 0.64, 0.75];
            if let Some(sun) = &mut lights.sun {
                sun.color = [0.53, 0.91, 1.];
                sun.intensity = 0.65 - deep * 0.32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn slope_and_lower_boundary_match_the_rendered_box() {
        let mut p = super::super::slab(0., 0., 40., 8., 8., 12.);
        p.right[2] = 4.;
        p.up[2] = -2.;
        assert_eq!(surface(&p, [2., -2., 41.]), None);
        assert_eq!(surface(&p, [2., -2., 41.5]), Some(41.5));
        assert_eq!(surface(&p, [2., -2., 53.5]), Some(41.5));
        assert_eq!(surface(&p, [2., -2., 53.6]), None);
        assert_eq!(surface(&p, [5., 0., 42.]), None);
        assert_eq!(surface(&p, [0., -5., 42.]), None);
        let edge = super::super::slab(-5., 31., 87., 16., 12., 22.);
        assert_eq!(surface(&edge, [3., 25., 88.]), Some(87.));
        assert_eq!(surface(&ceiling(edge), [-5., 31., 86.9]), Some(86.77));
        assert!(surface(&ceiling(edge), [-5., 31., 87.2]).is_none());
        assert!(surface(&ceiling(p), [2., -2., 41.5]).is_none());
    }

    #[test]
    fn only_a_submerged_view_has_caustics_and_visibility_falls_with_depth() {
        use roxlap_render::{DirectionalLight, LightRig};
        let settings = roxlap_core::opticast::OpticastSettings::for_oracle_framebuffer(80, 60);
        let mut frame = FrameParams::new(&settings);
        frame.lights = Some(LightRig {
            sun: Some(DirectionalLight::default()),
            ..Default::default()
        });
        let water = Sheet {
            water: vec![(super::super::slab(0., 0., 12., 32., 32., 130.), 0)],
            foam: Vec::new(),
            time: 1.75,
        };
        assert!(water.immersion([0., 0., 11.]).is_none());
        assert!(frame.caustics.is_none());
        water.immersion([0., 0., 12.]).unwrap().light(&mut frame);
        let near = frame.fog_max_scan_dist;
        assert_eq!(frame.caustics.unwrap().time, 1.75);
        assert_eq!(frame.caustics.unwrap().surface_z, 12.);
        assert_eq!(near, 300);
        water.immersion([0., 0., 54.5]).unwrap().light(&mut frame);
        assert_eq!(frame.fog_max_scan_dist, 240);
        let lights = frame.lights.unwrap();
        assert!((lights.ambient[0] - 0.29).abs() < 0.001);
        assert!((lights.sun.unwrap().intensity - 0.49).abs() < 0.001);
        water.immersion([0., 0., 119.]).unwrap().light(&mut frame);
        assert_eq!(frame.fog_max_scan_dist, 180);
        assert!((frame.tint.unwrap().strength - 0.27).abs() < 0.001);
        assert!(frame.lights.unwrap().sun.unwrap().intensity > 0.3);
        assert_eq!(sunlit(0x10_20_30), 0x4b_87_96);
    }
}
