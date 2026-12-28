//! Shading of single surfaces.

use std::cell::Cell;

use super::*;
use crate::dda::shade::{cel_band, shade_lit_cpu};

#[test]
fn cel_band_quantizes_and_collapses() {
    // Two distinct factors round to the same band at bands=2.
    assert_eq!(cel_band(0.8, 2), cel_band(0.9, 2));
    assert!((cel_band(0.8, 2) - 1.0).abs() < 1e-6);
    // ...but a low factor lands on a different band.
    assert_ne!(cel_band(0.3, 2), cel_band(0.8, 2));
}

#[test]
fn caustics_follow_the_world_across_voxel_frames() {
    use glam::{Affine3A, Quat, Vec3};
    let field = crate::Caustics {
        surface_z: 40.0,
        spacing: 23.0,
        time: 23.0,
        half_depth: 120.0,
        color: [0.0, 0.5, 1.0],
    };
    let draw = |basis: Affine3A, p: Vec3, n: Vec3| {
        let rig = CpuLights {
            enabled: true,
            caustics: Some((field, basis)),
            ..CpuLights::default()
        };
        shade_dynamic(Vec3::splat(0.6), 1.0, n, p, 1.5, &rig, None)
    };
    let origin = Vec3::new(74.0, 20.0, 62.0);
    let grid = Affine3A::from_scale_rotation_translation(
        Vec3::splat(2.0),
        Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
        origin,
    );
    let mut lit = 0;
    for i in 0_i16..64 {
        let p = Vec3::X * f32::from(i);
        let world = draw(Affine3A::IDENTITY, origin + p * 2.0, Vec3::NEG_Z);
        assert_eq!(draw(grid, p, Vec3::NEG_Y), world);
        assert_eq!(world & 0x00ff_0000, 0);
        lit += i32::from(world & 0xff > 24);
    }
    assert!(lit > 0);
}

#[test]
fn shade_lit_cpu_sun_lights_by_facing() {
    // Grey voxel (brightness 0x80 = full ambient). Floor top face: hit via
    // a +z step (axis 2) ⇒ normal points up (-z).
    let color = 0x80_80_80_80;
    let step = [0, 0, 1];
    let base = CpuLights {
        enabled: true,
        sun: true,
        sun_color: [1.0; 3],
        sun_intensity: 1.0,
        ambient: [0.2; 3],
        ..CpuLights::default()
    };
    let facing = CpuLights {
        sun_dir: [0.0, 0.0, -1.0],
        ..base
    }; // toward sun = up
    let back = CpuLights {
        sun_dir: [0.0, 0.0, 1.0],
        ..base
    }; // sun below the face
    let lit = shade_lit_cpu(color, 0, 2, step, [0, 0, 0], 1.0, &facing, None);
    let dark = shade_lit_cpu(color, 0, 2, step, [0, 0, 0], 1.0, &back, None);
    assert!(
        lum(lit) > lum(dark),
        "sun facing the surface must brighten it: {lit:#08x} vs {dark:#08x}",
    );
}

#[test]
fn shade_dynamic_spot_cone_masks_off_axis() {
    // Surface at the origin, up-facing normal (-z, voxlap z-down); a light
    // 10 units "above" it (at -z). No ambient/AO ⇒ only the light shows.
    let albedo = Vec3::splat(0.5);
    let n = Vec3::NEG_Z;
    let sample = Vec3::ZERO;
    let inner = 10.0f32.to_radians().cos();
    let outer = 15.0f32.to_radians().cos();
    let shade = |spot_dir: [f32; 3], cos_inner: f32, cos_outer: f32| {
        let pts = [CpuPointLight {
            pos: [0.0, 0.0, -10.0],
            color: [1.0; 3],
            intensity: 1.0,
            radius: 64.0,
            casts_shadow: false,
            spot_dir,
            cos_inner,
            cos_outer,
        }];
        let l = CpuLights {
            enabled: true,
            ambient: [0.0; 3],
            points: &pts,
            ..CpuLights::default()
        };
        shade_dynamic(albedo, 0.0, n, sample, 1.5, &l, None)
    };
    // A pure point light (cos_outer = -1) ignores the axis entirely.
    let point = shade([0.0, 0.0, 1.0], -1.0, -1.0);
    // A spot whose axis shines straight down onto the surface (on-axis).
    let on_axis = shade([0.0, 0.0, 1.0], inner, outer);
    // Same spot aimed sideways ⇒ the surface is outside the cone.
    let off_axis = shade([1.0, 0.0, 0.0], inner, outer);

    // On-axis (cd == 1) is fully inside the cone ⇒ identical to a point.
    assert_eq!(
        on_axis, point,
        "on-axis spot must equal the point light: {on_axis:#08x} vs {point:#08x}",
    );
    // Off-axis is masked to zero ⇒ only the (zero) ambient remains.
    assert!(
        lum(on_axis) > lum(off_axis),
        "off-axis spot must be darker: {on_axis:#08x} vs {off_axis:#08x}",
    );
    assert_eq!(lum(off_axis), 0, "off-cone spot contributes nothing");
}

#[test]
fn shade_lit_cpu_cel_terraces_sun() {
    // Two sun elevations with distinct N·L (0.8 / 0.9) collapse to one
    // band at bands=2 ⇒ identical stylized colour; smooth (bands=0) differs.
    let color = 0x80_80_80_80;
    let step = [0, 0, 1];
    let mk = |zc: f32, bands: u32| {
        let n = (1.0f32 - zc * zc).sqrt();
        CpuLights {
            enabled: true,
            sun: true,
            sun_dir: [n, 0.0, -zc], // ndl on the up face = zc
            sun_color: [1.0; 3],
            sun_intensity: 1.0,
            ambient: [0.1; 3],
            bands,
            ..CpuLights::default()
        }
    };
    let smooth_a = shade_lit_cpu(color, 0, 2, step, [0, 0, 0], 1.0, &mk(0.8, 0), None);
    let smooth_b = shade_lit_cpu(color, 0, 2, step, [0, 0, 0], 1.0, &mk(0.9, 0), None);
    assert_ne!(smooth_a, smooth_b, "smooth diffuse must vary with N·L");
    let cel_a = shade_lit_cpu(color, 0, 2, step, [0, 0, 0], 1.0, &mk(0.8, 2), None);
    let cel_b = shade_lit_cpu(color, 0, 2, step, [0, 0, 0], 1.0, &mk(0.9, 2), None);
    assert_eq!(
        cel_a, cel_b,
        "cel banding must terrace both N·L to one level"
    );
}

/// CPU.2 — the shadow application math (independent of the march): an
/// occluded sun-lit sample keeps only `1 - shadow_strength` of the sun
/// key, and `shadow_strength == 0` makes shadows invisible.
#[test]
fn shade_dynamic_sun_shadow_darkens() {
    struct Mock(bool);
    impl ShadowTester for Mock {
        fn occluded(&self, _: Vec3, _: Vec3, _: f32) -> bool {
            self.0
        }
    }
    let l = CpuLights {
        enabled: true,
        sun: true,
        sun_dir: [0.0, 0.0, -1.0], // up = toward the sun
        sun_color: [1.0; 3],
        sun_intensity: 1.0,
        sun_casts_shadow: true,
        ambient: [0.2; 3],
        shadow_strength: 0.7,
        shadow_bias: 1.5,
        shadow_max_dist: 64.0,
        ..CpuLights::default()
    };
    let albedo = Vec3::splat(0.8);
    let n = Vec3::NEG_Z; // up face, faces the sun
    let s = Vec3::splat(0.5);
    let lit = shade_dynamic(albedo, 1.0, n, s, 1.5, &l, Some(&Mock(false)));
    let shadowed = shade_dynamic(albedo, 1.0, n, s, 1.5, &l, Some(&Mock(true)));
    assert!(
        lum(shadowed) < lum(lit),
        "an occluded sun face must darken: shadowed={shadowed:#08x} lit={lit:#08x}",
    );
    // strength 0 ⇒ no visible shadow even when occluded.
    let l0 = CpuLights {
        shadow_strength: 0.0,
        ..l
    };
    assert_eq!(
        shade_dynamic(albedo, 1.0, n, s, 1.5, &l0, Some(&Mock(true))),
        shade_dynamic(albedo, 1.0, n, s, 1.5, &l0, Some(&Mock(false))),
        "shadow_strength 0 ⇒ shadows invisible",
    );
}

/// Remembers the shadow ray it was asked about; nothing is in shadow.
struct RecordRay(Cell<Option<(Vec3, Vec3, f32)>>);

impl ShadowTester for RecordRay {
    fn occluded(&self, origin: Vec3, dir: Vec3, max_t: f32) -> bool {
        self.0.set(Some((origin, dir, max_t)));
        false
    }
}

/// A point light's shadow ray ends at the light, so what is behind the
/// light (the ceiling a lamp hangs from) casts no shadow.
#[test]
fn point_shadow_ray_ends_at_the_light() {
    let light = CpuPointLight {
        pos: [6.0, 3.0, -7.0],
        color: [1.0; 3],
        intensity: 1.0,
        radius: 50.0,
        casts_shadow: true,
        spot_dir: [0.0; 3],
        cos_inner: -1.0,
        cos_outer: -1.0,
    };
    let rig = CpuLights {
        enabled: true,
        points: &[light],
        shadow_strength: 1.0,
        shadow_bias: 1.5,
        ..CpuLights::default()
    };
    let ray = RecordRay(Cell::new(None));
    let floor = 0x80_80_80_80;
    shade_lit_cpu(floor, 0, 2, [0, 0, 1], [0; 3], 1.0, &rig, Some(&ray));
    let (origin, dir, max_t) = ray.0.get().expect("the light reaches the floor");
    let miss = (origin + dir * max_t).distance(light.pos.into());
    assert!(miss < 1e-3, "ray ends {miss} away from the light");
}

/// A wall on the side of the grid's box faces outwards, not up.
#[test]
fn wall_on_the_grid_side_is_lit_from_the_side() {
    let wall = |_, _, z| (z >= 20).then_some(VoxColor(0x80_80_80_80));
    let vxl = roxlap_formats::vxl::Vxl::from_dense(32, wall);
    let grid = GridView::from_single_vxl(&vxl);
    let cam = Camera {
        pos: [-10.0, 16.0, 100.0],
        right: [0.0, -1.0, 0.0],
        down: [0.0, 0.0, 1.0],
        forward: [1.0, 0.0, 0.0],
    };
    let centre = |sun_dir, side_shades| {
        let env = DdaEnv {
            side_shades,
            lights: CpuLights {
                enabled: true,
                sun: true,
                sun_dir,
                sun_color: [1.0; 3],
                sun_intensity: 1.0,
                ambient: [0.25; 3],
                ..CpuLights::default()
            },
            ..DdaEnv::default()
        };
        lum(render_brickmap_env(grid, &cam, 32, 32, &env).0[16 * 32 + 16])
    };
    let from_side = centre([-1.0, 0.0, 0.0], [0; 6]);
    let from_above = centre([0.0, 0.0, -1.0], [0; 6]);
    assert!(from_side > 2 * from_above, "{from_side} vs {from_above}");
    let shaded = centre([0.0, 0.0, -1.0], [64, 0, 0, 0, 0, 0]);
    assert!(
        shaded < from_above,
        "x- side shade: {shaded} vs {from_above}"
    );
}

/// DDA.5: distance fog blends a hit toward the fog colour. A far
/// floor pixel is closer to the fog colour than a near one.
#[test]
fn distance_fog_blends_toward_fog_color() {
    let vxl = roxlap_formats::vxl::Vxl::from_dense(64, |_, _, z| {
        (z >= 40).then_some(VoxColor(0x80_FF_FF_FF))
    });
    let grid = GridView::from_single_vxl(&vxl);
    let cam = Camera {
        pos: [32.0, 2.0, 38.0],
        right: [1.0, 0.0, 0.0],
        down: [0.0, 0.0, 1.0],
        forward: [0.0, 1.0, 0.0],
    };
    let env = DdaEnv {
        fog_color: 0x00_00_00_00, // black fog → distance darkens
        fog_max_dist: 64.0,
        ..DdaEnv::default()
    };
    let (w, h) = (64u32, 64u32);
    let (fog, _) = render_brickmap_env(grid, &cam, w, h, &env);
    let (nofog, zb) = render_brickmap(grid, &cam, w, h);
    let (idx, depth) = zb.iter().enumerate().filter(|(_, z)| z.is_finite()).fold(
        (0usize, 0.0f32),
        |acc, (i, &z)| {
            if z > acc.1 { (i, z) } else { acc }
        },
    );
    assert!(depth > 20.0, "need a deep pixel to test fog (got {depth})");
    assert!(
        lum(fog[idx]) < lum(nofog[idx]),
        "fogged pixel {:08x} not darker than {:08x}",
        fog[idx],
        nofog[idx]
    );
}

/// DDA.5: side shading darkens the hit face by its `side_shades`
/// entry. A top-facing floor (ray crosses +z to enter) gets the
/// `z-` face reduction (index 4).
#[test]
fn side_shades_darken_hit_face() {
    let vxl = roxlap_formats::vxl::Vxl::from_dense(16, |_, _, z| {
        (z >= 8).then_some(VoxColor(0x80_FF_FF_FF))
    });
    let grid = GridView::from_single_vxl(&vxl);
    let cam = cam_down([8.0, 8.0, 2.0]);
    let centre = 16 * 32 + 16;
    let (plain, _) = render_brickmap(grid, &cam, 32, 32);
    let env = DdaEnv {
        side_shades: [0, 0, 0, 0, 0x40, 0],
        ..DdaEnv::default()
    };
    let (shaded, _) = render_brickmap_env(grid, &cam, 32, 32, &env);
    assert!(
        lum(shaded[centre]) < lum(plain[centre]),
        "side-shaded face {:08x} not darker than {:08x}",
        shaded[centre],
        plain[centre]
    );
}

/// DDA.5: a voxel's baked brightness byte darkens its colour. A
/// half-bright voxel (`a = 0x40`) renders at roughly half RGB; a
/// full-bright one (`a = 0x80`) is unchanged.
#[test]
fn baked_brightness_darkens_color() {
    // Half brightness: alpha 0x40 (64/128). White RGB → ~mid grey.
    let dim = roxlap_formats::vxl::Vxl::from_dense(16, |_, _, z| {
        (z >= 8).then_some(VoxColor(0x40_FF_FF_FF))
    });
    let grid = GridView::from_single_vxl(&dim);
    let cam = cam_down([8.0, 8.0, 2.0]);
    let (fb, _) = render_brickmap(grid, &cam, 32, 32);
    let centre = 16 * 32 + 16;
    // 0xFF * 64 >> 7 = 127 per channel; alpha normalised to 0x80.
    assert_eq!(fb[centre], 0x80_7F_7F_7F, "got {:08x}", fb[centre]);

    // Full brightness passes RGB through unchanged.
    let full = roxlap_formats::vxl::Vxl::from_dense(16, |_, _, z| {
        (z >= 8).then_some(VoxColor(0x80_FF_FF_FF))
    });
    let gridf = GridView::from_single_vxl(&full);
    let (fbf, _) = render_brickmap(gridf, &cam, 32, 32);
    assert_eq!(fbf[centre], 0x80_FF_FF_FF, "got {:08x}", fbf[centre]);
}

/// Nothing shades a lone cube, so with shadows on, which lights each face
/// once, it must look as it does without. Its edge voxels show faces that
/// are lit differently.
#[test]
fn faces_of_one_voxel_keep_their_own_light() {
    let cube = |v: u32| (12..20).contains(&v);
    let vxl = roxlap_formats::vxl::Vxl::from_dense(32, |x, y, z| {
        (cube(x) && cube(y) && cube(z)).then_some(VoxColor(0x80_80_80_80))
    });
    let grid = GridView::from_single_vxl(&vxl);
    // From above one corner, looking along the cube's diagonal.
    let forward = DVec3::ONE.normalize();
    let right = DVec3::new(-1.0, 1.0, 0.0).normalize();
    let cam = Camera {
        pos: (DVec3::splat(16.0) - forward * 14.0).to_array(),
        right: right.to_array(),
        down: forward.cross(right).to_array(),
        forward: forward.to_array(),
    };
    let render = |sun_casts_shadow| {
        let lights = CpuLights {
            enabled: true,
            sun: true,
            sun_dir: [-0.36, -0.48, -0.8],
            sun_color: [1.0; 3],
            sun_intensity: 1.0,
            sun_casts_shadow,
            shadow_strength: 1.0,
            shadow_bias: 1.5,
            shadow_max_dist: 64.0,
            ..CpuLights::default()
        };
        let env = DdaEnv {
            lights,
            ..DdaEnv::default()
        };
        render_brickmap_env(grid, &cam, 96, 96, &env).0
    };
    let lit = render(false);
    let colors: std::collections::HashSet<_> = lit.iter().collect();
    assert_eq!(colors.len(), 4, "three faces and the background");
    assert_eq!(render(true), lit);
}
