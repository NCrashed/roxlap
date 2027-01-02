//! A continuous surface shared by the terraced and editable channels.
use crate::pool::Pool;
/// Height reference for the demo water surfaces. Grid Z increases downwards.
pub const FLOOR: i32 = 180;
use roxlap_render::{DynSpriteTransform as Pose, Material, Rgb, SceneRenderer};
/// Render thin flowing films too, fading the last few quanta into the rock.
pub const MIN: f32 = 0.0005;

/// Map a shallow wet film to partial surface opacity.
#[must_use]
pub fn coverage(amount: f32) -> f32 {
    ((amount - MIN) / 0.003).clamp(0., 1.)
}

// A plane through the four edge midpoints plus the signed corner deviation.
/// A water column with a free surface shared by adjacent patches.
pub struct Patch {
    size: [f32; 2],
    x: f32,
    y: f32,
    /// Height above the reference floor at the foot of the column.
    pub ground: f32,
    /// Depth at the midpoint of the negative Y edge.
    pub rear: f32,
    /// Depth at the midpoint of the positive Y edge.
    pub front: f32,
    across: f32,
    twist: f32,
}

impl Patch {
    /// Build from a bottom centre, cell width and depths in row order, all in world units.
    #[must_use]
    pub fn from_corners(center: [f32; 3], size: f32, depths: [[f32; 2]; 2]) -> Self {
        Self::from_rect(center, [size; 2], depths)
    }

    /// Like [Self::from_corners] with independent X and Y spans.
    #[must_use]
    pub fn from_rect(
        [x, y, ground]: [f32; 3],
        size: [f32; 2],
        [[nw, ne], [sw, se]]: [[f32; 2]; 2],
    ) -> Self {
        let twist = ((nw - ne) - (sw - se)) * 0.25;
        Self {
            x,
            y,
            ground,
            size,
            rear: f32::midpoint(nw, ne),
            front: f32::midpoint(sw, se),
            across: f32::midpoint(nw - ne, sw - se),
            // Leave effectively planar water and translucent films as one face.
            twist: if twist.abs() < 0.02 { 0. } else { twist },
        }
    }

    fn depth(&self) -> f32 {
        f32::midpoint(self.rear, self.front)
    }

    fn scale(&self) -> f32 {
        f32::midpoint(self.size[0], self.size[1])
    }

    fn glint(&self) -> Pose {
        let h = self.height();
        let mut glint = self.layer(h, h + 0.12 * (self.scale() / 6.));
        glint.right = glint.right.map(|v| v * (4. / 6.));
        glint.up = glint.up.map(|v| v * (0.7 / 6.));
        glint
    }

    // Pigment depends only on water depth. Per-cell phase is for glints.
    fn tint(&self) -> Rgb {
        let shallow = (1. / (1. + self.depth() / self.scale() * 0.57)).sqrt();
        let channel = |v: f32| v as u32;
        Rgb((channel(5. + 28. * shallow) << 16)
            | (channel(99. + 110. * shallow) << 8)
            | channel(164. + 50. * shallow))
    }

    fn height(&self) -> f32 {
        self.ground + self.depth() - self.twist.abs()
    }

    // The upper envelope of two sheared voxels is a pair of triangles.
    // They meet along the lower diagonal and hit all four corner heights.
    // Extend the skins down to the single, unsplit volume underneath.
    /// Cover the volume with one or two sheared surface sprites.
    pub fn skins(&self, width: f32) -> impl Iterator<Item = Pose> {
        let h = self.height();
        let delta = 2. * self.twist;
        let mut a = self.layer(h - width - delta.abs(), h);
        let mut b = a;
        a.right[2] += delta;
        a.up[2] += delta.abs();
        b.right[2] -= delta;
        b.up[2] -= delta.abs();
        std::iter::once(a).chain((delta != 0.).then_some(b))
    }

    /// Span the patch between two heights above the reference floor.
    #[must_use]
    pub fn layer(&self, lo: f32, hi: f32) -> Pose {
        let mut p = Pose {
            pos: [self.x, self.y, FLOOR as f32 - f32::midpoint(lo, hi)],
            ..Pose::default()
        };
        p.right[0] = self.size[0];
        p.up[1] = self.size[1];
        p.forward[2] = hi - lo;
        p.right[2] = self.across;
        p.up[2] = self.rear - self.front;
        p
    }
}

/// Reusable water, surface, film and foam sprites for a demo scene.
pub struct Pond {
    body: Pool,
    skin: Pool,
    film: Pool,
    /// Additional spray and glints with independent surface opacity.
    pub foam: Pool,
}
impl Pond {
    /// Create the shared water models and register materials 3, 5 and 6.
    pub fn new(r: &mut SceneRenderer) -> Self {
        Self {
            body: Pool::medium(r, 0x08_77_b8, 3, 44),
            skin: Pool::new(r, [1; 3], 0xff_ff_ff),
            film: Pool::medium(r, 0xff_ff_ff, 6, 255),
            foam: Pool::layered(r, 0xcf_ff_f8, 5, Material::alpha_blend(255)),
        }
    }
    /// Use the same models for an independently updated region.
    #[must_use]
    pub fn empty_like(&self) -> Self {
        Self {
            body: self.body.empty_like(),
            skin: self.skin.empty_like(),
            film: self.film.empty_like(),
            foam: self.foam.empty_like(),
        }
    }
    /// Recycle or remove unused instances after the final patch.
    pub fn finish(&mut self, r: &mut SceneRenderer) {
        for pool in [
            &mut self.body,
            &mut self.skin,
            &mut self.film,
            &mut self.foam,
        ] {
            pool.finish(r);
        }
    }
    /// Submit one wet patch with a glint strength from zero to one.
    pub fn draw(&mut self, r: &mut SceneRenderer, p: &Patch, shine: f32) {
        let depth = p.depth();
        let h = p.height();
        let width = (depth * 0.1).min(0.27);
        let low = p.ground - f32::midpoint((p.rear - p.front).abs(), p.across.abs());
        // A ray may cross several boxes along a film. Integrating distance
        // avoids paying a surface alpha a second time at every cell edge.
        if depth < 0.08 {
            let id = self.film.put(r, p.layer(low, h), 255);
            r.set_sprite_instance_tint(id, p.tint());
            return;
        }
        self.body.put(r, p.layer(low, h - width), 201);
        self.skin(r, p, shine, p.tint(), width);
    }
    /// An opaque suspension across the whole depth of a shallow bed.
    /// No second volume is needed underneath this surface.
    pub fn draw_suspension(&mut self, r: &mut SceneRenderer, p: &Patch, shine: f32, tint: Rgb) {
        self.skin(r, p, shine, tint, p.depth());
    }
    fn skin(&mut self, r: &mut SceneRenderer, p: &Patch, shine: f32, tint: Rgb, width: f32) {
        for face in p.skins(width) {
            let id = self.skin.put(r, face, 255);
            r.set_sprite_instance_tint(id, tint);
        }
        if shine > 0. {
            self.foam.put(r, p.glint(), (205. * shine) as u8);
        }
    }
}

/// Group adjacent wet layers from the bottom up, retaining exact volume.
pub fn wet_runs(column: &[u32], minimum: u32, mut emit: impl FnMut(usize, u32)) {
    let wet = |n: u32| n >= minimum;
    let mut bottom = 0;
    for run in column.chunk_by(|&a, &b| wet(a) == wet(b)) {
        if wet(run[0]) {
            emit(bottom, run.iter().sum());
        }
        bottom += run.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_water_has_one_colour_across_the_whole_pool() {
        let colour = |x, y| Patch::from_corners([x, y, 20.], 4., [[2.; 2]; 2]).tint();
        for x in 0..10 {
            for y in 0..12 {
                assert_eq!(colour(4. * x as f32, 4. * y as f32), colour(0., 0.));
            }
        }
        let deep = Patch::from_corners([0.; 3], 4., [[12.; 2]; 2]);
        assert_ne!(deep.tint(), colour(0., 0.));
    }

    #[test]
    fn a_rectangular_patch_keeps_its_tint_when_rotated_and_its_glint_on_the_slope() {
        let p = Patch::from_rect([1., 2., 3.], [4., 8.], [[1., 2.], [2., 3.]]);
        let rotated = Patch::from_rect([1., 2., 3.], [8., 4.], [[2., 1.], [3., 2.]]);
        assert_eq!(p.tint(), rotated.tint());
        assert_eq!(p.tint(), Rgb(0x1e_c7_d1));
        let g = p.glint();
        assert_eq!(g.pos, [1., 2., FLOOR as f32 - 5.06]);
        assert!((g.forward[2] - 0.12).abs() < 0.00001);
        let small = Patch::from_corners([0.; 3], 3., [[1.; 2]; 2]);
        assert!((small.glint().forward[2] - 0.06).abs() < 0.00001);
        assert_eq!(g.right, [4. * (4. / 6.), 0., -4. / 6.]);
        assert_eq!(g.up, [0., 8. * (0.7 / 6.), -0.7 / 6.]);
    }
}
