//! The view cutout: a cone from the eye to the focus that hides walls.

use glam::{IVec3, Vec3};

#[cfg(doc)]
use super::DdaEnv;

/// OC.0 — the view cutout as one grid's render pass consumes it, fully
/// derived by the facade each frame (stage OC; see
/// `FrameParams::view_cutout` in `roxlap-render`). A cell is hidden
/// iff ALL of: its CENTRE lies inside the view cone around the
/// eye→focus axis (the cone tapers across the feather band), its
/// eye distance is under the nearest character-column point's minus
/// [`margin`](Self::margin), and its grid-local z is above the focus
/// plane (`z < focus_z`, z-down) — walls between the camera and the
/// focus cut, the floor in front of the focus stays.
///
/// **Per-CELL, not per-pixel** (the OC.3 visual-pass round-2
/// redesign): the original rule gated each RAY by a screen-space
/// window, so a cell straddling the window edge rendered for the
/// outside pixels only — sub-cell fragments that read as ragged teeth
/// wherever the boundary crossed a floor or wall at a shallow angle.
/// Classifying whole cells by their centres makes the cut edge
/// cube-granular and spatially coherent, exactly like the CA clip's
/// edges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpuCutout {
    /// The focus point in this grid's local frame, **voxel units**
    /// (the same space the ray origin lives in).
    pub focus_local: [f32; 3],
    /// Tangent of the cone's OUTER half-angle (nothing is cut outside
    /// it). The facade derives it from the keyhole's pixel radius and
    /// the frame's focal length (`radius_px / hz`), so it still means
    /// "a screen circle of ~radius_px around the projected focus".
    pub tan_outer: f32,
    /// Tangent of the full-reveal INNER half-angle
    /// (`(radius − feather)/hz`): between the two the reveal distance
    /// tapers linearly to zero, closing the keyhole into a smooth
    /// funnel. `== tan_outer` gives a hard edge.
    pub tan_inner: f32,
    /// How far short of the character COLUMN the reveal stops, in this
    /// grid's **voxel units** (world units `/vws`). The reveal surface
    /// hugs the column — the vertical segment at the focus xy between
    /// the focus plane ([`Self::focus_z`], the feet) and its mirror
    /// above the focus (the head): a cell is hidden while its eye
    /// distance is under the eye distance of the NEAREST column point
    /// at the cell's own height, minus this margin. A fixed
    /// eye-distance sphere through the focus (the previous rule) kept
    /// waist-down stumps of any obstacle the character stood right
    /// behind — below-chest cells in front sit FARTHER from an
    /// elevated eye than the chest itself.
    pub margin: f32,
    /// Grid-local **absolute** voxel z of the focus plane (mip-0,
    /// z-down, spanning stacked chz chunks — the same space as
    /// [`Self::z_clip`](DdaEnv::z_clip)); cells with `z < focus_z`
    /// qualify for hiding. At mip N the compare uses `focus_z >> mip`
    /// (arithmetic shift = floor), the CA.1 formula. This is the
    /// FIRST, cheap gate in the hit branch: `i32::MIN`-like sentinels
    /// keep the disabled cost at one never-true compare.
    pub focus_z: i32,
}

/// [`CpuCutout`] prepared for the eye position of a terrain pass.
pub(super) struct Keyhole {
    cutout: CpuCutout,
    eye: Vec3,
    /// Cone axis: unit vector from the eye to the focus.
    axis: Vec3,
    /// The focus plane in mip-cells.
    plane_z: i32,
}

impl Keyhole {
    pub(super) fn new(cutout: CpuCutout, eye: [f32; 3], mip: u32) -> Self {
        let eye = Vec3::from(eye);
        let to_focus = Vec3::from(cutout.focus_local) - eye;
        let len = to_focus.length();
        Self {
            cutout,
            eye,
            // A focus at the eye cuts nothing (the facade's margin fold
            // prevents it anyway).
            axis: if len > 1e-6 {
                to_focus / len
            } else {
                Vec3::ZERO
            },
            // `>> mip` floors, same as the GPU kernel (OC.2 parity gate).
            plane_z: cutout.focus_z >> mip,
        }
    }

    /// Whether solid `cell` reads as air: it is above the focus plane, and its
    /// centre is inside the tapered cone and closer than the character column.
    /// Decided per cell, so cubes are cut whole.
    #[inline]
    pub(super) fn hides(&self, cell: [i32; 3], cell_size: f32) -> bool {
        // Cheap test first: the cone costs two square roots.
        if cell[2] >= self.plane_z {
            return false;
        }
        let c = &self.cutout;
        let center = (IVec3::from(cell).as_vec3() + 0.5) * cell_size;
        let d = center - self.eye;
        let along = d.dot(self.axis);
        if along <= 0.0 {
            return false; // behind the eye
        }
        let d2 = d.length_squared();
        let tan_c = ((d2 - along * along).max(0.0)).sqrt() / along;
        // Radial taper: full reveal inside the inner cone, linear to zero at
        // the outer cone (a hard edge when the two coincide — the
        // subnormal-free max keeps the degenerate division finite).
        let s = ((c.tan_outer - tan_c) / (c.tan_outer - c.tan_inner).max(f32::MIN_POSITIVE))
            .clamp(0.0, 1.0);
        // Column-hugging reveal (see [`CpuCutout::margin`]): reference = the
        // nearest character-column point at the cell's own height — the plane
        // z (feet) mirrored around the focus gives the column top (head).
        let plane = c.focus_z as f32;
        let top = 2.0 * c.focus_local[2] - plane;
        let rz = center.z.clamp(top.min(plane), top.max(plane));
        let column = Vec3::from(c.focus_local).with_z(rz);
        let ref_dist = (column - self.eye).length();
        d2.sqrt() < (ref_dist - c.margin).max(0.0) * s
    }
}
