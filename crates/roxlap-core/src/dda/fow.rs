//! Fog of war, as the renderer sees it: a verdict per voxel hit.

use glam::{IVec3, Vec3};

#[cfg(doc)]
use super::CpuLights;
use crate::color::{brightness, channels, pack};

/// FW.2 — how one hit cell is shown, from its fog-of-war state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FowVerdict {
    /// The observer never saw this cell — treat it as air (the marcher
    /// continues past it, so within-chunk unseen geometry the twin
    /// copied for a neighbour cell stays hidden).
    Hide,
    /// The observer knows this cell — shade and show it.
    Show {
        /// Whether the dynamic-light rig runs. `false` = the frozen
        /// BAKED look only (memory / heard: a live torch must not
        /// relight a remembered room).
        dynamic: bool,
        /// Brightness multiplier `0..=1` (the smooth FOV-edge / memory
        /// taper). `1.0` = full.
        dim: f32,
        /// Desaturation `0..=1`, lerp of RGB toward luma (cold memory).
        /// `0.0` = full colour.
        desaturate: f32,
    },
}

impl FowVerdict {
    /// `Show { dynamic: true, dim: 1, desaturate: 0 }` — a fully-visible
    /// cell rendered exactly as with no fog (the byte-identity anchor).
    pub const LIVE: Self = Self::Show {
        dynamic: true,
        dim: 1.0,
        desaturate: 0.0,
    };
}

/// FW.2 — per-cell fog-of-war classifier the DDA consults at each hit.
/// Implemented in `roxlap-scene` over a `FogOfWar` mask + the render
/// styling; kept as a trait here so `roxlap-core` needs no dependency
/// on the scene graph (mirrors how [`CpuLights`] borrows scene-built
/// data). [`Self::verdict`] is called once per resolved hit, unless
/// [`Self::accepts_air`] says otherwise.
///
/// `Send + Sync`: the per-tile DDA render fans out over rayon, so the
/// borrowed styler is shared across worker threads (read-only).
pub trait FowStyler: Send + Sync {
    /// Verdict for a hit at grid-local **mip-0** voxel `(x, y, z)`.
    fn verdict(&self, x: i32, y: i32, z: i32) -> FowVerdict;

    /// Whether primary rays may ask for the verdict of a cell before they
    /// know that it holds a voxel. That saves looking up the colours of
    /// hidden voxels, but calls [`Self::verdict`] for air too.
    fn accepts_air(&self) -> bool {
        false
    }
}

/// FW.2 — apply a [`FowVerdict::Show`]'s dim + desaturate to a shaded
/// ARGB colour (high byte preserved). Identity when `dim == 1` and
/// `desaturate == 0`, so a fully-visible cell is bit-exact.
#[must_use]
pub fn fow_style(color: u32, dim: f32, desaturate: f32) -> u32 {
    if dim == 1.0 && desaturate == 0.0 {
        return color;
    }
    let rgb = channels(color).as_vec3();
    let luma = rgb.dot(Vec3::new(0.299, 0.587, 0.114));
    let styled = (rgb + (luma - rgb) * desaturate) * dim;
    let styled = styled.clamp(Vec3::ZERO, Vec3::splat(255.0));
    pack(brightness(color), styled.as_uvec3())
}

/// Fog-of-war verdict for a mip-cell, looked up at the mip-0 voxel in its
/// centre. The low corner would let a coarse cell straddling a deck ceiling
/// classify as out of band, and pop Visible cells with an Unseen corner.
#[inline]
pub(super) fn fow_verdict_at(styler: &dyn FowStyler, cell: [i32; 3], mip: u32) -> FowVerdict {
    let v = (IVec3::from(cell) << mip) + ((1 << mip) >> 1);
    styler.verdict(v.x, v.y, v.z)
}
