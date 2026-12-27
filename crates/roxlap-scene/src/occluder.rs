//! XS.1 — a world-space scene occlusion oracle for cross-grid (and, in
//! XS.2, cross-sprite) hard shadows.
//!
//! Dynamic-lighting shadow rays on the CPU were single-grid: a hit in grid
//! A could only be shadowed by grid A's own voxels (`dda::SamplerShadow`).
//! [`SceneOccluder`] lifts the test to **world space** over every grid in the
//! scene: given a world-space shadow ray it transforms the ray into each
//! grid's local frame and marches that grid's voxels, returning `true` on the
//! first solid hit. The CPU DDA reaches it through
//! [`roxlap_core::DdaEnv::world_shadow`] (a [`roxlap_core::WorldOccluder`]
//! trait object) + the current grid's local→world transform, so a sun /
//! point-light ray that leaves the hit grid keeps testing the rest of the
//! scene — the ship drops a shadow on the ground, etc.
//!
//! Built once per frame, borrowing the scene immutably (it coexists with the
//! immutable render pass). Only constructed when shadows are actually active,
//! so the no-shadow path allocates nothing.

use glam::{DQuat, DVec3, IVec3, Vec3};
use roxlap_core::dda::{FowStyler, FowVerdict};
use roxlap_core::{BrickMap, GridView, ShadowCell, WorldOccluder, shadow_ray_blocked};

use crate::{CHUNK_SIZE_XY, Grid, Scene, voxel_split};

/// Safety cap on a shadow ray's voxel steps within one grid (the `max_t` /
/// AABB bound is the real limit; this only backstops a degenerate ray).
const SHADOW_MAX_STEPS: u32 = 4096;

/// `log2` of the biggest cube that fits in a chunk.
const CHUNK_BOX: u32 = CHUNK_SIZE_XY.trailing_zeros();

/// One grid's contribution to the scene occluder: an immutable borrow plus
/// the cached world→local transform and the grid-local voxel box (so a ray
/// that never enters the grid is rejected without marching).
struct GridOcc<'a> {
    grid: &'a Grid,
    /// Grid world origin.
    origin: DVec3,
    /// World→grid-local rotation (the inverse of the grid's rotation).
    rot_inv: DQuat,
    /// World units per voxel.
    vws: f32,
    /// Voxel box `lo..hi` covering every chunk, minus what the cutaway hides.
    bounds: (IVec3, IVec3),
    /// FW.2 review #1 — this grid's fog-of-war styler, if it is the
    /// twin. A solid cell the observer never saw (`Hide`) must not block
    /// a shadow ray, or its silhouette leaks as a shadow shape on visible
    /// geometry. `None` = ordinary grid, every solid cell occludes.
    fow: Option<crate::fow::FowRender<'a>>,
}

/// World-space scene occlusion oracle (see module docs).
pub struct SceneOccluder<'a> {
    grids: Vec<GridOcc<'a>>,
}

impl<'a> SceneOccluder<'a> {
    /// Build the occluder over every materialised grid in `scene`. Cheap:
    /// per grid it walks the chunk keys once for the AABB (the same cost the
    /// render loop's `grid_bounds` early-out already pays).
    #[must_use]
    pub fn build(scene: &'a Scene, fow: Option<(crate::GridId, &'a crate::FogOfWar)>) -> Self {
        let mut grids = Vec::new();
        // FW.1 — same filter as the primary render: the real fog-of-war
        // grid (`render_excluded`) casts no shadow (a shadow from unseen
        // geometry is an information leak); its known twin, being drawn,
        // casts normally.
        for (id, grid) in scene.render_grids() {
            if let Some((lo, hi)) = grid.voxel_bounds() {
                let (mut lo, hi) = (lo.as_ivec3(), hi.as_ivec3());
                // CA.2 — cutaway: everything above the clip plane
                // (`z < z_clip`, z-down) is air to the renderer, so
                // shadow rays must not be blocked by it either
                // ("world as if removed"). Raising the occluder box
                // floor to the plane makes the march skip the hidden
                // band entirely; each grid applies its OWN clip, so a
                // clipped ship stops casting onto the ground while the
                // unclipped ground keeps shadowing normally. A fully
                // hidden grid stops casting altogether.
                if let Some(zc) = grid.z_clip {
                    lo.z = lo.z.max(zc);
                    if lo.z >= hi.z {
                        continue;
                    }
                }
                // FW.2 review #1 — the twin's shadow occlusion is
                // fog-filtered: only geometry the observer knows blocks
                // light (Hidden cells the chunk-granular copy dragged in
                // stay invisible, shadow included).
                let fow = fow
                    .filter(|(fid, _)| *fid == id)
                    .map(|(_, f)| crate::fow::FowRender::new(f));
                grids.push(GridOcc {
                    grid,
                    origin: grid.transform.origin,
                    rot_inv: grid.transform.rotation.inverse(),
                    vws: grid.transform.voxel_world_size as f32,
                    bounds: (lo, hi),
                    fow,
                });
            }
        }
        Self { grids }
    }

    /// Whether the occluder holds anything (an empty scene casts no shadows).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.grids.is_empty()
    }
}

impl WorldOccluder for SceneOccluder<'_> {
    fn occluded_world(&self, origin: DVec3, dir: Vec3, max_t: f32) -> bool {
        self.grids.iter().any(|g| g.blocks(origin, dir, max_t))
    }
}

/// A chunk that a shadow ray is in.
struct Chunk<'a> {
    voxels: GridView<'a>,
    /// `None` if the map is missing or out of date, as for a grid drawn at a
    /// coarser mip: every voxel is looked at then.
    bricks: Option<&'a BrickMap>,
}

impl<'a> GridOcc<'a> {
    /// Does a voxel of this grid block the world-space ray?
    fn blocks(&self, origin: DVec3, dir: Vec3, max_t: f32) -> bool {
        // Into the grid's voxel frame. Dividing `origin` and `dir` by the
        // same voxel size keeps the ray parameter, so `max_t` still holds.
        let origin = (self.rot_inv * (origin - self.origin)).as_vec3() / self.vws;
        let dir = (self.rot_inv * dir.as_dvec3()).as_vec3() / self.vws;

        // A ray mostly stays in one chunk, so look each one up only once.
        let mut current: Option<(IVec3, Option<Chunk>)> = None;
        shadow_ray_blocked(self.bounds, origin, dir, max_t, SHADOW_MAX_STEPS, |cell| {
            let (index, local) = voxel_split(cell);
            if current.as_ref().is_none_or(|(at, _)| *at != index) {
                current = Some((index, self.chunk(index)));
            }
            let Some((_, Some(chunk))) = &current else {
                return ShadowCell::EmptyBox(CHUNK_BOX);
            };
            if let Some(shift) = chunk.bricks.and_then(|b| b.empty_box(local.as_ivec3())) {
                return ShadowCell::EmptyBox(shift);
            }
            // Solid for the renderer, not for collisions: the zero-RGB bedrock
            // at the bottom of never-written columns is invisible, and would
            // cast the shadow of a whole chunk.
            let visible = chunk
                .voxels
                .surface_color_mip(local.x, local.y, local.z, 0)
                .is_some();
            if visible && !self.fow_hidden(cell) {
                ShadowCell::Solid
            } else {
                ShadowCell::Air
            }
        })
    }

    fn chunk(&self, index: IVec3) -> Option<Chunk<'a>> {
        let grid = self.grid;
        let voxels = GridView::from_single_vxl(grid.chunk(index)?);
        let version = grid.chunk_version(index);
        let bricks = grid.dda_brick_cache.current(index, 0, version);
        Some(Chunk { voxels, bricks })
    }

    /// Is `cell` unknown to the fog-of-war observer?
    fn fow_hidden(&self, cell: IVec3) -> bool {
        self.fow
            .as_ref()
            .is_some_and(|fow| matches!(fow.verdict(cell.x, cell.y, cell.z), FowVerdict::Hide))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FogOfWar, GridTransform, Scene, VisionConfig};
    use roxlap_formats::color::VoxColor;

    const COLOR: Option<VoxColor> = Some(VoxColor(0x80_55_66_77));

    /// Boxes of solid voxels, `lo..=hi`: ground with a missing chunk in the
    /// middle, thin walls, a chunk above and one at negative coordinates.
    const BOXES: [(IVec3, IVec3); 6] = [
        (IVec3::new(0, 0, 200), IVec3::new(200, 127, 230)),
        (IVec3::new(384, 0, 180), IVec3::new(470, 90, 200)),
        (IVec3::new(60, 10, 120), IVec3::new(60, 100, 199)),
        (IVec3::new(100, 50, 90), IVec3::new(101, 51, 199)),
        (IVec3::new(20, 20, -40), IVec3::new(90, 90, -39)),
        (IVec3::new(-70, 30, 100), IVec3::new(-50, 60, 140)),
    ];

    /// Uniform numbers in `0..1`.
    fn random() -> impl FnMut() -> f64 {
        let mut seed = 0x1234_5678u64;
        move || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 40) as f64 / f64::from(1 << 24)
        }
    }

    /// Is any of [`BOXES`], grown by `margin`, on the ray before `max_t`?
    fn on_the_ray(margin: f64, origin: DVec3, dir: DVec3, max_t: f64) -> bool {
        BOXES.iter().any(|(lo, hi)| {
            let a = (lo.as_dvec3() - margin - origin) / dir;
            let b = (hi.as_dvec3() + 1.0 + margin - origin) / dir;
            let enter = a.min(b).max_element().max(0.0);
            enter <= a.max(b).min_element().min(max_t + margin)
        })
    }

    /// Compare with an exact ray and box test, on grids placed in every way,
    /// with and without brick maps. Only rays that graze a box may differ.
    #[test]
    fn agrees_with_an_exact_ray_test() {
        let turned = DQuat::from_euler(glam::EulerRot::ZYX, 0.7, 0.4, -1.1);
        for (at, vws, rotation) in [
            (DVec3::ZERO, 1.0, DQuat::IDENTITY),
            (DVec3::new(1e6, -3e5, 0.3), 1.0, turned),
            (DVec3::new(-40.5, 7.25, 90.0), 0.125, turned),
            (DVec3::splat(500.0), 3.0, DQuat::IDENTITY),
        ] {
            let mut transform = GridTransform::at_scale(at, vws);
            transform.rotation = rotation;
            let mut scene = Scene::new();
            let id = scene.add_grid(transform);
            let grid = scene.grid_mut(id).unwrap();
            for (lo, hi) in BOXES {
                grid.set_rect(lo, hi, COLOR);
            }
            assert!(grid.chunk(IVec3::new(2, 0, 0)).is_none(), "gap");

            for with_maps in [false, true] {
                if with_maps {
                    scene.grid_mut(id).unwrap().ensure_dda_bricks(0);
                }
                let occluder = SceneOccluder::build(&scene, None);
                let mut random = random();
                let (mut blocked, mut free) = (0, 0);
                for i in 0..4000 {
                    let spread = DVec3::from_array(std::array::from_fn(|_| random()));
                    let origin =
                        DVec3::new(-100.0, -20.0, -80.0) + spread * DVec3::new(600.0, 170.0, 330.0);
                    let mut dir = DVec3::from_array(std::array::from_fn(|_| random())) * 2.0 - 1.0;
                    if i % 5 == 0 {
                        dir.z = 1e-6;
                    }
                    let dir = dir.normalize();
                    let max_t = [60.0, 700.0][i % 2];
                    let world_origin = at + rotation * origin * vws;
                    let world_dir = (rotation * dir * vws).as_vec3();
                    let got = occluder.occluded_world(world_origin, world_dir, max_t as f32);
                    let place = format!("{transform:?}, maps {with_maps}, {origin} {dir}");
                    if on_the_ray(-0.01, origin, dir, max_t) {
                        assert!(got, "missed a voxel: {place}");
                        blocked += 1;
                    } else if !on_the_ray(0.01, origin, dir, max_t) {
                        assert!(!got, "hit thin air: {place}");
                        free += 1;
                    }
                }
                assert!(blocked > 300 && free > 300, "{blocked} {free}");
                assert!(blocked + free > 3900, "too many rays skipped");
            }
        }
    }

    /// A brick map from before an edit must not hide the new voxels. The
    /// mip-0 map goes stale when the grid is drawn at a coarser mip.
    #[test]
    fn new_voxels_block_when_the_brick_map_is_old() {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let grid = scene.grid_mut(id).unwrap();
        grid.set_voxel(IVec3::new(100, 100, 200), COLOR);
        grid.ensure_dda_bricks(0);
        grid.set_voxel(IVec3::new(10, 10, 10), COLOR);
        let occluder = SceneOccluder::build(&scene, None);
        let origin = DVec3::new(10.5, 10.5, 50.5);
        assert!(occluder.occluded_world(origin, Vec3::NEG_Z, 100.0));
    }

    /// The shadow of a voxel whose edge the ray passes through must not depend
    /// on whether the brick map is up to date.
    #[test]
    fn an_old_brick_map_does_not_change_the_shadow() {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let grid = scene.grid_mut(id).unwrap();
        grid.set_voxel(IVec3::new(8, 7, 0), COLOR);
        grid.ensure_dda_bricks(0);
        let blocked = |scene: &Scene| {
            let occluder = SceneOccluder::build(scene, None);
            occluder.occluded_world(DVec3::splat(0.5), Vec3::new(1.0, 1.0, 0.0), 100.0)
        };
        assert!(blocked(&scene));
        let grid = scene.grid_mut(id).unwrap();
        grid.set_voxel(IVec3::splat(100), COLOR);
        // Build the coarser mip so the request cannot fall back to refreshing mip 0.
        grid.chunk_mut(IVec3::ZERO).unwrap().generate_mips(3);
        assert_eq!(grid.ensure_dda_bricks(1), 1);
        assert!(blocked(&scene));
    }

    /// Voxels the fog-of-war observer doesn't know must not cast shadows.
    #[test]
    fn hidden_voxels_do_not_block() {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let other = scene.add_grid(GridTransform::identity());
        let wall = IVec3::new(10, 10, 10);
        scene.grid_mut(id).unwrap().set_voxel(wall, COLOR);
        // Without decks nothing is known.
        let fow = FogOfWar::new(VisionConfig::for_decks(Vec::new()));
        for (fow, blocked) in [
            (None, true),
            (Some((other, &fow)), true),
            (Some((id, &fow)), false),
        ] {
            let occluder = SceneOccluder::build(&scene, fow);
            let origin = DVec3::new(10.5, 10.5, 50.5);
            let got = occluder.occluded_world(origin, Vec3::NEG_Z, 100.0);
            assert_eq!(got, blocked);
        }
    }

    /// CA follow-up (Decks report) — the occluder must be
    /// **render-solid**: the zero-RGB bedrock placeholder at the bottom
    /// of never-written columns is invisible to the renderer, so it
    /// must not occlude either. Pre-fix, a stacked-chunk grid (the
    /// shiplet) cast a phantom 128×128 shadow plate from its chz=0
    /// chunk's placeholder floor. Real bedrock BELOW a coloured surface
    /// keeps occluding (the render draws its faces via the run-top
    /// fallback).
    #[test]
    fn placeholder_bedrock_does_not_occlude() {
        let mut scene = Scene::new();
        let ground = scene.add_grid(GridTransform::identity());
        scene.grid_mut(ground).unwrap().set_rect(
            IVec3::new(0, 0, 420),
            IVec3::new(255, 127, 440),
            Some(VoxColor(0x80_4A_5E_3C)),
        );
        // A ship-like grid above the ground: one small roof plate high
        // in chunk (0,0,0) — the REST of that chunk's columns keep the
        // invisible placeholder voxel at local z=255 (world 361).
        let ship = scene.add_grid(GridTransform::at(DVec3::new(0.0, 0.0, 106.0)));
        scene.grid_mut(ship).unwrap().set_rect(
            IVec3::new(24, 32, 240),
            IVec3::new(103, 95, 241),
            Some(VoxColor(0x80_62_66_70)),
        );
        let occ = SceneOccluder::build(&scene, None);
        let to_sun = Vec3::new(-0.4506, -0.3505, -0.8211);
        // Under the plate's true shadow: occluded.
        assert!(
            occ.occluded_world(DVec3::new(120.0, 75.0, 418.5), to_sun, 200.0),
            "the real roof plate must occlude"
        );
        // A ray that only crosses PLACEHOLDER columns of the ship's
        // chunk (misses the plate): must NOT occlude — pre-fix this
        // reported the phantom plate at world z=361.
        assert!(
            !occ.occluded_world(DVec3::new(141.6, 26.7, 418.5), to_sun, 200.0),
            "the invisible bedrock placeholder must not occlude"
        );
        // Real bedrock below a coloured surface still occludes: aim a
        // shallow ray through the ground plate's own interior.
        assert!(
            occ.occluded_world(DVec3::new(130.0, 60.0, 435.0), Vec3::X, 64.0),
            "coloured-surface bedrock interiors keep occluding"
        );
    }

    /// CA.2 — cross-grid shadow rays apply each TARGET grid's own
    /// cutaway clip: a clipped-away slab stops occluding while another
    /// grid's (unclipped) slab keeps blocking the same ray, and a clip
    /// that hides a whole grid drops it from the occluder outright.
    #[test]
    fn cutaway_clip_applies_per_grid() {
        let mut scene = Scene::new();
        // Two overlapping identity grids: slab A at z 100..110,
        // slab B at z 180..190.
        let ga = scene.add_grid(GridTransform::identity());
        scene.grid_mut(ga).unwrap().set_rect(
            IVec3::new(0, 0, 100),
            IVec3::new(127, 127, 110),
            Some(VoxColor(0x80_55_66_77)),
        );
        let gb = scene.add_grid(GridTransform::identity());
        scene.grid_mut(gb).unwrap().set_rect(
            IVec3::new(0, 0, 180),
            IVec3::new(127, 127, 190),
            Some(VoxColor(0x80_77_66_55)),
        );
        // A "sun ray" from below both slabs, straight up (z-down: -z).
        let occluded = |scene: &Scene| {
            SceneOccluder::build(scene, None).occluded_world(
                DVec3::new(50.0, 50.0, 250.0),
                Vec3::NEG_Z,
                512.0,
            )
        };
        assert!(occluded(&scene), "both slabs visible: blocked");
        // Hide slab A only — slab B (its own clip unset) still blocks.
        scene.grid_mut(ga).unwrap().z_clip = Some(150);
        assert!(occluded(&scene), "B is unclipped and must keep blocking");
        // Hide slab B too (plane below it) — the ray reaches the sun.
        scene.grid_mut(gb).unwrap().z_clip = Some(195);
        assert!(
            !occluded(&scene),
            "both slabs hidden: hidden geometry must not shadow"
        );
        // Per-grid independence the other way round: only B clipped.
        scene.grid_mut(ga).unwrap().z_clip = None;
        assert!(occluded(&scene), "A is unclipped and must keep blocking");
        // A clip below the whole grid box drops the grid from the
        // occluder entirely (the `lo >= hi` early-continue).
        scene.grid_mut(ga).unwrap().z_clip = Some(300);
        assert!(!occluded(&scene), "fully hidden grids never occlude");
    }
}
