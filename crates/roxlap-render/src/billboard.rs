//! Camera-facing clip instances. [`actor`] adds states and view directions.
use crate::{Camera, DynSpriteTransform, SceneRenderer, SpriteInstanceId, VoxelClipId};
use glam::{DVec3, Vec3};

pub(crate) mod actor;

/// How a billboard instance turns to face the camera (BB.2) — the *normal*
/// half of billboard orientation; [`BillboardUp`] is the other half (which
/// way is up inside the image). Set per instance via
/// [`SceneRenderer::add_billboard_instance`] /
/// [`set_billboard_mode`](SceneRenderer::set_billboard_mode); applied each
/// [`face_billboards_to`](SceneRenderer::face_billboards_to).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BillboardMode {
    /// Not auto-oriented — the host drives its transform directly. Default
    /// (so a billboard record with no mode is inert).
    #[default]
    None,
    /// Yaw-only: the slab stays upright (its plane contains the
    /// [`BillboardUp`] axis) and rotates about that axis to face the camera.
    /// The Doom/Build default — its cast shadow stays sane (a vertical card)
    /// as the camera orbits, and a card anchored at its feet never leans off
    /// that anchor.
    Cylindrical,
    /// Full face: the slab is always perpendicular to the camera direction
    /// (pitches with the view). Ideal head-on, but its cast shadow rotates
    /// as you orbit — and a card anchored at its feet leans off that anchor
    /// at a steep pitch.
    Spherical,
    /// Yaw-only like [`Cylindrical`](Self::Cylindrical), but aimed at the
    /// **view plane** instead of at the eye: every card in the scene takes
    /// the same yaw, read off the camera's forward direction rather than
    /// its own direction to the camera position.
    ///
    /// The difference is nil at the centre of the screen and grows with the
    /// angle off-axis: under a 90° horizontal field of view a card at the
    /// edge is turned ~45° away from one in the middle, so a sprite that
    /// looks square-on when the camera is pointed at it stands nearly
    /// side-on once it drifts to the edge. Eye-facing is what a *volume*
    /// wants (a tree, a puff of smoke — it really is at that bearing);
    /// view-plane is what a **2D sprite** wants, where the art is drawn to
    /// be seen flat and any turn is a defect. This is what Doom and Build
    /// actually did.
    CylindricalViewPlane,
    /// [`Spherical`](Self::Spherical) aimed at the view plane rather than
    /// the eye, on the same argument as
    /// [`CylindricalViewPlane`](Self::CylindricalViewPlane).
    SphericalViewPlane,
}

/// Where a billboard's **image vertical** comes from (BB.6) — the axis the
/// card's "up" points along, and (for [`BillboardMode::Cylindrical`]) the
/// axis it yaws about.
///
/// Independent of [`BillboardMode`]: the mode picks the slab's *normal*,
/// this picks its *roll* around that normal. Set per instance via
/// [`set_billboard_up`](SceneRenderer::set_billboard_up), per actor via
/// [`BillboardActorDef::up`](crate::BillboardActorDef::up) / [`set_actor_up`](SceneRenderer::set_actor_up).
///
/// Note this is the slab's local `+z` (image vertical) — *not*
/// [`DynSpriteTransform::up`], which is the slab's normal.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub enum BillboardUp {
    /// World up (`-z`, the voxlap convention) — the pre-BB.6 behaviour and
    /// the Doom/Build default: cards stand on a world-aligned floor.
    #[default]
    World,
    /// The **camera's** own up (`-camera.down`): the card never leans
    /// relative to the viewer, so a rolled camera (e.g. one riding a
    /// rotating grid) keeps upright art upright on screen. Its cast shadow
    /// then rotates as you orbit — that is why this is opt-in.
    Camera,
    /// An app-supplied **world-space** axis — normalized here; a degenerate
    /// (zero-length) axis falls back to world up.
    ///
    /// The one to reach for when actors ride a moving body: hand over the
    /// body's up in world space (e.g. a [`roxlap_scene::Grid`]'s rotation
    /// applied to `[0, 0, -1]`) and the card stands on *that* floor —
    /// upright on a tilted deck, and upright on screen too whenever the
    /// camera rides the same body. Refresh it whenever the body turns.
    Axis([f32; 3]),
}

/// How a sprite/billboard instance derives its **shading normal** (BB.2b) —
/// a per-instance choice that rides the sprite `flags`. A camera-facing
/// billboard's DDA face normal tracks the camera, so its `N·L` would shift as
/// you orbit; `WorldUp` / `AmbientOnly` tame that. Only affects the dynamic
/// lighting path (a disabled rig is unaffected). Set via
/// [`set_sprite_instance_lighting`](SceneRenderer::set_sprite_instance_lighting)
/// or [`BillboardActorDef::lighting`](crate::BillboardActorDef::lighting).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BillboardLighting {
    /// The DDA hit-face normal — today's DL.7 look (default).
    #[default]
    FaceNormal,
    /// A fixed world-up normal: stable directional shading regardless of the
    /// camera angle.
    WorldUp,
    /// Ambient only — no sun / point-light direct term, the flattest,
    /// most Doom-faithful cutout look (still scaled by the scene's ambient
    /// level, so it dims in a dim scene).
    AmbientOnly,
    /// Full-bright / **emissive** — the voxel colour at full intensity,
    /// ignoring all lighting. The right look for glows (fire, spell auras,
    /// muzzle flashes) and markers that shouldn't darken in shadow.
    FullBright,
}

/// One camera-facing billboard instance (BB.2): the clip/sprite instance it
/// drives, its world position, and how it orients.
pub(crate) struct BillboardRec {
    id: SpriteInstanceId,
    pos: [f32; 3],
    mode: BillboardMode,
    /// BB.6 — where this card's image vertical comes from.
    up: BillboardUp,
}

/// roxlap world up — voxlap is z-down, so up is `-z` (matches the
/// scene-demo camera builder + the lighting bake's z convention). This is
/// what [`BillboardUp::World`] resolves to, the fallback for a degenerate
/// axis, and the frame a billboard actor's directional sectors are measured
/// in unless it is given an explicit [`BillboardUp::Axis`].
pub(crate) const BILLBOARD_UP: [f32; 3] = [0.0, 0.0, -1.0];

/// `v` normalised, or `None` when it is too short to have a direction.
pub(crate) fn bb_norm(v: Vec3) -> Option<Vec3> {
    let len = v.length();
    (len > 1e-6).then(|| v / len)
}

/// Resolve a [`BillboardUp`] to a unit world-space axis for this frame
/// (BB.6). A degenerate axis — a zero `Axis`, or a camera whose basis is
/// unusable — falls back to world up rather than dropping the billboard.
fn billboard_up_axis(up: BillboardUp, camera: &Camera) -> [f32; 3] {
    match up {
        BillboardUp::World => BILLBOARD_UP,
        BillboardUp::Camera => bb_norm(-DVec3::from_array(camera.down).as_vec3())
            .map_or(BILLBOARD_UP, |v| v.to_array()),
        BillboardUp::Axis(v) => bb_norm(v.into()).map_or(BILLBOARD_UP, |v| v.to_array()),
    }
}

/// The camera-facing basis for a billboard at `pos` (the slab's local axes:
/// `+x` = image horizontal, `+y` = normal toward the camera, `+z` = image
/// vertical, along the [`BillboardUp`] axis). Returns `None` only for
/// [`BillboardMode::None`]; a degenerate pose falls back to a fixed facing
/// so the position still lands.
///
/// The anchor is invariant: the basis turns about `pos`, so a card anchored
/// at a character's feet keeps them planted whatever `mode`/`up` say.
pub(crate) fn billboard_transform(
    pos: [f32; 3],
    camera: &Camera,
    mode: BillboardMode,
    up: BillboardUp,
) -> Option<DynSpriteTransform> {
    let cam = camera.pos;
    let to_cam = DVec3::from_array(cam).as_vec3() - Vec3::from_array(pos);
    let up = Vec3::from_array(billboard_up_axis(up, camera));
    // `+y` = slab normal toward the camera (projected into the card's
    // floor plane for cylindrical). Degenerate view axes (camera exactly
    // on the up axis through the sprite / exactly at the pos — e.g. a
    // third-person camera the instant before its boom applies) fall back
    // to a fixed facing instead of returning None: the card is
    // edge-on/invisible right then anyway, but the POSITION update must
    // never be dropped, or the actor freezes at its last pose (the CC.4
    // third-person bug).
    const FALLBACK: Vec3 = Vec3::Y;
    // The view-plane modes aim every card the same way — back along the
    // camera's forward axis — instead of each card at the eye. Same
    // direction dead centre, up to half the field of view apart at the
    // edges.
    let to_view = -DVec3::from_array(camera.forward).as_vec3();
    let ny = match mode {
        BillboardMode::Cylindrical => {
            bb_norm(to_cam.reject_from_normalized(up)).unwrap_or(FALLBACK)
        }
        BillboardMode::Spherical => bb_norm(to_cam).unwrap_or(FALLBACK),
        BillboardMode::CylindricalViewPlane => {
            bb_norm(to_view.reject_from_normalized(up)).unwrap_or(FALLBACK)
        }
        BillboardMode::SphericalViewPlane => bb_norm(to_view).unwrap_or(FALLBACK),
        BillboardMode::None => return None,
    };
    // `+x` = image horizontal = screen-right (non-mirrored): up × normal.
    // A view straight along the up axis (spherical only — cylindrical's
    // normal is perpendicular to it by construction) degenerates; fall
    // back to the world axis, then to a fixed one.
    let nx = bb_norm(up.cross(ny))
        .or_else(|| bb_norm(Vec3::from_array(BILLBOARD_UP).cross(ny)))
        .unwrap_or(Vec3::X);
    // `+z` = image vertical (≈ the up axis; exactly it for cylindrical).
    let nz = ny.cross(nx);
    Some(DynSpriteTransform {
        pos,
        right: nx.to_array(),
        up: ny.to_array(),
        forward: nz.to_array(),
    })
}

impl SceneRenderer {
    /// Spawn a clip instance that auto-orients toward the camera every
    /// [`face_billboards_to`](Self::face_billboards_to) — a Doom/Build-style
    /// billboard. `pos` is its world position (the clip pivot maps here);
    /// `mode` chooses cylindrical (the Doom default) or spherical facing.
    /// Drive its animation through the clip player
    /// ([`advance_voxel_clips`](Self::advance_voxel_clips)) and swap
    /// animations with [`set_clip_instance_clip`](Self::set_clip_instance_clip).
    ///
    /// The instance starts axis-aligned until the first `face_billboards_to`,
    /// so call that (with the frame's camera) before `render` — like
    /// `advance_voxel_clips(dt)`. Returns a stale id on a stale `clip` (no
    /// billboard recorded).
    pub fn add_billboard_instance(
        &mut self,
        clip: VoxelClipId,
        pos: [f32; 3],
        mode: BillboardMode,
    ) -> Option<SpriteInstanceId> {
        let id = self.add_clip_instance_posed(clip, DynSpriteTransform::at(pos))?;
        self.billboards.push(BillboardRec {
            id,
            pos,
            mode,
            up: BillboardUp::World,
        });
        Some(id)
    }

    fn billboard_mut(&mut self, id: SpriteInstanceId) -> Option<&mut BillboardRec> {
        self.billboards.iter_mut().find(|b| b.id == id)
    }

    /// Change a billboard instance's facing mode. No-op on a non-billboard id.
    pub fn set_billboard_mode(&mut self, id: SpriteInstanceId, mode: BillboardMode) {
        if let Some(b) = self.billboard_mut(id) {
            b.mode = mode;
        }
    }

    /// Change where a billboard instance's **image vertical** points (BB.6)
    /// — world up (the spawn default), the camera's up, or an app-supplied
    /// axis. Takes effect on the next
    /// [`face_billboards_to`](Self::face_billboards_to); a card riding a
    /// turning body wants this re-set as the body turns. No-op on a
    /// non-billboard id.
    pub fn set_billboard_up(&mut self, id: SpriteInstanceId, up: BillboardUp) {
        if let Some(b) = self.billboard_mut(id) {
            b.up = up;
        }
    }

    /// Move a billboard instance. Its auto-orientation is preserved; the new
    /// position takes effect on the next
    /// [`face_billboards_to`](Self::face_billboards_to). No-op on a
    /// non-billboard id.
    pub fn set_billboard_position(&mut self, id: SpriteInstanceId, pos: [f32; 3]) {
        if let Some(b) = self.billboard_mut(id) {
            b.pos = pos;
        }
    }

    /// Re-orient every billboard instance to face `camera` — one batched
    /// transform flush (BB.2). Call once per frame before `render`, after
    /// moving billboards / the camera (the billboard analogue of
    /// [`advance_voxel_clips`](Self::advance_voxel_clips)). Billboards whose
    /// instance was removed are pruned; a degenerate pose (camera on the
    /// sprite's vertical axis) is skipped for that frame.
    pub fn face_billboards_to(&mut self, camera: &Camera) {
        let mut billboards = std::mem::take(&mut self.billboards);
        billboards.retain(|b| self.instances.index(b.id).is_some());
        for b in &billboards {
            if let Some(xf) = billboard_transform(b.pos, camera, b.mode, b.up) {
                self.set_sprite_instance_transform(b.id, xf);
            }
        }
        self.billboards = billboards;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    pub(crate) fn unit(v: [f32; 3]) -> bool {
        (dot(v, v) - 1.0).abs() < 1e-5
    }

    /// A camera at `pos` with the canonical level basis. `billboard_transform`
    /// reads only `pos` unless the billboard asks for `BillboardUp::Camera`.
    pub(crate) fn cam_at(pos: [f64; 3]) -> Camera {
        Camera::from_yaw_pitch(pos, 0.0, 0.0)
    }

    pub(crate) fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() < 1e-5)
    }

    /// Orthonormal (and so non-degenerate) slab basis.
    pub(crate) fn orthonormal(xf: &DynSpriteTransform) -> bool {
        [xf.right, xf.up, xf.forward].iter().all(|v| unit(*v))
            && dot(xf.right, xf.up).abs() < 1e-5
            && dot(xf.up, xf.forward).abs() < 1e-5
            && dot(xf.right, xf.forward).abs() < 1e-5
    }

    /// Rotate `v` about the unit-ish `axis` by `ang` (Rodrigues).
    pub(crate) fn rot(v: [f64; 3], axis: [f64; 3], ang: f64) -> [f64; 3] {
        let m = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let n = [axis[0] / m, axis[1] / m, axis[2] / m];
        let (s, c) = ang.sin_cos();
        let d = v[0] * n[0] + v[1] * n[1] + v[2] * n[2];
        let cr = [
            n[1] * v[2] - n[2] * v[1],
            n[2] * v[0] - n[0] * v[2],
            n[0] * v[1] - n[1] * v[0],
        ];
        [
            v[0] * c + cr[0] * s + n[0] * d * (1.0 - c),
            v[1] * c + cr[1] * s + n[1] * d * (1.0 - c),
            v[2] * c + cr[2] * s + n[2] * d * (1.0 - c),
        ]
    }

    pub(crate) fn to_f32(v: [f64; 3]) -> [f32; 3] {
        [v[0] as f32, v[1] as f32, v[2] as f32]
    }

    #[test]
    fn billboard_cylindrical_faces_camera_upright_and_ignores_height() {
        // Camera due +x of the sprite. Cylindrical normal (local +y) points
        // at the camera horizontally; image vertical (local +z) is world up.
        let xf = billboard_transform(
            [0.0, 0.0, 0.0],
            &cam_at([10.0, 0.0, 0.0]),
            BillboardMode::Cylindrical,
            BillboardUp::World,
        )
        .expect("non-degenerate");
        assert_eq!(xf.up, [1.0, 0.0, 0.0]); // normal → toward camera
        assert_eq!(xf.forward, BILLBOARD_UP); // image vertical → world up (-z)
        assert_eq!(xf.right, [0.0, -1.0, 0.0]); // image horizontal = screen-right
        // Cylindrical ignores camera height: a camera at a different z gives
        // the same (vertical) basis.
        let high = billboard_transform(
            [0.0, 0.0, 0.0],
            &cam_at([10.0, 0.0, -50.0]),
            BillboardMode::Cylindrical,
            BillboardUp::World,
        )
        .unwrap();
        assert_eq!(high.up, xf.up);
        assert_eq!(high.forward, xf.forward);
        // Orthonormal basis.
        for v in [xf.right, xf.up, xf.forward] {
            assert!(unit(v));
        }
        assert!(dot(xf.right, xf.up).abs() < 1e-5);
        assert!(dot(xf.up, xf.forward).abs() < 1e-5);
        assert!(dot(xf.right, xf.forward).abs() < 1e-5);
    }

    #[test]
    fn billboard_spherical_tilts_with_view_and_normal_points_at_camera() {
        // Camera above (-z) and in front (+x): the normal tilts up; the
        // image vertical gains an up-tilt too (unlike cylindrical).
        let cam = [10.0, 0.0, -10.0];
        let xf = billboard_transform(
            [0.0, 0.0, 0.0],
            &cam_at(cam),
            BillboardMode::Spherical,
            BillboardUp::World,
        )
        .unwrap();
        // Normal (local +y) = normalized direction to the camera.
        let n = bb_norm(DVec3::from_array(cam).as_vec3()).unwrap();
        for (u, ni) in xf.up.iter().zip(n.to_array()) {
            assert!((u - ni).abs() < 1e-5);
        }
        // Not vertical-locked: image vertical tilts off world up.
        assert!(xf.forward != BILLBOARD_UP);
        for v in [xf.right, xf.up, xf.forward] {
            assert!(unit(v));
        }
        assert!(dot(xf.right, xf.up).abs() < 1e-5);
        assert!(dot(xf.up, xf.forward).abs() < 1e-5);
        assert!(dot(xf.right, xf.forward).abs() < 1e-5);
    }

    #[test]
    fn billboard_degenerate_keeps_position_none_stays_none() {
        // Degenerate view axes (camera straight overhead) must still
        // yield a transform — a fixed fallback facing — because
        // dropping it also drops the POSITION update and the actor
        // freezes at its last pose (the CC.4 third-person bug: a
        // camera at the actor's own xy column degenerated every
        // frame). The card is edge-on right then, so the facing
        // itself is cosmetically irrelevant.
        let overhead = cam_at([1.0, 2.0, -10.0]);
        let xf = billboard_transform(
            [1.0, 2.0, 0.0],
            &overhead,
            BillboardMode::Cylindrical,
            BillboardUp::World,
        )
        .expect("degenerate cylindrical falls back, not drops");
        assert_eq!(xf.pos, [1.0, 2.0, 0.0], "position always lands");
        let xf = billboard_transform(
            [1.0, 2.0, 0.0],
            &overhead,
            BillboardMode::Spherical,
            BillboardUp::World,
        )
        .expect("degenerate spherical falls back, not drops");
        assert_eq!(xf.pos, [1.0, 2.0, 0.0]);
        // BB.6: a spherical card looking straight down its own up axis is
        // the other degenerate pose — it must fall back too, not spin out.
        let xf = billboard_transform(
            [1.0, 2.0, 0.0],
            &overhead,
            BillboardMode::Spherical,
            BillboardUp::Axis([0.0, 0.0, -1.0]),
        )
        .expect("view along the up axis falls back");
        assert_eq!(xf.pos, [1.0, 2.0, 0.0]);
        assert!(orthonormal(&xf), "fallback basis is still usable");
        // None mode is never auto-oriented.
        assert!(
            billboard_transform(
                [0.0, 0.0, 0.0],
                &cam_at([10.0, 0.0, 0.0]),
                BillboardMode::None,
                BillboardUp::World
            )
            .is_none()
        );
    }

    #[test]
    fn billboard_camera_up_rides_a_rolled_camera() {
        // A camera looking down −x at the origin, rolled 30° about its own
        // forward axis — the monada case: the view frame rides a turning
        // grid, so `right`/`down` are no longer level with the world.
        let mut cam = Camera::from_yaw_pitch([10.0, 0.0, 0.0], std::f64::consts::PI, 0.0);
        let (s, c) = 30f64.to_radians().sin_cos();
        let (r0, d0) = (cam.right, cam.down);
        cam.right = [
            r0[0] * c + d0[0] * s,
            r0[1] * c + d0[1] * s,
            r0[2] * c + d0[2] * s,
        ];
        cam.down = [
            -r0[0] * s + d0[0] * c,
            -r0[1] * s + d0[1] * c,
            -r0[2] * s + d0[2] * c,
        ];
        let cam_up = to_f32([-cam.down[0], -cam.down[1], -cam.down[2]]);
        let o = [0.0, 0.0, 0.0];

        // World up (pre-BB.6, unchanged): the card ignores the roll, so on
        // screen it leans by exactly the roll angle — the reported bug.
        let world = billboard_transform(o, &cam, BillboardMode::Cylindrical, BillboardUp::World)
            .expect("non-degenerate");
        assert_eq!(world.forward, BILLBOARD_UP);
        assert!(dot(world.forward, cam_up) < 0.99, "leans against the view");

        // Camera up: the image vertical IS the camera's up, so the card
        // stays upright on screen whatever the camera's roll.
        let locked = billboard_transform(o, &cam, BillboardMode::Spherical, BillboardUp::Camera)
            .expect("non-degenerate");
        assert!(close(locked.forward, cam_up), "image vertical = camera up");
        assert!(close(locked.up, [1.0, 0.0, 0.0]), "normal → toward camera");
        assert!(orthonormal(&locked));
        assert_eq!(locked.pos, o, "the anchor never moves");

        // Cylindrical + Camera up is meaningful too: same roll, normal still
        // in the plane the up axis is normal to.
        let cyl = billboard_transform(o, &cam, BillboardMode::Cylindrical, BillboardUp::Camera)
            .expect("non-degenerate");
        assert!(close(cyl.forward, cam_up));
        assert!(dot(cyl.up, cam_up).abs() < 1e-5);
        assert!(orthonormal(&cyl));
    }

    /// What the view-plane modes are for (BB.7): off-axis cards stop
    /// turning.
    ///
    /// Eye-facing aims each card at the camera position, so two cards side
    /// by side under a wide field of view take different yaws and the
    /// outer one stands part-way side-on. That is right for a volume — a
    /// tree really is at that bearing — and wrong for a 2D sprite, whose
    /// art is drawn to be seen flat.
    #[test]
    fn view_plane_billboards_share_one_yaw() {
        // Looking down −x from +x, level. Two cards at the same depth, one
        // dead ahead and one well off to the side.
        let cam = Camera::from_yaw_pitch([100.0, 0.0, 0.0], std::f64::consts::PI, 0.0);
        let centre = [0.0, 0.0, 0.0];
        let edge = [0.0, 100.0, 0.0]; // 45° off-axis from the eye

        let eye_c =
            billboard_transform(centre, &cam, BillboardMode::Cylindrical, BillboardUp::World)
                .expect("non-degenerate");
        let eye_e = billboard_transform(edge, &cam, BillboardMode::Cylindrical, BillboardUp::World)
            .expect("non-degenerate");
        // The reported defect, as a number: 45° apart.
        assert!(
            dot(eye_c.up, eye_e.up) < 0.72,
            "eye-facing cards should disagree off-axis: {:?} vs {:?}",
            eye_c.up,
            eye_e.up,
        );

        let flat_c = billboard_transform(
            centre,
            &cam,
            BillboardMode::CylindricalViewPlane,
            BillboardUp::World,
        )
        .expect("non-degenerate");
        let flat_e = billboard_transform(
            edge,
            &cam,
            BillboardMode::CylindricalViewPlane,
            BillboardUp::World,
        )
        .expect("non-degenerate");
        assert!(close(flat_c.up, flat_e.up), "view-plane cards share a yaw");
        assert!(orthonormal(&flat_c));
        assert!(orthonormal(&flat_e));
        assert_eq!(flat_e.pos, edge, "the anchor never moves");

        // Dead ahead the two models agree, which is why the defect only
        // shows once something drifts off centre.
        assert!(close(eye_c.up, flat_c.up));
    }

    /// The view-plane modes keep the promises the eye-facing ones make:
    /// cylindrical stays upright about the up axis, spherical faces square.
    #[test]
    fn view_plane_billboards_keep_their_axis_promises() {
        let cam = Camera::from_yaw_pitch([80.0, 0.0, -60.0], std::f64::consts::PI, 0.6);
        let at = [0.0, 40.0, 0.0];

        let cyl = billboard_transform(
            at,
            &cam,
            BillboardMode::CylindricalViewPlane,
            BillboardUp::World,
        )
        .expect("non-degenerate");
        assert_eq!(cyl.forward, BILLBOARD_UP, "image vertical is world up");
        assert!(dot(cyl.up, BILLBOARD_UP).abs() < 1e-5, "normal is level");
        assert!(orthonormal(&cyl));

        // Spherical pitches with the view, so its normal is the view axis
        // itself rather than a levelled copy of it.
        let sph = billboard_transform(
            at,
            &cam,
            BillboardMode::SphericalViewPlane,
            BillboardUp::World,
        )
        .expect("non-degenerate");
        let view = to_f32([-cam.forward[0], -cam.forward[1], -cam.forward[2]]);
        assert!(close(sph.up, view), "normal is the view axis");
        assert!(orthonormal(&sph));
    }

    #[test]
    fn billboard_axis_up_stands_on_a_tilted_deck() {
        // Deck up = world up tilted 40° about +x. A cylindrical card on that
        // deck stands along the deck's up, not the world's.
        let deck = to_f32(rot([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], 40f64.to_radians()));
        let xf = billboard_transform(
            [0.0, 0.0, 0.0],
            &cam_at([10.0, 0.0, 0.0]),
            BillboardMode::Cylindrical,
            BillboardUp::Axis(deck),
        )
        .expect("non-degenerate");
        assert!(close(xf.forward, deck), "image vertical = the deck's up");
        assert!(
            dot(xf.up, deck).abs() < 1e-5,
            "normal lies in the deck plane"
        );
        assert!(orthonormal(&xf));
        assert_eq!(xf.pos, [0.0, 0.0, 0.0], "the anchor never moves");

        // A zero axis is not a way to lose a billboard: it falls back to
        // world up, matching `BillboardUp::World` exactly.
        let zero = billboard_transform(
            [0.0, 0.0, 0.0],
            &cam_at([10.0, 0.0, 0.0]),
            BillboardMode::Cylindrical,
            BillboardUp::Axis([0.0, 0.0, 0.0]),
        )
        .unwrap();
        let world = billboard_transform(
            [0.0, 0.0, 0.0],
            &cam_at([10.0, 0.0, 0.0]),
            BillboardMode::Cylindrical,
            BillboardUp::World,
        )
        .unwrap();
        assert_eq!(zero.forward, world.forward);
        assert_eq!(zero.right, world.right);
        assert_eq!(zero.up, world.up);
    }
}
