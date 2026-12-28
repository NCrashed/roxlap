//! `.kfa` kv6 hinge / animation transform data.
//!
//! Reference: voxlaptest's `getkfa` and the
//! `hingetype` / `seqtyp` / `kfatype` declarations in
//! `..59`. File layout (all multi-byte fields are little-
//! endian; structs are tightly packed because `voxlap5.h` opens with
//! `#pragma pack(push, 1)` before declaring them):
//!
//! ```text
//! offset  size                            description
//! 0x00    u32                             magic = 0x6b6c774b ("Kwlk")
//! 0x04    u32                             name_len
//! 0x08    name_len bytes                  associated kv6 filename (no NUL)
//! ...     u32                             numhin
//! ...     numhin × 64 bytes               hinges
//! ...     u32                             numfrm
//! ...     numfrm × numhin × i16           frmval (per-frame, per-hinge values)
//! ...     u32                             seqnum
//! ...     seqnum × 8 bytes                seq (tim:i32, frm:i32)
//! ```
//!
//! `hingetype` (64 bytes packed):
//!
//! ```text
//!     i32    parent       index of parent hinge (-1 = none)
//!     point3 p[2]         "velcro" anchor points (24 bytes, 2 × 3 × f32)
//!     point3 v[2]         rotation axes (24 bytes)
//!     i16    vmin
//!     i16    vmax
//!     u8     htype
//!     u8[7]  filler
//! ```
//!
//! No real `.kfa` fixture lives in voxlaptest yet (the oracle doesn't
//! render animated sprites), so this module's tests build a synthetic
//! `Kfa`, serialise, parse, and assert struct-equal + byte-equal
//! round-trip. Swap in a real fixture once R6 / sprite animation
//! coverage needs one.

use core::fmt;

use crate::bytes::{Cursor, OutOfBounds, put_u32_len};
use crate::xform::BoneXform;

mod playback;
#[cfg(test)]
mod tests;

const MAGIC: u32 = 0x6b6c_774b; // "Kwlk" little-endian
pub(crate) const HINGE_SIZE: usize = 64;
const SEQ_SIZE: usize = 8;

/// 3D point (`point3d` in voxlaptest), 12 bytes packed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point3 {
    /// x component. For [`Hinge`] anchors/axes the space is the limb's
    /// kv6-local frame (voxel units for anchor points, direction
    /// vectors for axes).
    pub x: f32,
    /// y component, same space as [`x`](Self::x).
    pub y: f32,
    /// z component, same space as [`x`](Self::x).
    pub z: f32,
}

/// One hinge / joint definition (`hingetype` in voxlaptest).
#[derive(Debug, Clone, Copy)]
pub struct Hinge {
    /// Index of the parent hinge in the same `Kfa`, or `-1` for none.
    pub parent: i32,
    /// Anchor ("velcro") points — `p[0]` on this object, `p[1]` on the
    /// parent.
    pub p: [Point3; 2],
    /// Rotation axes — same convention as `p`.
    pub v: [Point3; 2],
    /// Lower hinge-angle limit, in the same angle units as `frmval`
    /// (65536 units = one full turn, so the i16 range spans −π..π).
    /// Preserved for round-trip; the roxlap solver doesn't clamp.
    pub vmin: i16,
    /// Upper hinge-angle limit — see [`vmin`](Self::vmin).
    pub vmax: i16,
    /// Hinge type byte (voxlap `hingetype.htype`). The solver applies
    /// the animated transform only for `htype == 0`; any other value
    /// means "no rotation" (the bone stays at its rest pose).
    pub htype: u8,
    /// Trailing 7 bytes of padding inside the on-disk struct. Stored
    /// verbatim so byte-equal round-trip survives — files in the wild
    /// may carry non-zero bytes here.
    pub filler: [u8; 7],
}

/// One animation sequence entry (`seqtyp` in voxlaptest).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Seq {
    /// Absolute keyframe timestamp in milliseconds on the animation
    /// clock (`seqtyp.tim`); entries are ascending.
    pub tim: i32,
    /// Frame index into `frmval`, or a negative `!target`
    /// (bitwise-NOT) encoding a jump/loop to sequence entry `target`
    /// (`seqtyp.frm`).
    pub frm: i32,
}

/// Parsed `.kfa` file. Round-trips byte-equally via [`parse`] +
/// [`serialize`].
#[derive(Debug, Clone)]
pub struct Kfa {
    /// Associated `.kv6` filename (raw bytes, no NUL terminator). Voxlap
    /// uses this to locate the rigged kv6 model.
    pub kv6_name: Vec<u8>,
    /// Hinge table, in file order. Index here is the hinge index that
    /// `frmval` columns and [`Hinge::parent`] refer to.
    pub hinges: Vec<Hinge>,
    /// `frmval[frame_idx][hinge_idx]` — outer length is `numfrm`,
    /// inner length must equal `hinges.len()` for every frame.
    pub frmval: Vec<Vec<i16>>,
    /// Animation sequence — ordered `(tim, frm)` keyframe entries (see
    /// [`Seq`]).
    pub seq: Vec<Seq>,
}

/// Errors returned by [`parse`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseError {
    /// First 4 bytes are not the `0x6b6c774b` magic.
    BadMagic {
        /// The u32 actually found.
        got: u32,
    },
    /// A read of `need` bytes at offset `at` would run past EOF.
    Truncated {
        /// Byte offset of the failed read.
        at: usize,
        /// Number of bytes the read required.
        need: usize,
    },
    /// QE.6b — a hinge whose `parent` is neither `-1` (root) nor a
    /// valid hinge index. Pre-QE.6 this panicked out-of-bounds later,
    /// in `sort_hinges`.
    BadHingeParent {
        /// Index of the offending hinge.
        hinge: usize,
        /// The out-of-range parent value it declared.
        parent: i32,
    },
    /// QE.6b — the hinge parent links contain a cycle. Pre-QE.6 this
    /// hung the loader forever (the topological solve in
    /// `sort_hinges` never converged).
    HingeCycle {
        /// A hinge on the unresolvable cycle.
        hinge: usize,
    },
    /// Fuzz finding — a non-zero frame count on a zero-hinge rig: a
    /// frame row stores 2 bytes per hinge, so zero-hinge rows consume
    /// no input, no read can fail `Truncated`, and a crafted count
    /// looped/allocated unboundedly (OOM pre-fix).
    FramesWithoutHinges {
        /// The declared frame count.
        numfrm: usize,
    },
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::BadMagic { got } => {
                write!(f, "kfa bad magic: got {got:#010x}, expected 0x6b6c774b")
            }
            Self::Truncated { at, need } => {
                write!(f, "kfa truncated: need {need} bytes at offset {at}")
            }
            Self::BadHingeParent { hinge, parent } => {
                write!(f, "kfa hinge {hinge}: parent {parent} out of range")
            }
            Self::HingeCycle { hinge } => {
                write!(f, "kfa hinge {hinge}: parent links form a cycle")
            }
            Self::FramesWithoutHinges { numfrm } => {
                write!(f, "kfa declares {numfrm} frame(s) but zero hinges")
            }
        }
    }
}

impl std::error::Error for ParseError {}

crate::bytes::impl_truncated!(ParseError);

/// Parse a `.kfa` file's bytes into a [`Kfa`].
///
/// # Errors
///
/// Returns [`ParseError`] if the magic mismatches or a sequential read
/// for any header / hinge / frmval / seq region runs past EOF.
pub fn parse(bytes: &[u8]) -> Result<Kfa, ParseError> {
    let mut cur = Cursor::new(bytes);
    let magic = cur.read_u32()?;
    if magic != MAGIC {
        return Err(ParseError::BadMagic { got: magic });
    }

    let name_len = cur.read_u32()? as usize;
    let kv6_name = cur.read_bytes(name_len)?.to_vec();

    let hinges = read_hinges(&mut cur)?;
    let frmval = read_frames(&mut cur, hinges.len())?;
    let seq = read_sequence(&mut cur)?;
    Ok(Kfa {
        kv6_name,
        hinges,
        frmval,
        seq,
    })
}

/// Serialise a [`Kfa`] back to bytes. Round-trips byte-equally with
/// the input that produced this `Kfa` via [`parse`].
///
/// # Panics
///
/// Panics if `kv6_name.len()`, `hinges.len()`, `frmval.len()`, or
/// `seq.len()` does not fit in a `u32` (the on-disk format stores
/// these as `u32`), or if `frmval` is not rectangular (every inner
/// row's length must equal `hinges.len()`). `Kfa` values produced by
/// [`parse`] always satisfy these invariants.
#[must_use]
pub fn serialize(kfa: &Kfa) -> Vec<u8> {
    let numhin = kfa.hinges.len();
    for (i, row) in kfa.frmval.iter().enumerate() {
        assert!(
            row.len() == numhin,
            "kfa frmval[{}].len() = {}, expected numhin = {}",
            i,
            row.len(),
            numhin,
        );
    }

    let total = 4
        + 4
        + kfa.kv6_name.len()
        + 4
        + numhin * HINGE_SIZE
        + 4
        + (kfa.frmval.len() * numhin) * 2
        + 4
        + kfa.seq.len() * SEQ_SIZE;
    let mut out = Vec::with_capacity(total);

    out.extend_from_slice(&MAGIC.to_le_bytes());
    put_u32_len(&mut out, kfa.kv6_name.len());
    out.extend_from_slice(&kfa.kv6_name);

    put_u32_len(&mut out, numhin);
    for h in &kfa.hinges {
        write_hinge(&mut out, h);
    }

    put_u32_len(&mut out, kfa.frmval.len());
    for row in &kfa.frmval {
        for v in row {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    write_sequence(&mut out, &kfa.seq);
    out
}

// --- internal helpers ---------------------------------------------------

fn read_hinges(cur: &mut Cursor<'_>) -> Result<Vec<Hinge>, ParseError> {
    let count = cur.read_u32()? as usize;
    let hinges = cur.read_vec(count, HINGE_SIZE, read_hinge)?;
    validate_hinge_topology(&hinges)?;
    Ok(hinges)
}

fn read_frames(cur: &mut Cursor<'_>, numhin: usize) -> Result<Vec<Vec<i16>>, ParseError> {
    let numfrm = cur.read_u32()? as usize;
    // A zero-hinge frame row consumes zero bytes, so `numfrm` would be
    // the only bound on the loop below — reject the degenerate shape.
    if numhin == 0 && numfrm != 0 {
        return Err(ParseError::FramesWithoutHinges { numfrm });
    }
    Ok(cur.read_rows(numfrm, numhin, 2, Cursor::read_i16)?)
}

// KFA and the character container share the packed hinge and sequence
// records. The frame payloads differ (angles vs. full transforms).
pub(crate) fn read_sequence(cur: &mut Cursor<'_>) -> Result<Vec<Seq>, OutOfBounds> {
    let count = cur.read_u32()? as usize;
    cur.read_vec(count, SEQ_SIZE, |cur| {
        Ok(Seq {
            tim: cur.read_i32()?,
            frm: cur.read_i32()?,
        })
    })
}

pub(crate) fn write_sequence(out: &mut Vec<u8>, seq: &[Seq]) {
    put_u32_len(out, seq.len());
    for entry in seq {
        out.extend_from_slice(&entry.tim.to_le_bytes());
        out.extend_from_slice(&entry.frm.to_le_bytes());
    }
}

fn read_point3(cur: &mut Cursor<'_>) -> Result<Point3, OutOfBounds> {
    let [x, y, z] = cur.read_f32x3()?;
    Ok(Point3 { x, y, z })
}

fn write_point3(out: &mut Vec<u8>, p: Point3) {
    out.extend_from_slice(&p.x.to_le_bytes());
    out.extend_from_slice(&p.y.to_le_bytes());
    out.extend_from_slice(&p.z.to_le_bytes());
}

/// QE.6b — validate every hinge's `parent` is `-1` or an in-range
/// index, and that the parent links are acyclic. A malformed skeleton
/// previously panicked out-of-bounds or **hung forever** in
/// `sort_hinges`'s topological solve — a denial-of-service on load
/// for hostile/corrupted `.kfa`/`.rkc` files.
fn validate_hinge_topology(hinges: &[Hinge]) -> Result<(), ParseError> {
    let n = hinges.len();
    for (i, h) in hinges.iter().enumerate() {
        if !h.has_valid_parent(n) {
            return Err(ParseError::BadHingeParent {
                hinge: i,
                parent: h.parent,
            });
        }
    }
    if let Some(hinge) = first_hinge_cycle(n, |i| hinges[i].parent) {
        return Err(ParseError::HingeCycle { hinge });
    }
    Ok(())
}

impl Hinge {
    pub(crate) fn has_valid_parent(&self, count: usize) -> bool {
        self.parent == -1 || usize::try_from(self.parent).is_ok_and(|i| i < count)
    }
}

/// Return the first chain that cannot reach a root in `count` hops.
/// Both parsers validate the parent indices before following them.
pub(crate) fn first_hinge_cycle(count: usize, parent: impl Fn(usize) -> i32) -> Option<usize> {
    (0..count).find(|&start| {
        let mut next = parent(start);
        for _ in 0..count {
            if next == -1 {
                return false;
            }
            next = parent(usize::try_from(next).expect("validated parent index"));
        }
        true
    })
}

fn read_point_pair(cur: &mut Cursor<'_>) -> Result<[Point3; 2], OutOfBounds> {
    Ok([read_point3(cur)?, read_point3(cur)?])
}

pub(crate) fn read_hinge(cur: &mut Cursor<'_>) -> Result<Hinge, OutOfBounds> {
    let parent = cur.read_i32()?;
    let p = read_point_pair(cur)?;
    let v = read_point_pair(cur)?;
    let vmin = cur.read_i16()?;
    let vmax = cur.read_i16()?;
    let htype = cur.read_u8()?;
    let filler_buf = cur.read_bytes(7)?;
    let mut filler = [0u8; 7];
    filler.copy_from_slice(filler_buf);
    Ok(Hinge {
        parent,
        p,
        v,
        vmin,
        vmax,
        htype,
        filler,
    })
}

pub(crate) fn write_hinge(out: &mut Vec<u8>, h: &Hinge) {
    out.extend_from_slice(&h.parent.to_le_bytes());
    write_point3(out, h.p[0]);
    write_point3(out, h.p[1]);
    write_point3(out, h.v[0]);
    write_point3(out, h.v[1]);
    out.extend_from_slice(&h.vmin.to_le_bytes());
    out.extend_from_slice(&h.vmax.to_le_bytes());
    out.push(h.htype);
    out.extend_from_slice(&h.filler);
}

// --- KFA sprite (host-facing scene type) --------------------------------

/// One animated KFA sprite — bones + hinges + per-bone live
/// animation values.
///
/// The host owns one of these per animated model, updates `kfaval[]`
/// over time, and passes it to roxlap-core's `draw_kfa_sprite` each
/// frame. Construction is data-only (this crate); rendering is in
/// `roxlap-core`.
#[derive(Clone)]
pub struct KfaSprite {
    /// One [`crate::sprite::Sprite`] per bone. Limb `i`'s
    /// `(s, h, f, p)` is computed per frame by the renderer from
    /// the parent's transform + hinge math; the `kv6` field holds
    /// the bone's kv6 mesh and never changes.
    pub limbs: Vec<crate::sprite::Sprite>,
    /// Bone hierarchy. Mirror of voxlap's `kfatype.hinge[]`.
    pub hinges: Vec<Hinge>,
    /// Topological sort of bone indices — populated once at
    /// construction, used by the renderer's per-frame loop.
    pub hinge_sort: Vec<usize>,
    /// Per-bone resolved local transform for the current frame (translation,
    /// quaternion rotation, scale). Generalises voxlap's `vx5.kfaval[]` (which
    /// was a single Q15 hinge angle) to full TRS. Updated per frame by
    /// [`Self::animsprite`], or poked directly by the host.
    pub kfaval: Vec<BoneXform>,
    /// World-space anchor of the root limb's `hinge.p[0]`. The
    /// root limb is positioned so `hinge.p[0]` lands at this
    /// point given the world basis below.
    pub p: [f32; 3],
    /// World-space basis for the root limb. Mirror of
    /// `vx5sprite.{s, h, f}` for the root.
    pub s: [f32; 3],
    /// World-space "height" (down) axis of the root basis — the `h` of
    /// `vx5sprite.{s, h, f}`.
    pub h: [f32; 3],
    /// World-space forward axis of the root basis — the `f` of
    /// `vx5sprite.{s, h, f}`.
    pub f: [f32; 3],
    /// Animation keyframe table — `frmval[frame][hinge]` local transforms.
    /// Empty until [`Self::set_animation`]; an empty table makes
    /// [`Self::animsprite`] a no-op so hosts that poke [`kfaval`](Self::kfaval)
    /// directly keep working.
    pub frmval: Vec<Vec<BoneXform>>,
    /// Animation sequence — ordered `(tim, frm)` keyframes. Mirror of
    /// `kfatype.seq`. `tim` is an absolute timestamp (ms); `frm` is a
    /// frame index into [`frmval`](Self::frmval), or `!target`
    /// (bitwise-NOT, hence negative) for a jump/loop to seq entry
    /// `target`.
    pub seq: Vec<Seq>,
    /// Current animation time (ms) — voxlap's `vx5sprite.kfatim`.
    /// Advanced by [`Self::animsprite`].
    pub kfatim: i32,
    /// Previous animation time (ms) — voxlap's `vx5sprite.okfatim`,
    /// used to cross-fade when the active sequence entry is itself a
    /// blend marker (`seq[z].frm < 0`). Host sets it when switching
    /// animations; [`Self::animsprite`] never writes it.
    pub okfatim: i32,
}

impl KfaSprite {
    /// Build a KFA sprite from a list of `(Sprite, Hinge)` bones.
    /// `limbs.len()` must equal `hinges.len()`. The first bone with
    /// `parent < 0` is the root.
    ///
    /// Each bone starts at [`BoneXform::IDENTITY`]. The host can set its
    /// transform directly or attach a curve with [`Self::set_animation`].
    ///
    /// # Panics
    ///
    /// Panics if `limbs.len() != hinges.len()`.
    #[must_use]
    pub fn new(limbs: Vec<crate::sprite::Sprite>, hinges: Vec<Hinge>, root_pos: [f32; 3]) -> Self {
        assert_eq!(
            limbs.len(),
            hinges.len(),
            "limbs ({}) and hinges ({}) length mismatch",
            limbs.len(),
            hinges.len()
        );
        let n = hinges.len();
        let hinge_sort = sort_hinges(&hinges);
        Self {
            limbs,
            hinges,
            hinge_sort,
            kfaval: vec![BoneXform::IDENTITY; n],
            p: root_pos,
            s: [1.0, 0.0, 0.0],
            h: [0.0, 1.0, 0.0],
            f: [0.0, 0.0, 1.0],
            frmval: Vec::new(),
            seq: Vec::new(),
            kfatim: 0,
            okfatim: 0,
        }
    }

    /// Attach an animation curve — the `frmval` + `seq` tables parsed
    /// from a [`Kfa`]. After this, [`Self::animsprite`] drives
    /// [`kfaval`](Self::kfaval) from playback time instead of the host
    /// poking individual bones.
    pub fn set_animation(&mut self, frmval: Vec<Vec<BoneXform>>, seq: Vec<Seq>) {
        self.frmval = frmval;
        self.seq = seq;
    }
}

/// Build the hinge-sort order — voxlap's `kfasorthinge`
/// The result is an array of hinge
/// indices ordered such that **walking from index `n-1` down to
/// 0** visits parents before children — a valid topological order
/// for the chain of `setlimb` calls in voxlap's `kfadraw`.
///
/// Voxlap mutates the hinges in place during sort and restores
/// them; this port produces the same `hsort` array without
/// touching the input.
#[must_use]
#[allow(clippy::cast_sign_loss)] // parent >= 0 checked immediately above
pub fn sort_hinges(hinges: &[Hinge]) -> Vec<usize> {
    let n = hinges.len();
    let mut hsort = vec![0usize; n];
    // First pass: roots at the end, non-roots at the start.
    let mut head = 0usize;
    let mut tail = n;
    for i in (0..n).rev() {
        if hinges[i].parent < 0 {
            tail -= 1;
            hsort[tail] = i;
        } else {
            hsort[head] = i;
            head += 1;
        }
    }

    // `solved[h]` = true once hinge h's parent has been settled
    // into the "tail" half. Voxlap encodes this in-place by
    // flipping the parent field to -2-parent; we use a side
    // bitmap to leave the input immutable.
    let mut solved = vec![false; n];
    for i in (tail..n).rev() {
        solved[hsort[i]] = true;
    }

    // Iterative pass: pick non-root entries in head whose parent
    // is already solved; move them to the tail.
    let mut idx = head; // idx walks the head [0..head) backward
    while tail > 0 {
        if idx == 0 {
            idx = head;
        }
        idx -= 1;
        let j = hsort[idx];
        let parent = hinges[j].parent;
        if parent < 0 {
            // Already in the tail (shouldn't happen since the
            // first pass sorted these out).
            continue;
        }
        if solved[parent as usize] {
            solved[j] = true;
            tail -= 1;
            hsort[idx] = hsort[tail];
            hsort[tail] = j;
            head -= 1;
        }
        if head == 0 {
            break;
        }
    }
    hsort
}
