//! `.rkc` rigged-character container — the on-disk form of a complete
//! animated voxel character (meshes + skeleton + clips).
//!
//! Where [`kfa`](crate::kfa) stores only a skeleton, one clip, and a
//! *single* kv6 filename, this container stores a whole character: N
//! KV6 meshes, the hinge skeleton, any number of named animation clips,
//! and (v3) embedded animated voxel clips. Each bone carries a **list of
//! attachments** — static meshes and/or animated clips, each with its own
//! local offset — so e.g. a flame can hang off a hand. It is the build
//! target of the **demiurg** editor and
//! the load source for **monada** at runtime; both sides go through
//! [`parse`](crate::character::parse) / [`serialize`](crate::character::serialize),
//! and [`Character::to_kfa_sprite`](crate::character::Character::to_kfa_sprite) turns a
//! parsed character into a renderable [`KfaSprite`](crate::kfa::KfaSprite).
//!
//! # Layout
//!
//! Little-endian throughout (matching [`kv6`](crate::kv6) /
//! [`kfa`](crate::kfa)). A fixed header, then a flat list of **chunks**;
//! a reader indexes by `tag` and skips unknown tags via `len`. This chunk
//! list is the whole forward-compatibility story — any future content
//! type is a new tag (top-level chunk), a new clip `kind`, or a new
//! `mesh_kind`.
//!
//! ```text
//! File:
//!     magic   [u8;4]   = b"RKCH"
//!     version u16      = 3
//!     chunks  [Chunk]  until EOF
//!
//! Chunk:
//!     tag     [u8;4]
//!     len     u32              # payload byte length
//!     payload [u8; len]
//! ```
//!
//! The canonical writer emits `META`, `MSHS`, `BONS`, `CLPS`, `VCLP` in
//! that order, followed by any preserved unknown chunks; a reader must
//! accept any order and ignore unknown tags. See the module-level handoff doc
//! (`docs/handoff-character-container.md`) for the full byte spec and the
//! forward-compat rationale.

use core::fmt;

#[cfg(test)]
mod tests;

use crate::bytes::{Cursor, OutOfBounds, put_u32_len};
use crate::kfa::{self, Hinge, Kfa, KfaSprite, Seq};
use crate::kv6::{self, Kv6};
use crate::sprite::Sprite;
use crate::voxel_clip::{self, VoxelClip};
use crate::xform::{BoneXform, Quat};

const MAGIC: [u8; 4] = *b"RKCH";
// v3 (VCL.5): a bone carries a *list* of attachments (each a static KV6
// mesh or an animated voxel clip, with a local offset + playback), and the
// character gains a `VCLP` chunk of embedded clips. v2 (single mesh per
// bone) and v1 (i16 frmval) files are rejected — regenerate them.
const VERSION: u16 = 3;

const TAG_META: [u8; 4] = *b"META";
const TAG_MSHS: [u8; 4] = *b"MSHS";
const TAG_BONS: [u8; 4] = *b"BONS";
const TAG_CLPS: [u8; 4] = *b"CLPS";
/// Embedded animated voxel clips (VCL.5), referenced by [`MeshRef::Clip`].
const TAG_VCLP: [u8; 4] = *b"VCLP";

/// `mesh_kind` discriminant for a static KV6 mesh (index into `MSHS`).
const MESH_KIND_STATIC: u16 = 0;
/// `mesh_kind` discriminant for an animated voxel clip (index into
/// [`Character::voxel_clips`]) — VCL.5.
const MESH_KIND_CLIP: u16 = 1;

/// `kind` discriminant for a skeletal animation clip. Future clip types
/// (e.g. voxel-video) get their own value; an old reader keeps them as
/// [`ClipData::Unknown`].
const CLIP_KIND_SKELETAL: u16 = 0;

/// A parsed rigged-character container.
///
/// Index conventions that the byte layout depends on:
/// - `meshes` is indexed by `mesh_id` ([`MeshRef::Static`]).
/// - `bones` index *is* the canonical bone index — the column index of
///   every clip's `frmval` and of [`KfaSprite::kfaval`], and the target
///   of every [`Hinge::parent`].
#[derive(Debug, Clone)]
pub struct Character {
    /// Human-facing name (`META`). May be empty.
    pub name: String,
    /// World placement passed to [`KfaSprite::new`] (`META`).
    pub root: [f32; 3],
    /// Bone meshes (`MSHS`), indexed by `mesh_id`.
    pub meshes: Vec<Kv6>,
    /// The skeleton (`BONS`); index = canonical bone index.
    pub bones: Vec<Bone>,
    /// Named animation clips (`CLPS`). May be empty (a posable rig with
    /// no baked animation).
    pub clips: Vec<Clip>,
    /// Embedded animated voxel clips (`VCLP`, VCL.5), indexed by
    /// [`MeshRef::Clip`]. May be empty.
    pub voxel_clips: Vec<VoxelClip>,
    /// Unknown top-level chunks preserved verbatim so re-saving with an
    /// older build doesn't strip newer data. Re-emitted after the known
    /// chunks in encounter order. Empty for canonically-written files.
    pub extra_chunks: Vec<([u8; 4], Vec<u8>)>,
}

/// One bone: a name, a list of attachments, and its hinge (VCL.5). A bone
/// may carry several attachments (static meshes and/or animated clips),
/// each positioned by its own `local_offset` relative to the bone — so a
/// flame can hang off a hand alongside the hand mesh. v2 had exactly one
/// mesh per bone; that is now a single [`MeshRef::Static`] attachment at
/// the identity offset.
#[derive(Debug, Clone)]
pub struct Bone {
    /// Human-facing bone name (e.g. `"hand_l"`). May be empty; not
    /// required to be unique.
    pub name: String,
    /// What this bone draws (see [`Attachment`]). May be empty (a pure
    /// transform bone).
    pub attachments: Vec<Attachment>,
    /// Packed hinge, reused from [`kfa`](crate::kfa). `hinge.parent`
    /// references bone indices in [`Character::bones`]; `-1` = root.
    pub hinge: Hinge,
}

/// One thing a bone draws: a mesh/clip reference, a local offset placing
/// it on the bone, and (for clips) playback parameters (VCL.5).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Attachment {
    /// The drawn source — a static KV6 mesh or an animated voxel clip.
    pub target: MeshRef,
    /// Transform applied **on top of** the bone's solved world transform,
    /// positioning/orienting/scaling this attachment relative to the bone.
    /// Identity = sit at the bone origin.
    pub local_offset: BoneXform,
    /// Playback parameters; ignored for a [`MeshRef::Static`] target.
    pub playback: ClipPlayback,
}

impl Attachment {
    /// A static mesh attachment at the identity offset — the v2-equivalent
    /// "one mesh per bone".
    #[must_use]
    pub fn static_mesh(mesh_id: usize) -> Self {
        Self {
            target: MeshRef::Static(mesh_id),
            local_offset: BoneXform::IDENTITY,
            playback: ClipPlayback::default(),
        }
    }

    /// An animated-clip attachment at the identity offset, default playback.
    #[must_use]
    pub fn clip(clip_id: usize) -> Self {
        Self {
            target: MeshRef::Clip(clip_id),
            local_offset: BoneXform::IDENTITY,
            playback: ClipPlayback::default(),
        }
    }
}

/// Playback parameters for a [`MeshRef::Clip`] attachment. The clip's own
/// [`LoopMode`](crate::voxel_clip::LoopMode) governs looping; these only
/// control rate + phase, so the same clip can run fast on one attachment
/// and slow/offset on another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClipPlayback {
    /// Playback speed as Q8 fixed point (`256` = 1.0×). Drives how fast the
    /// clip clock advances.
    pub speed_q8: i32,
    /// Initial clock offset (ms) so several instances of one clip don't
    /// play in lockstep.
    pub start_phase_ms: u32,
}

impl Default for ClipPlayback {
    fn default() -> Self {
        Self {
            speed_q8: 256,
            start_phase_ms: 0,
        }
    }
}

/// Typed reference to what a bone attachment draws. The on-disk
/// `mesh_kind` discriminant selects the variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshRef {
    /// `mesh_kind 0` — index into [`Character::meshes`].
    Static(usize),
    /// `mesh_kind 1` — index into [`Character::voxel_clips`] (VCL.5).
    Clip(usize),
}

/// One named animation clip.
#[derive(Debug, Clone)]
pub struct Clip {
    /// Clip name the host plays it by (e.g. `"walk"`, `"idle"`). May
    /// be empty; not required to be unique.
    pub name: String,
    /// The keyframe payload (or an unknown-kind blob kept for
    /// round-trip) — see [`ClipData`].
    pub data: ClipData,
}

/// A clip's payload, discriminated by the on-disk `kind`.
#[derive(Debug, Clone, PartialEq)]
pub enum ClipData {
    /// `kind 0` — the `frmval` + `seq` pair. `frmval[frame][bone]` is the
    /// bone's local [`BoneXform`] (translation, quaternion rotation, scale);
    /// the inner length equals [`Character::bones`]`.len()`. `seq` matches
    /// [`Kfa::seq`](crate::kfa::Kfa::seq).
    Skeletal {
        /// Keyframe table: `frmval[frame][bone]` local TRS; every inner
        /// row has exactly `Character::bones.len()` entries.
        frmval: Vec<Vec<BoneXform>>,
        /// Playback sequence — `(tim, frm)` entries, same semantics as
        /// [`Kfa::seq`](crate::kfa::Kfa::seq).
        seq: Vec<Seq>,
    },
    /// A clip `kind` this build doesn't model — preserved verbatim so it
    /// survives a load/save cycle.
    Unknown {
        /// The on-disk `kind` discriminant that wasn't recognised.
        kind: u16,
        /// The clip's raw payload bytes, kept for byte-exact re-save.
        bytes: Vec<u8>,
    },
}

/// Errors returned by [`parse`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseError {
    /// First 4 bytes are not the `b"RKCH"` magic.
    BadMagic {
        /// The 4 bytes actually found.
        got: [u8; 4],
    },
    /// `version` field is not one this build understands.
    UnsupportedVersion(u16),
    /// A sequential read ran past EOF.
    Truncated {
        /// Byte offset of the failed read.
        at: usize,
        /// Number of bytes the read required.
        need: usize,
    },
    /// A bone references a `mesh_kind` this build can't render. Hard
    /// error — you can't render what you can't decode.
    UnsupportedMeshKind(u16),
    /// A `Skeletal` clip's `numhin` does not equal `bones.len()`, or it
    /// has frames for a character without bones.
    ClipBoneCountMismatch,
    /// A required chunk (`META` / `MSHS` / `BONS`) was absent.
    MissingChunk([u8; 4]),
    /// An embedded `MSHS` mesh blob failed to parse as a KV6.
    BadMesh(kv6::ParseError),
    /// An embedded `VCLP` clip blob failed to parse as a voxel clip (VCL.5).
    BadClip(voxel_clip::ParseError),
    /// QE.6b - an attachment references a mesh / voxel-clip index past
    /// the corresponding table. Pre-QE.6 this surfaced as a documented
    /// (but wrong: "parse keeps indices in range") panic later, in
    /// `to_kfa_sprite` / the attachment runtime.
    BadAttachmentIndex {
        /// The owning bone.
        bone: usize,
        /// The out-of-range index.
        index: usize,
        /// The referenced table's length (meshes or voxel clips).
        table_len: usize,
    },
    /// QE.6b - a bone hinge whose `parent` is neither `-1` nor a valid
    /// bone index, or whose parent links form a cycle (previously an
    /// OOB panic / infinite loop in the skeleton solve).
    BadSkeleton {
        /// The offending bone.
        bone: usize,
    },
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic { got } => {
                write!(
                    f,
                    "character bad magic: got {got:02x?}, expected {MAGIC:02x?}"
                )
            }
            Self::UnsupportedVersion(v) => {
                write!(
                    f,
                    "character unsupported version {v} (this build reads {VERSION})"
                )
            }
            Self::Truncated { at, need } => {
                write!(f, "character truncated: need {need} bytes at offset {at}")
            }
            Self::UnsupportedMeshKind(k) => {
                write!(f, "character bone references unsupported mesh_kind {k}")
            }
            Self::ClipBoneCountMismatch => {
                write!(f, "character skeletal clip numhin != bones.len()")
            }
            Self::MissingChunk(tag) => {
                write!(
                    f,
                    "character missing required chunk {:?}",
                    String::from_utf8_lossy(tag)
                )
            }
            Self::BadMesh(e) => write!(f, "character embedded kv6 mesh: {e}"),
            Self::BadClip(e) => write!(f, "character embedded voxel clip: {e:?}"),
            Self::BadAttachmentIndex {
                bone,
                index,
                table_len,
            } => write!(
                f,
                "character bone {bone}: attachment index {index} past table of {table_len}"
            ),
            Self::BadSkeleton { bone } => {
                write!(f, "character bone {bone}: parent out of range or cyclic")
            }
        }
    }
}

impl std::error::Error for ParseError {}

crate::bytes::impl_truncated!(ParseError);

/// Parse an `.rkc` file's bytes into a [`Character`].
///
/// Accepts chunks in any order and skips unknown top-level tags (kept in
/// [`Character::extra_chunks`]). `META` / `MSHS` / `BONS` are required.
///
/// # Errors
///
/// Returns [`ParseError`] on a bad magic / unsupported version, a read
/// past EOF, an unsupported `mesh_kind`, a skeletal clip whose bone count
/// disagrees with `BONS`, a missing required chunk, or a malformed
/// embedded KV6 mesh. Note: `Hinge::htype` is *not* validated here — the
/// renderer only implements `htype == 0` (others are treated as no
/// rotation), so non-zero values load but won't animate.
pub fn parse(bytes: &[u8]) -> Result<Character, ParseError> {
    let mut cur = Cursor::new(bytes);
    read_header(&mut cur)?;
    let mut chunks = CharacterChunks::default();
    while cur.remaining() > 0 {
        let tag = cur.read_array()?;
        let len = cur.read_u32()? as usize;
        chunks.insert(tag, cur.read_bytes(len)?);
    }
    let character = chunks.decode()?;
    validate_bones(
        &character.bones,
        character.meshes.len(),
        character.voxel_clips.len(),
    )?;
    Ok(character)
}

fn read_header(cur: &mut Cursor<'_>) -> Result<(), ParseError> {
    let magic = cur.read_array()?;
    if magic != MAGIC {
        return Err(ParseError::BadMagic { got: magic });
    }
    let version = cur.read_u16()?;
    if version != VERSION {
        return Err(ParseError::UnsupportedVersion(version));
    }
    Ok(())
}

/// Chunks can arrive in any order. Keep the last copy of each known tag
/// and preserve unknown chunks in file order for re-serialization.
#[derive(Default)]
struct CharacterChunks<'a> {
    meta: Option<&'a [u8]>,
    mshs: Option<&'a [u8]>,
    bons: Option<&'a [u8]>,
    clps: Option<&'a [u8]>,
    vclp: Option<&'a [u8]>,
    extra: Vec<([u8; 4], Vec<u8>)>,
}

impl<'a> CharacterChunks<'a> {
    fn insert(&mut self, tag: [u8; 4], payload: &'a [u8]) {
        match tag {
            TAG_META => self.meta = Some(payload),
            TAG_MSHS => self.mshs = Some(payload),
            TAG_BONS => self.bons = Some(payload),
            TAG_CLPS => self.clps = Some(payload),
            TAG_VCLP => self.vclp = Some(payload),
            _ => self.extra.push((tag, payload.to_vec())),
        }
    }

    fn decode(self) -> Result<Character, ParseError> {
        let meta = self.meta.ok_or(ParseError::MissingChunk(TAG_META))?;
        let mshs = self.mshs.ok_or(ParseError::MissingChunk(TAG_MSHS))?;
        let bons = self.bons.ok_or(ParseError::MissingChunk(TAG_BONS))?;

        let (name, root) = parse_meta(meta)?;
        let meshes = read_blobs(mshs, kv6::parse, ParseError::BadMesh)?;
        let bones = parse_bons(bons)?;
        let clips = self
            .clps
            .map(|p| parse_clps(p, bones.len()))
            .transpose()?
            .unwrap_or_default();
        let voxel_clips = self
            .vclp
            .map(|p| read_blobs(p, VoxelClip::parse, ParseError::BadClip))
            .transpose()?
            .unwrap_or_default();

        Ok(Character {
            name,
            root,
            meshes,
            bones,
            clips,
            voxel_clips,
            extra_chunks: self.extra,
        })
    }
}

// Check each attachment before the parent of the same bone, preserving
// which error is reported if a file contains several bad references.
fn validate_bones(bones: &[Bone], meshes: usize, clips: usize) -> Result<(), ParseError> {
    for (i, bone) in bones.iter().enumerate() {
        for att in &bone.attachments {
            let (index, table_len) = match att.target {
                MeshRef::Static(i) => (i, meshes),
                MeshRef::Clip(i) => (i, clips),
            };
            if index >= table_len {
                return Err(ParseError::BadAttachmentIndex {
                    bone: i,
                    index,
                    table_len,
                });
            }
        }
        if !bone.hinge.has_valid_parent(bones.len()) {
            return Err(ParseError::BadSkeleton { bone: i });
        }
    }
    if let Some(bone) = kfa::first_hinge_cycle(bones.len(), |i| bones[i].hinge.parent) {
        return Err(ParseError::BadSkeleton { bone });
    }
    Ok(())
}

/// Serialise a [`Character`] back to bytes. Round-trips byte-equally
/// with the canonical output that produced this `Character` via
/// [`parse`].
///
/// # Panics
///
/// Panics if any count (mesh / bone / clip / frame / seq) or byte length
/// does not fit in a `u32`, or if a `Skeletal` clip's `frmval` is not
/// rectangular with row length `bones.len()`. `Character` values produced
/// by [`parse`] always satisfy these.
#[must_use]
pub fn serialize(c: &Character) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());

    write_chunk(&mut out, TAG_META, |b| write_meta(b, c));
    write_chunk(&mut out, TAG_MSHS, |b| {
        write_blobs(b, &c.meshes, kv6::serialize);
    });
    write_chunk(&mut out, TAG_BONS, |b| write_bons(b, c));
    write_chunk(&mut out, TAG_CLPS, |b| write_clps(b, c));
    write_chunk(&mut out, TAG_VCLP, |b| {
        write_blobs(b, &c.voxel_clips, VoxelClip::serialize);
    });

    for (tag, payload) in &c.extra_chunks {
        write_chunk(&mut out, *tag, |b| b.extend_from_slice(payload));
    }

    out
}

impl Character {
    /// Build a renderable [`KfaSprite`]. `clip` selects a `Skeletal`
    /// clip to bake in via [`KfaSprite::set_animation`]; `None` leaves
    /// the sprite in its rest pose for the host to drive `kfaval`
    /// directly. A non-`Skeletal` (`Unknown`) clip selection is ignored
    /// (no animation attached).
    ///
    /// Meshes are cloned per call. Editors that re-pose every frame
    /// should build the sprite once and reuse it.
    ///
    /// # Panics
    ///
    /// Panics if `clip` is out of range, or if a bone's `MeshRef::Static`
    /// index is out of range for [`Character::meshes`]. `Character`
    /// values from [`parse`] keep mesh indices in range.
    #[must_use]
    pub fn to_kfa_sprite(&self, clip: Option<usize>) -> KfaSprite {
        // The hinge solver needs exactly one limb per bone, so this legacy
        // path draws each bone's **first `Static` attachment** (the
        // v2-equivalent single mesh), at the bone's transform. Extra
        // attachments, per-attachment `local_offset`s, and `Clip`
        // attachments are handled by the richer attachment runtime (VCL.6),
        // not by `KfaSprite`. A bone with no static mesh gets an empty limb
        // (draws nothing) to keep the 1:1 bone↔limb mapping.
        let limbs = self
            .bones
            .iter()
            .map(|b| {
                let kv6 = b
                    .attachments
                    .iter()
                    .find_map(|a| match a.target {
                        MeshRef::Static(i) => Some(self.meshes[i].clone()),
                        MeshRef::Clip(_) => None,
                    })
                    .unwrap_or_else(|| Kv6::from_fn(1, 1, 1, |_, _, _| None));
                Sprite::axis_aligned(kv6, self.root)
            })
            .collect();
        let hinges = self.bones.iter().map(|b| b.hinge).collect();
        let mut k = KfaSprite::new(limbs, hinges, self.root);
        if let Some(ci) = clip
            && let ClipData::Skeletal { frmval, seq } = &self.clips[ci].data
        {
            // Clip frames are already per-bone TRS — hand them straight to
            // the poser.
            k.set_animation(frmval.clone(), seq.clone());
        }
        k
    }

    /// Export a **lossy** voxlap-toolchain [`Kfa`] (`.kfa`): the skeleton
    /// plus one clip, referencing a single kv6 by filename.
    ///
    /// voxlap's `.kfa` is fundamentally narrower than this container — it
    /// stores the hinge skeleton and one animation, but points at just
    /// *one* kv6 file (voxlap rigs a single mesh with a per-voxel limb
    /// index, which roxlap deliberately doesn't model). So this export
    /// drops, by design:
    /// - every embedded [`Character::meshes`] mesh — only `kv6_name` (the
    ///   filename voxlap should load) is written. Export the bone meshes
    ///   separately via [`kv6::serialize`] if a tool needs them.
    /// - every clip except `clip`.
    ///
    /// `clip` selects the [`ClipData::Skeletal`] clip whose `frmval` /
    /// `seq` to bake in. `None`, an out-of-range index, or a
    /// non-`Skeletal` clip yields an empty animation table (a posable rig
    /// with no baked motion). Serialise the result with
    /// [`kfa::serialize`](crate::kfa::serialize).
    #[must_use]
    pub fn to_kfa(&self, clip: Option<usize>, kv6_name: impl Into<Vec<u8>>) -> Kfa {
        let hinges = self.bones.iter().map(|b| b.hinge).collect();
        // The `.kfa` file stores one Q15 angle per bone; collapse each TRS to
        // its rotation about the bone's hinge axis (translation / scale /
        // off-axis rotation are dropped — this export is documented as lossy).
        let (frmval, seq) = match clip.and_then(|ci| self.clips.get(ci)) {
            Some(Clip {
                data: ClipData::Skeletal { frmval, seq },
                ..
            }) => {
                let angles = frmval
                    .iter()
                    .map(|row| {
                        row.iter()
                            .enumerate()
                            .map(|(bone, x)| {
                                let v = self.bones[bone].hinge.v[0];
                                x.hinge_angle([v.x, v.y, v.z])
                            })
                            .collect()
                    })
                    .collect();
                (angles, seq.clone())
            }
            _ => (Vec::new(), Vec::new()),
        };
        Kfa {
            kv6_name: kv6_name.into(),
            hinges,
            frmval,
            seq,
        }
    }
}

// --- chunk payload readers ----------------------------------------------

fn parse_meta(payload: &[u8]) -> Result<(String, [f32; 3]), ParseError> {
    let mut cur = Cursor::new(payload);
    let name = read_name(&mut cur)?;
    let root = cur.read_f32x3()?;
    Ok((name, root))
}

/// MSHS and VCLP both contain a count followed by length-prefixed files.
fn read_blobs<T, E>(
    payload: &[u8],
    parse_blob: impl Fn(&[u8]) -> Result<T, E>,
    error: impl Fn(E) -> ParseError,
) -> Result<Vec<T>, ParseError> {
    let mut cur = Cursor::new(payload);
    let count = cur.read_u32()? as usize;
    cur.read_vec(count, 4, |cur| {
        let len = cur.read_u32()? as usize;
        parse_blob(cur.read_bytes(len)?).map_err(&error)
    })
}

fn parse_bons(payload: &[u8]) -> Result<Vec<Bone>, ParseError> {
    let mut cur = Cursor::new(payload);
    let count = cur.read_u32()? as usize;
    cur.read_vec(count, 6 + kfa::HINGE_SIZE, |cur| {
        let name = read_name(cur)?;
        let attach_count = cur.read_u32()? as usize;
        let attachments = cur.read_vec(attach_count, 54, read_attachment)?;
        let hinge = kfa::read_hinge(cur)?;
        Ok(Bone {
            name,
            attachments,
            hinge,
        })
    })
}

/// One attachment: `mesh_kind u16`, `index u32`, `local_offset` (40-byte
/// `BoneXform`), then playback (`speed_q8 i32`, `start_phase_ms u32`).
fn read_attachment(cur: &mut Cursor<'_>) -> Result<Attachment, ParseError> {
    let mesh_kind = cur.read_u16()?;
    let index = cur.read_u32()? as usize;
    let target = match mesh_kind {
        MESH_KIND_STATIC => MeshRef::Static(index),
        MESH_KIND_CLIP => MeshRef::Clip(index),
        other => return Err(ParseError::UnsupportedMeshKind(other)),
    };
    let local_offset = read_bonexform(cur)?;
    let speed_q8 = cur.read_i32()?;
    let start_phase_ms = cur.read_u32()?;
    Ok(Attachment {
        target,
        local_offset,
        playback: ClipPlayback {
            speed_q8,
            start_phase_ms,
        },
    })
}

fn read_name(cur: &mut Cursor<'_>) -> Result<String, OutOfBounds> {
    let len = usize::from(cur.read_u16()?);
    Ok(String::from_utf8_lossy(cur.read_bytes(len)?).into_owned())
}

fn parse_clps(payload: &[u8], numbone: usize) -> Result<Vec<Clip>, ParseError> {
    let mut cur = Cursor::new(payload);
    let count = cur.read_u32()? as usize;
    cur.read_vec(count, 8, |cur| {
        let name = read_name(cur)?;
        let kind = cur.read_u16()?;
        let payload_len = cur.read_u32()? as usize;
        let body = cur.read_bytes(payload_len)?;
        let data = if kind == CLIP_KIND_SKELETAL {
            parse_skeletal(body, numbone)?
        } else {
            ClipData::Unknown {
                kind,
                bytes: body.to_vec(),
            }
        };
        Ok(Clip { name, data })
    })
}

fn parse_skeletal(body: &[u8], numbone: usize) -> Result<ClipData, ParseError> {
    let mut cur = Cursor::new(body);
    let numfrm = cur.read_u32()? as usize;
    let numhin = cur.read_u32()? as usize;
    // Older builds wrote zero bones for a clip without frames. Frames
    // without bones take no bytes, so nothing would bound their count.
    let no_frames = numfrm == 0 && numhin == 0;
    if numhin != numbone && !no_frames || numhin == 0 && numfrm != 0 {
        return Err(ParseError::ClipBoneCountMismatch);
    }
    let frmval = cur.read_rows(numfrm, numhin, 40, read_bonexform)?;
    let seq = kfa::read_sequence(&mut cur)?;
    Ok(ClipData::Skeletal { frmval, seq })
}

/// One per-bone keyframe transform: translation (3), rotation quaternion
/// (x, y, z, w), scale (3) — ten little-endian `f32`s, 40 bytes.
fn read_bonexform(cur: &mut Cursor<'_>) -> Result<BoneXform, OutOfBounds> {
    let t = cur.read_f32x3()?;
    let r = unit_or_identity(Quat::from_xyzw(
        cur.read_f32()?,
        cur.read_f32()?,
        cur.read_f32()?,
        cur.read_f32()?,
    ));
    let s = cur.read_f32x3()?;
    Ok(BoneXform { t, r, s })
}

/// glam's `Quat` expects unit length, which a file need not give. A unit
/// one is kept bit for bit; zero or non-finite becomes the identity.
fn unit_or_identity(q: Quat) -> Quat {
    let len2 = q.length_squared();
    if (len2 - 1.0).abs() <= 1e-6 {
        q
    } else {
        // Scale by the largest component first, so that squaring a huge
        // one can't overflow.
        let c = q.to_array();
        let max = c.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        if q.is_finite() && max > 1e-12 {
            Quat::from_array(c.map(|v| v / max)).normalize()
        } else {
            Quat::IDENTITY
        }
    }
}

fn write_bonexform(out: &mut Vec<u8>, x: &BoneXform) {
    for v in [
        x.t[0], x.t[1], x.t[2], x.r.x, x.r.y, x.r.z, x.r.w, x.s[0], x.s[1], x.s[2],
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

// --- chunk payload writers ----------------------------------------------

/// Emit `tag` + a `u32` length + the payload produced by `body`.
fn write_chunk(out: &mut Vec<u8>, tag: [u8; 4], body: impl FnOnce(&mut Vec<u8>)) {
    out.extend_from_slice(&tag);
    write_chunk_body(out, body);
}

fn write_name(out: &mut Vec<u8>, name: &str) {
    let len = u16::try_from(name.len()).expect("name length must fit in u16");
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(name.as_bytes());
}

fn write_meta(out: &mut Vec<u8>, c: &Character) {
    write_name(out, &c.name);
    for v in c.root {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn write_blobs<T>(out: &mut Vec<u8>, items: &[T], encode: impl Fn(&T) -> Vec<u8>) {
    put_u32_len(out, items.len());
    for item in items {
        let blob = encode(item);
        put_u32_len(out, blob.len());
        out.extend_from_slice(&blob);
    }
}

fn write_bons(out: &mut Vec<u8>, c: &Character) {
    put_u32_len(out, c.bones.len());
    for bone in &c.bones {
        write_name(out, &bone.name);
        put_u32_len(out, bone.attachments.len());
        for a in &bone.attachments {
            write_attachment(out, a);
        }
        kfa::write_hinge(out, &bone.hinge);
    }
}

fn write_attachment(out: &mut Vec<u8>, a: &Attachment) {
    let (kind, index) = match a.target {
        MeshRef::Static(i) => (MESH_KIND_STATIC, i),
        MeshRef::Clip(i) => (MESH_KIND_CLIP, i),
    };
    out.extend_from_slice(&kind.to_le_bytes());
    put_u32_len(out, index);
    write_bonexform(out, &a.local_offset);
    out.extend_from_slice(&a.playback.speed_q8.to_le_bytes());
    out.extend_from_slice(&a.playback.start_phase_ms.to_le_bytes());
}

fn write_clps(out: &mut Vec<u8>, c: &Character) {
    put_u32_len(out, c.clips.len());
    for clip in &c.clips {
        write_name(out, &clip.name);
        match &clip.data {
            ClipData::Skeletal { frmval, seq } => {
                out.extend_from_slice(&CLIP_KIND_SKELETAL.to_le_bytes());
                write_chunk_body(out, |b| write_skeletal(b, frmval, c.bones.len(), seq));
            }
            ClipData::Unknown { kind, bytes } => {
                out.extend_from_slice(&kind.to_le_bytes());
                write_chunk_body(out, |b| b.extend_from_slice(bytes));
            }
        }
    }
}

/// Reserve the length and fill it in once the chunk or clip has been written.
fn write_chunk_body(out: &mut Vec<u8>, body: impl FnOnce(&mut Vec<u8>)) {
    let len_pos = out.len();
    out.extend_from_slice(&0u32.to_le_bytes());
    let start = out.len();
    body(out);
    let len = u32::try_from(out.len() - start).expect("payload length must fit in u32");
    out[len_pos..len_pos + 4].copy_from_slice(&len.to_le_bytes());
}

fn write_skeletal(out: &mut Vec<u8>, frmval: &[Vec<BoneXform>], numhin: usize, seq: &[Seq]) {
    for (i, row) in frmval.iter().enumerate() {
        assert!(
            row.len() == numhin,
            "skeletal frmval[{i}].len() = {} != numhin {numhin}",
            row.len(),
        );
    }
    // Without bones the rows are empty, and the parser rejects them.
    let rows = if numhin == 0 { 0 } else { frmval.len() };
    put_u32_len(out, rows);
    put_u32_len(out, numhin);
    for row in frmval {
        for v in row {
            write_bonexform(out, v);
        }
    }
    kfa::write_sequence(out, seq);
}
