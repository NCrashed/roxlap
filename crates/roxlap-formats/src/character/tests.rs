use super::*;
use crate::kfa::Point3;

fn unit_kv6(fill: u32) -> Kv6 {
    // A 1×1×1 model with a single voxel — enough to round-trip.
    Kv6 {
        xsiz: 1,
        ysiz: 1,
        zsiz: 1,
        xpiv: 0.5,
        ypiv: 0.5,
        zpiv: 0.5,
        voxels: vec![kv6::Voxel {
            col: fill,
            z: 0,
            vis: 0x3f,
            dir: 0,
        }],
        xlen: vec![1],
        ylen: vec![vec![1]],
        palette: None,
    }
}

fn hinge(parent: i32) -> Hinge {
    let zero = Point3 {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    let axis = Point3 {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    };
    Hinge {
        parent,
        p: [zero, zero],
        v: [axis, axis],
        vmin: 0,
        vmax: 0,
        htype: 0,
        filler: [0; 7],
    }
}

fn synthetic_character() -> Character {
    Character {
        name: "anasaur".to_string(),
        root: [70.0, -75.0, 50.0],
        meshes: vec![unit_kv6(0x00ff_8040), unit_kv6(0x0010_2030)],
        bones: vec![
            Bone {
                name: "body".to_string(),
                attachments: vec![Attachment::static_mesh(0)],
                hinge: hinge(-1),
            },
            Bone {
                name: "arm".to_string(),
                attachments: vec![Attachment::static_mesh(1)],
                hinge: hinge(0),
            },
        ],
        clips: vec![Clip {
            name: "wave".to_string(),
            // Bones rotate about +z; build rotation-only TRS frames from
            // the wave's Q15 angles.
            data: ClipData::Skeletal {
                frmval: [[0i16, 0], [0, 16000], [0, 0], [0, -16000]]
                    .iter()
                    .map(|[r, a]| {
                        let z = [0.0, 0.0, 1.0];
                        vec![
                            BoneXform::from_hinge_angle(z, *r),
                            BoneXform::from_hinge_angle(z, *a),
                        ]
                    })
                    .collect(),
                seq: vec![
                    Seq { tim: 0, frm: 0 },
                    Seq { tim: 500, frm: 1 },
                    Seq { tim: 1000, frm: 2 },
                    Seq { tim: 1500, frm: 3 },
                    Seq { tim: 2000, frm: !0 },
                ],
            },
        }],
        voxel_clips: Vec::new(),
        extra_chunks: Vec::new(),
    }
}

#[test]
fn character_and_kfa_preserve_the_same_packed_hinge() {
    let mut bytes = serialize(&synthetic_character());
    // The last bone ends just before CLPS in the canonical character.
    let end = find_tag(&bytes, TAG_CLPS);
    let packed = &mut bytes[end - 64..end];
    packed[20..24].copy_from_slice(&(-3.5_f32).to_le_bytes()); // p[1].y
    packed[40..44].copy_from_slice(&0.5_f32.to_le_bytes()); // v[1].x
    packed[52..54].copy_from_slice(&(-123_i16).to_le_bytes());
    packed[54..56].copy_from_slice(&456_i16.to_le_bytes());
    packed[56..].copy_from_slice(&[7, 1, 2, 3, 4, 5, 6, 7]);

    let c = parse(&bytes).unwrap();
    assert_eq!(serialize(&c), bytes);
    let kfa = c.to_kfa(Some(0), b"arm.kv6".to_vec());
    let encoded = crate::kfa::serialize(&kfa);
    let start = 12 + kfa.kv6_name.len() + 64; // header and first hinge
    assert_eq!(&encoded[start..start + 64], &bytes[end - 64..end]);
    let decoded = crate::kfa::parse(&encoded).unwrap();
    let h = decoded.hinges[1];
    assert_eq!(h.p[1].y, -3.5);
    assert_eq!(h.v[1].x, 0.5);
    assert_eq!((h.vmin, h.vmax, h.htype), (-123, 456, 7));
    assert_eq!(h.filler, [1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(decoded.seq, kfa.seq);
}

#[test]
fn roundtrips_byte_equal() {
    let c = synthetic_character();
    let bytes = serialize(&c);
    let parsed = parse(&bytes).expect("parse synthetic");
    let bytes2 = serialize(&parsed);
    assert_eq!(bytes, bytes2, "byte-level round-trip failed");
    assert_eq!(parsed.name, c.name);
    assert_eq!(parsed.root, c.root);
    assert_eq!(parsed.meshes.len(), c.meshes.len());
    assert_eq!(parsed.bones.len(), c.bones.len());
    assert_eq!(parsed.bones[1].name, "arm");
    assert_eq!(parsed.bones[1].attachments[0].target, MeshRef::Static(1));
    assert_eq!(parsed.bones[1].hinge.parent, 0);
    assert_eq!(parsed.clips.len(), 1);
    assert_eq!(parsed.clips[0].data, c.clips[0].data);
    assert!(parsed.voxel_clips.is_empty());
}

#[test]
fn roundtrips_with_clips_and_multi_attachment() {
    use crate::voxel_clip::{LoopMode, VoxelClip, VoxelFrame};
    // A tiny 1-frame clip (1×1×4, one voxel at z=0).
    let frame = VoxelFrame {
        occupancy: vec![1u32],
        colors: vec![0x8011_2233],
        color_offsets: vec![0, 1],
    };
    let clip = VoxelClip::from_frames(
        [1, 1, 4],
        [0.5, 0.5, 2.0],
        1.0,
        LoopMode::Loop,
        &[frame],
        &[],
        33,
        0,
    );

    let mut c = synthetic_character();
    c.voxel_clips = vec![clip];
    // Give the body bone a SECOND attachment: the clip, at a non-identity
    // offset + non-default playback — so a flame hangs off it.
    c.bones[0].attachments.push(Attachment {
        target: MeshRef::Clip(0),
        local_offset: BoneXform {
            t: [1.0, 2.0, 3.0],
            r: Quat::IDENTITY,
            s: [1.0, 1.0, 1.0],
        },
        playback: ClipPlayback {
            speed_q8: 512,
            start_phase_ms: 100,
        },
    });

    let bytes = serialize(&c);
    let parsed = parse(&bytes).expect("parse v3 with clips");
    assert_eq!(serialize(&parsed), bytes, "byte round-trip");

    assert_eq!(parsed.voxel_clips.len(), 1);
    assert_eq!(parsed.voxel_clips[0], c.voxel_clips[0]);

    // body bone: static mesh 0 + clip 0 (multi-attachment).
    let body = &parsed.bones[0].attachments;
    assert_eq!(body.len(), 2);
    assert_eq!(body[0].target, MeshRef::Static(0));
    assert_eq!(body[1].target, MeshRef::Clip(0));
    assert_eq!(body[1].local_offset.t, [1.0, 2.0, 3.0]);
    assert_eq!(
        body[1].playback,
        ClipPlayback {
            speed_q8: 512,
            start_phase_ms: 100,
        }
    );

    // to_kfa_sprite keeps one limb per bone (first static attachment;
    // the clip is the attachment runtime's job).
    let k = parsed.to_kfa_sprite(None);
    assert_eq!(k.limbs.len(), parsed.bones.len());
}

#[test]
fn to_kfa_sprite_builds_renderable() {
    let c = synthetic_character();
    let mut k = c.to_kfa_sprite(Some(0));
    assert_eq!(k.limbs.len(), 2);
    assert_eq!(k.hinges.len(), 2);
    assert_eq!(k.p, c.root);
    // Baked clip advances the child bone away from rest.
    k.animsprite(500);
    assert_ne!(
        k.kfaval[1],
        crate::xform::BoneXform::IDENTITY,
        "baked clip should move the arm bone"
    );

    // Rest pose: no curve attached → animsprite is a no-op.
    let mut rest = c.to_kfa_sprite(None);
    rest.animsprite(500);
    assert_eq!(rest.kfaval[1], crate::xform::BoneXform::IDENTITY);
}

#[test]
fn to_kfa_export_is_lossy_but_valid() {
    let c = synthetic_character();
    let kfa = c.to_kfa(Some(0), "coco.kv6");
    // Skeleton + the selected clip survive; the filename is set.
    assert_eq!(kfa.kv6_name, b"coco.kv6");
    assert_eq!(kfa.hinges.len(), 2);
    assert_eq!(kfa.hinges[1].parent, 0);
    if let ClipData::Skeletal { frmval, seq } = &c.clips[0].data {
        // The .kfa export collapses each TRS to its hinge angle about +z;
        // assert it recovers the angles the frames were built from.
        let z = [0.0, 0.0, 1.0];
        let expected: Vec<Vec<i16>> = frmval
            .iter()
            .map(|row| row.iter().map(|x| x.hinge_angle(z)).collect())
            .collect();
        assert_eq!(kfa.frmval, expected);
        assert_eq!(&kfa.seq, seq);
    } else {
        panic!("clip 0 should be skeletal");
    }
    // The embedded meshes are dropped (lossy) — only the name remains.
    // The result is a well-formed .kfa: serialise + re-parse round-trips.
    let bytes = crate::kfa::serialize(&kfa);
    let reparsed = crate::kfa::parse(&bytes).expect("export round-trips through kfa");
    assert_eq!(reparsed.kv6_name, kfa.kv6_name);
    assert_eq!(reparsed.frmval, kfa.frmval);
    assert_eq!(reparsed.seq, kfa.seq);
}

#[test]
fn to_kfa_without_clip_is_posable() {
    let c = synthetic_character();
    // No clip / out-of-range / Unknown → empty animation table.
    let kfa = c.to_kfa(None, b"x.kv6".to_vec());
    assert_eq!(kfa.hinges.len(), 2);
    assert!(kfa.frmval.is_empty());
    assert!(kfa.seq.is_empty());
    // Still a valid .kfa.
    let bytes = crate::kfa::serialize(&kfa);
    assert!(crate::kfa::parse(&bytes).is_ok());
}

#[test]
fn clips_may_be_empty() {
    let mut c = synthetic_character();
    c.clips.clear();
    let bytes = serialize(&c);
    let parsed = parse(&bytes).expect("parse");
    assert!(parsed.clips.is_empty());
    // Posable rig still builds a sprite.
    let k = parsed.to_kfa_sprite(None);
    assert_eq!(k.limbs.len(), 2);
}

#[test]
fn empty_skeletal_clip_roundtrips_without_bones() {
    let mut c = synthetic_character();
    c.bones.clear();
    c.clips[0].data = ClipData::Skeletal {
        frmval: Vec::new(),
        seq: Vec::new(),
    };
    let parsed = parse(&serialize(&c)).unwrap();
    assert_eq!(parsed.clips[0].data, c.clips[0].data);
}

#[test]
fn unknown_top_level_chunk_is_skipped_and_preserved() {
    let mut bytes = serialize(&synthetic_character());
    // Append a ZZZZ chunk with a 3-byte payload.
    bytes.extend_from_slice(b"ZZZZ");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&[1, 2, 3]);
    let parsed = parse(&bytes).expect("parse with unknown chunk");
    assert_eq!(parsed.bones.len(), 2, "known chunks still parse");
    assert_eq!(parsed.extra_chunks, vec![(*b"ZZZZ", vec![1u8, 2, 3])]);
    // Re-emit preserves it.
    let bytes2 = serialize(&parsed);
    assert_eq!(
        bytes2, bytes,
        "unknown chunk preserved byte-equal on re-save"
    );
}

#[test]
fn unknown_clip_kind_preserved() {
    let mut c = synthetic_character();
    c.clips.push(Clip {
        name: "mystery".to_string(),
        data: ClipData::Unknown {
            kind: 7,
            bytes: vec![9, 8, 7, 6],
        },
    });
    let bytes = serialize(&c);
    let parsed = parse(&bytes).expect("parse");
    // The skeletal clip still loads and plays.
    assert!(matches!(parsed.clips[0].data, ClipData::Skeletal { .. }));
    assert_eq!(
        parsed.clips[1].data,
        ClipData::Unknown {
            kind: 7,
            bytes: vec![9, 8, 7, 6]
        }
    );
    // And re-serialises byte-equal.
    assert_eq!(serialize(&parsed), bytes);
}

#[test]
fn bad_magic_errors() {
    let mut bytes = serialize(&synthetic_character());
    bytes[..4].copy_from_slice(b"BAD!");
    assert!(matches!(parse(&bytes), Err(ParseError::BadMagic { got }) if got == *b"BAD!"));
}

#[test]
fn version_mismatch_errors() {
    let mut bytes = serialize(&synthetic_character());
    // version is the 2 bytes right after the 4-byte magic.
    bytes[4] = 0xff;
    bytes[5] = 0xff;
    assert!(matches!(
        parse(&bytes),
        Err(ParseError::UnsupportedVersion(0xffff))
    ));
}

#[test]
fn truncated_errors() {
    let mut bytes = serialize(&synthetic_character());
    assert!(matches!(
        parse(&bytes[..bytes.len() - 4]),
        Err(ParseError::Truncated { .. })
    ));
    let at = bytes.len();
    bytes.push(b'X');
    assert!(matches!(
        parse(&bytes),
        Err(ParseError::Truncated { at: pos, need: 4 }) if pos == at
    ));
}

#[test]
fn last_clip_table_wins_and_reports_clip_errors() {
    let mut bytes = serialize(&synthetic_character());
    // Replace the empty VCLP with one complete but invalid file.
    write_chunk(&mut bytes, TAG_VCLP, |out| {
        out.extend_from_slice(&1_u32.to_le_bytes());
        out.extend_from_slice(&4_u32.to_le_bytes());
        out.extend_from_slice(b"BAD!");
    });
    assert!(matches!(parse(&bytes), Err(ParseError::BadClip(_))));
}

#[test]
fn missing_required_chunk_errors() {
    // A minimal valid header with no chunks at all.
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&MAGIC);
    bytes.extend_from_slice(&VERSION.to_le_bytes());
    assert!(matches!(
        parse(&bytes),
        Err(ParseError::MissingChunk(TAG_META))
    ));
}

#[test]
fn unsupported_mesh_kind_errors() {
    let mut bytes = serialize(&synthetic_character());
    // Flip the first attachment's mesh_kind to an undefined value (2;
    // 0 = Static, 1 = Clip are both valid). The BONS payload begins:
    //   tag(4) len(4) count(4) name_len(2) name("body"=4) attach_count(4)
    //   kind(2)...
    let pos = find_tag(&bytes, *b"BONS");
    let kind_off = pos + 8 + 4 + 2 + 4 + 4;
    bytes[kind_off] = 2;
    bytes[kind_off + 1] = 0;
    assert!(matches!(
        parse(&bytes),
        Err(ParseError::UnsupportedMeshKind(2))
    ));
}

#[test]
fn clip_bone_count_mismatch_errors() {
    let c = synthetic_character();
    let mut bytes = serialize(&c);
    let numhin = first_clip_body(&bytes, &c) + 4;
    assert_eq!(bytes[numhin], 2);
    bytes[numhin] = 1;
    assert!(matches!(
        parse(&bytes),
        Err(ParseError::ClipBoneCountMismatch)
    ));
}

/// Offset of the first clip's frame count, followed by its bone count.
fn first_clip_body(bytes: &[u8], c: &Character) -> usize {
    // tag, length and clip count, then the name, kind and body length.
    find_tag(bytes, *b"CLPS") + 12 + 2 + c.clips[0].name.len() + 2 + 4
}

#[test]
fn clip_without_frames_round_trips() {
    let mut c = synthetic_character();
    c.clips.truncate(1);
    c.clips[0].data = ClipData::Skeletal {
        frmval: Vec::new(),
        seq: Vec::new(),
    };
    let mut bytes = serialize(&c);
    assert_eq!(parse(&bytes).unwrap().clips[0].data, c.clips[0].data);
    // Older builds stored zero bones here.
    let numhin = first_clip_body(&bytes, &c) + 4;
    assert_eq!(bytes[numhin], 2);
    bytes[numhin] = 0;
    assert_eq!(parse(&bytes).unwrap().clips[0].data, c.clips[0].data);
}

/// Such frames take no bytes, so a tiny file could ask for billions.
#[test]
fn frames_without_bones_are_rejected() {
    let mut c = synthetic_character();
    c.bones.clear();
    c.clips.truncate(1);
    c.clips[0].data = ClipData::Skeletal {
        frmval: vec![Vec::new(); 3],
        seq: Vec::new(),
    };
    let mut bytes = serialize(&c);
    assert!(parse(&bytes).is_ok(), "the writer drops empty rows");
    let numfrm = first_clip_body(&bytes, &c);
    for count in [1, u32::MAX] {
        bytes[numfrm..numfrm + 4].copy_from_slice(&count.to_le_bytes());
        assert!(matches!(
            parse(&bytes),
            Err(ParseError::ClipBoneCountMismatch)
        ));
    }
}

#[test]
fn bad_embedded_mesh_errors() {
    let mut bytes = serialize(&synthetic_character());
    // Corrupt the first embedded kv6's magic. MSHS payload begins:
    //   tag(4) len(4) count(4) blob_len(4) <kv6 magic 4 bytes>
    let pos = find_tag(&bytes, *b"MSHS");
    let kv6_magic_off = pos + 8 + 4 + 4;
    bytes[kv6_magic_off] ^= 0xff;
    assert!(matches!(parse(&bytes), Err(ParseError::BadMesh(_))));
}

/// Find the byte offset of a top-level chunk `tag` in a serialised
/// character (walks the chunk list from the 6-byte header).
fn find_tag(bytes: &[u8], tag: [u8; 4]) -> usize {
    let mut pos = 6; // magic(4) + version(2)
    while pos + 8 <= bytes.len() {
        let here = &bytes[pos..pos + 4];
        let len = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        if here == tag {
            return pos;
        }
        pos += 8 + len;
    }
    panic!("tag {tag:?} not found");
}

// ---- QE.6b adversarial characters: error, never panic/hang ----

#[test]
fn parse_rejects_out_of_range_attachment_index() {
    // Pre-QE.6b: parse accepted this and to_kfa_sprite / the
    // attachment runtime panicked out-of-bounds later.
    let mut c = synthetic_character();
    for index in [2, 99] {
        c.bones[1].attachments = vec![Attachment::static_mesh(index)];
        assert!(matches!(
            parse(&serialize(&c)),
            Err(ParseError::BadAttachmentIndex {
                bone: 1,
                index: bad,
                table_len: 2,
            }) if bad == index
        ));
    }
}

#[test]
fn parse_rejects_bad_or_cyclic_bone_skeleton() {
    // Out-of-range parent (pre-QE.6b: OOB panic in the solve).
    let mut c = synthetic_character();
    for parent in [-2, 2, 42] {
        c.bones[1].hinge.parent = parent;
        assert!(matches!(
            parse(&serialize(&c)),
            Err(ParseError::BadSkeleton { bone: 1 })
        ));
    }
    // Cyclic parents (pre-QE.6b: the loader hung forever).
    let mut c = synthetic_character();
    c.bones[0].hinge.parent = 1;
    assert!(matches!(
        parse(&serialize(&c)),
        Err(ParseError::BadSkeleton { bone: 0 })
    ));
}

#[test]
fn file_rotations_are_made_unit() {
    let unit = Quat::from_xyzw(0.0, 0.6, 0.0, 0.8);
    assert_eq!(unit_or_identity(unit), unit);
    let scaled = Quat::from_xyzw(0.0, 0.0, 0.0, 2.0);
    assert_eq!(unit_or_identity(scaled), Quat::IDENTITY);
    let huge = Quat::from_xyzw(1e20, 0.0, 0.0, 1e20);
    let quarter = Quat::from_xyzw(1.0, 0.0, 0.0, 1.0).normalize();
    assert_eq!(unit_or_identity(huge), quarter);
    for bad in [0.0, f32::NAN, f32::INFINITY] {
        let q = Quat::from_xyzw(bad, 0.0, 0.0, 0.0);
        assert_eq!(unit_or_identity(q), Quat::IDENTITY);
    }
}
