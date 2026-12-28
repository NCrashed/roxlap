use super::*;

/// Fuzz regression (2026-07-06): zero hinges + a huge frame count.
/// Frame rows are 2 bytes × hinges, so with zero hinges nothing is
/// ever read and the row loop ran `numfrm` times — an OOM. Must
/// fail as `FramesWithoutHinges` before the loop.
#[test]
fn zero_hinge_frames_are_rejected_not_looped() {
    let mut bytes = 0x6b6c_774bu32.to_le_bytes().to_vec(); // magic
    bytes.extend_from_slice(&0u32.to_le_bytes()); // name_len
    bytes.extend_from_slice(&0u32.to_le_bytes()); // numhin
    bytes.extend_from_slice(&0x6c77_4b00u32.to_le_bytes()); // numfrm ≈ 1.8e9
    assert!(matches!(
        parse(&bytes),
        Err(ParseError::FramesWithoutHinges {
            numfrm: 0x6c77_4b00
        })
    ));
}

fn synthetic_kfa() -> Kfa {
    Kfa {
        kv6_name: b"anasaur.kv6".to_vec(),
        hinges: vec![
            Hinge {
                parent: -1,
                p: [
                    Point3 {
                        x: 0.0,
                        y: 0.0,
                        z: 0.0,
                    },
                    Point3 {
                        x: 1.0,
                        y: 0.0,
                        z: 0.0,
                    },
                ],
                v: [
                    Point3 {
                        x: 0.0,
                        y: 1.0,
                        z: 0.0,
                    },
                    Point3 {
                        x: 0.0,
                        y: 0.0,
                        z: 1.0,
                    },
                ],
                vmin: -180,
                vmax: 180,
                htype: 0,
                filler: [0; 7],
            },
            Hinge {
                parent: 0,
                p: [
                    Point3 {
                        x: 0.5,
                        y: 0.0,
                        z: 0.0,
                    },
                    Point3 {
                        x: 0.5,
                        y: 1.0,
                        z: 0.0,
                    },
                ],
                v: [
                    Point3 {
                        x: 1.0,
                        y: 0.0,
                        z: 0.0,
                    },
                    Point3 {
                        x: 0.0,
                        y: 1.0,
                        z: 0.0,
                    },
                ],
                vmin: -90,
                vmax: 90,
                htype: 1,
                // Non-zero filler tests round-trip preservation.
                filler: [0xde, 0xad, 0xbe, 0xef, 0xca, 0xfe, 0xba],
            },
        ],
        frmval: vec![vec![0, 0], vec![45, -30], vec![90, -60], vec![135, -90]],
        seq: vec![
            Seq { tim: 0, frm: 0 },
            Seq { tim: 100, frm: 1 },
            Seq { tim: 200, frm: 2 },
            Seq { tim: 300, frm: 3 },
        ],
    }
}

#[test]
fn synthetic_roundtrips_byte_equal() {
    let kfa = synthetic_kfa();
    let bytes = serialize(&kfa);
    let parsed = parse(&bytes).expect("parse synthetic");
    let bytes2 = serialize(&parsed);
    assert_eq!(bytes, bytes2, "byte-level round-trip failed");
    // Spot-check the structural round-trip too.
    assert_eq!(parsed.kv6_name, kfa.kv6_name);
    assert_eq!(parsed.hinges.len(), kfa.hinges.len());
    assert_eq!(parsed.frmval, kfa.frmval);
    assert_eq!(parsed.seq, kfa.seq);
}

#[test]
fn hinge_size_matches_voxlap_packed_layout() {
    // 4 (parent) + 24 (p[2]) + 24 (v[2]) + 2 (vmin) + 2 (vmax)
    //   + 1 (htype) + 7 (filler) = 64.
    assert_eq!(HINGE_SIZE, 64);
    // And we serialise exactly that many bytes per hinge.
    let kfa = synthetic_kfa();
    let bytes = serialize(&kfa);
    // 4 magic + 4 name_len + 11 name + 4 numhin = 23 bytes header.
    let header = 4 + 4 + kfa.kv6_name.len() + 4;
    let after_hinges = header + kfa.hinges.len() * HINGE_SIZE;
    // Re-parse and verify the second hinge's filler matches what we set.
    let parsed = parse(&bytes).expect("parse synthetic");
    assert_eq!(
        parsed.hinges[1].filler,
        [0xde, 0xad, 0xbe, 0xef, 0xca, 0xfe, 0xba]
    );
    // Sanity: total size must include numfrm field after hinges.
    assert!(bytes.len() > after_hinges + 4);
}

#[test]
fn parse_bad_magic_fails() {
    let mut bytes = serialize(&synthetic_kfa());
    bytes[0] ^= 0xff;
    let err = parse(&bytes).unwrap_err();
    assert!(matches!(err, ParseError::BadMagic { .. }));
    assert_eq!(
        err.to_string(),
        "kfa bad magic: got 0x6b6c77b4, expected 0x6b6c774b"
    );
}

#[test]
fn parse_truncated_in_hinge_table_fails() {
    let bytes = serialize(&synthetic_kfa());
    // Truncate inside the first hinge.
    let truncated = &bytes[..30];
    let err = parse(truncated).unwrap_err();
    assert!(matches!(err, ParseError::Truncated { .. }));
    assert_eq!(err.to_string(), "kfa truncated: need 4 bytes at offset 27");
}

fn hinge_with_parent(parent: i32) -> Hinge {
    let p = Point3 {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    Hinge {
        parent,
        p: [p, p],
        v: [Point3 { x: 1.0, ..p }; 2],
        vmin: 0,
        vmax: 0,
        htype: 0,
        filler: [0; 7],
    }
}

/// `sort_hinges` puts roots at high indices and children at low.
/// 3-bone chain: root → child1 → child2.
#[test]
#[allow(clippy::cast_sign_loss)] // p >= 0 checked at the assert site
fn sort_hinges_three_bone_chain() {
    let hinges = [-1, 0, 1].map(hinge_with_parent);
    let sort = sort_hinges(&hinges);
    // Walking sort[i] for i=n-1..=0 must visit each bone's parent
    // before the bone itself.
    let mut seen = [false; 3];
    for k in (0..3).rev() {
        let j = sort[k];
        seen[j] = true;
        let p = hinges[j].parent;
        if p >= 0 {
            assert!(
                seen[p as usize],
                "bone {j}'s parent {p} not yet visited at descent step k={k}"
            );
        }
    }
}

// --- animsprite playback ------------------------------------------

fn two_bone_sprite() -> KfaSprite {
    let mesh = crate::kv6::Kv6::from_fn(1, 1, 1, |_, _, _| None);
    let limb = crate::sprite::Sprite::axis_aligned(mesh, [0.0; 3]);
    let hinges = vec![hinge_with_parent(-1), hinge_with_parent(0)];
    KfaSprite::new(vec![limb; 2], hinges, [0.0; 3])
}

fn rotating_sprite(angles: &[i16], seq: Vec<Seq>) -> KfaSprite {
    let mut sprite = two_bone_sprite();
    let frames = angles
        .iter()
        .map(|&angle| {
            let child = BoneXform::from_hinge_angle([1.0, 0.0, 0.0], angle);
            vec![BoneXform::IDENTITY, child]
        })
        .collect();
    sprite.set_animation(frames, seq);
    sprite
}

/// Recover bone `i`'s Q15 hinge angle about the test axis (`+x`) from its
/// resolved `kfaval` — the inverse of how the helper builds keyframes.
fn angle_of(kfa: &KfaSprite, i: usize) -> i16 {
    kfa.kfaval[i].hinge_angle([1.0, 0.0, 0.0])
}

/// Half-way through a single 0→16384 segment a free hinge sits at
/// exactly 8192, and the root bone is left untouched.
#[test]
fn animsprite_lerps_free_hinge_midpoint() {
    // Free hinge: vmin == vmax.
    let mut kfa = rotating_sprite(
        &[0, 16384],
        vec![Seq { tim: 0, frm: 0 }, Seq { tim: 1000, frm: 1 }],
    );
    kfa.animsprite(500);
    assert_eq!(kfa.kfatim, 500, "time cursor advanced by ti");
    assert_eq!(angle_of(&kfa, 0), 0, "root bone untouched");
    // nlerp at t=0.5 of two same-axis rotations is exact, so the midpoint
    // is still 8192 (45°).
    assert!(
        (i32::from(angle_of(&kfa, 1)) - 8192).abs() <= 2,
        "child at midpoint"
    );
}

/// A free hinge interpolating 30000 → -30000 takes the *short* way
/// (through ±32768), not the long way through 0 — so the midpoint
/// lands at the wrap boundary, not near 0.
#[test]
fn animsprite_free_hinge_takes_shortest_wrap() {
    let mut kfa = rotating_sprite(
        &[30000, -30000],
        vec![Seq { tim: 0, frm: 0 }, Seq { tim: 1000, frm: 1 }],
    );
    kfa.animsprite(500);
    // nlerp takes the short arc (the quaternions are flipped to the same
    // hemisphere), so the midpoint lands at the ±180° wrap, not near 0.
    assert!(
        i32::from(angle_of(&kfa, 1)).abs() >= 32000,
        "midpoint at the wrap"
    );
}

/// `seq[].frm < 0` is a `!target` jump: advancing time past the
/// jump entry loops back to `target` and keeps consuming `ti`.
#[test]
fn animsprite_follows_loop_jump_entry() {
    let mut kfa = rotating_sprite(
        &[0, 16384],
        vec![
            Seq { tim: 0, frm: 0 },
            Seq { tim: 1000, frm: 1 },
            // Jump back to seq entry 0 (== !0 == -1).
            Seq { tim: 2000, frm: !0 },
        ],
    );
    // 2500 ms: 0→1000 (seg 0), 1000→2000 hits the jump → loop to 0,
    // then 500 ms more into the first segment again.
    kfa.animsprite(2500);
    assert_eq!(kfa.kfatim, 500, "looped back and advanced 500 ms");
}

fn moving_sprite(keys: &[(i32, i32)]) -> KfaSprite {
    let mut sprite = two_bone_sprite();
    let frames = [0.0, 12.0, 20.0, 32.0].map(|x| {
        let pose = BoneXform {
            t: [x, -x, 0.0],
            s: [1.0, x + 1.0, 2.0],
            ..BoneXform::IDENTITY
        };
        vec![pose; 2]
    });
    let seq = keys.iter().map(|&(tim, frm)| Seq { tim, frm }).collect();
    sprite.set_animation(frames.into(), seq);
    sprite
}

#[test]
fn animsprite_cross_fades_from_the_previous_segment_and_leaves_roots_alone() {
    let mut sprite = moving_sprite(&[(0, 0), (100, 1), (200, !0), (300, 3)]);
    let root = sprite.frmval[2][0];
    sprite.kfaval[0] = root;
    sprite.okfatim = 25;
    sprite.kfatim = 200;
    sprite.animsprite(50);
    // A quarter of 0 → 12 gives 3. Blend that halfway toward 32.
    assert_eq!(sprite.kfaval[1].t, [17.5, -17.5, 0.0]);
    assert_eq!(sprite.kfaval[1].s, [1.0, 18.5, 2.0]);
    assert_eq!(sprite.kfaval[0], root);
    assert_eq!((sprite.kfatim, sprite.okfatim), (250, 25));

    // A marker on the previous timeline takes its destination directly.
    sprite.okfatim = 225;
    sprite.animsprite(0);
    assert_eq!(sprite.kfaval[1], sprite.frmval[3][1]);
}

#[test]
fn animsprite_cross_fades_from_the_first_pose_before_the_first_key() {
    let mut sprite = moving_sprite(&[(10, 1), (20, 2), (30, !0), (40, 3)]);
    // The default previous time (0) precedes this clip's first key.
    sprite.kfatim = 30;
    sprite.animsprite(5);
    assert_eq!(sprite.kfaval[1].t, [22.0, -22.0, 0.0]);
}

#[test]
fn animsprite_resolves_a_loop_target_by_sequence_index_on_both_timelines() {
    let mut sprite = moving_sprite(&[(0, 3), (100, 1), (200, !0), (300, 2)]);
    sprite.animsprite(150);
    assert_eq!(sprite.kfaval[1].t, [22.0, -22.0, 0.0]);
    sprite.okfatim = 150;
    sprite.kfatim = 225;
    sprite.animsprite(0);
    assert_eq!(sprite.kfaval[1].t, [21.5, -21.5, 0.0]);

    sprite.kfatim = 150;
    sprite.animsprite(50);
    assert_eq!(sprite.kfatim, 0);
    assert_eq!(sprite.kfaval[1], sprite.frmval[3][1]);
    sprite.animsprite(425);
    assert_eq!(sprite.kfatim, 25);
    assert_eq!(sprite.kfaval[1].t, [27.0, -27.0, 0.0]);
}

#[test]
fn animsprite_stops_before_a_self_jump_and_holds_the_last_pose() {
    let mut sprite = moving_sprite(&[(0, 2), (100, !1)]);
    sprite.animsprite(75);
    assert_eq!(sprite.kfatim, 75);
    assert_eq!(sprite.kfaval[1], sprite.frmval[2][1]);
    sprite.animsprite(25);
    assert_eq!(sprite.kfatim, 75);

    let mut sprite = moving_sprite(&[(0, 2), (100, 3)]);
    sprite.animsprite(101);
    assert_eq!(sprite.kfatim, 100);
    assert_eq!(sprite.kfaval[1], sprite.frmval[3][1]);
}

#[test]
fn animsprite_quantizes_the_fraction_before_blending() {
    let mut sprite = moving_sprite(&[(0, 0), (3, 3)]);
    sprite.animsprite(1);
    // Truncate one third to 16 fractional bits before applying the translation.
    let x = 32.0 * 21845.0 / 65536.0;
    assert_eq!(sprite.kfaval[1].t, [x, -x, 0.0]);
    sprite.animsprite(-1);
    assert_eq!(sprite.kfatim, 1);
}

#[test]
fn animsprite_holds_single_keys_and_zero_duration_segments() {
    for keys in [&[(0, 1)][..], &[(0, 1), (0, 2)]] {
        let mut sprite = moving_sprite(keys);
        sprite.animsprite(5);
        assert_eq!(sprite.kfatim, 0);
        assert_eq!(sprite.kfaval[1], sprite.frmval[1][1]);
    }
}

#[test]
fn animsprite_stops_on_a_repeated_timestamp_and_samples_its_last_key() {
    let mut sprite = moving_sprite(&[(0, 3), (1, 0), (1, 2), (4, 1)]);
    sprite.animsprite(3);
    assert_eq!(sprite.kfatim, 1);
    assert_eq!(sprite.kfaval[1], sprite.frmval[2][1]);
    sprite.animsprite(3);
    assert_eq!(sprite.kfaval[1], sprite.frmval[1][1]);
}

/// The time stays at the last key reached.
#[test]
fn animsprite_stops_at_a_jump_to_itself_or_past_the_sequence() {
    for target in [1, 2, 9] {
        let mut sprite = moving_sprite(&[(0, 3), (10, !target)]);
        sprite.animsprite(15);
        assert_eq!(sprite.kfatim, 0);
        assert_eq!(sprite.kfaval[1], sprite.frmval[3][1]);
    }
}

#[test]
fn animsprite_preserves_the_authored_rotation_at_a_key() {
    let mut sprite = moving_sprite(&[(0, 2), (10, 0), (20, 1)]);
    let half = core::f32::consts::FRAC_1_SQRT_2;
    // Even a zero-weight nlerp would renormalize the stored rotation.
    sprite.frmval[0][1].r = crate::xform::Quat::from_xyzw(half, 0.0, 0.0, half);
    sprite.animsprite(10);
    assert_eq!(sprite.kfaval[1], sprite.frmval[0][1]);
}

#[test]
fn animsprite_uses_frame_zero_for_a_lone_blend_marker() {
    let mut sprite = moving_sprite(&[(0, !0)]);
    sprite.animsprite(1);
    assert_eq!(sprite.kfaval[1], sprite.frmval[0][1]);
}

/// With no curve attached, animsprite leaves kfaval alone so hosts
/// that drive kfaval[] directly are unaffected.
#[test]
fn animsprite_no_curve_is_noop() {
    for (angles, keys) in [
        (&[][..], Vec::new()),
        (&[0], Vec::new()),
        (&[], vec![Seq { tim: 0, frm: 0 }]),
    ] {
        let mut kfa = rotating_sprite(angles, keys);
        kfa.kfaval[1] = BoneXform::from_hinge_angle([1.0, 0.0, 0.0], 1234);
        kfa.animsprite(500);
        assert_eq!(angle_of(&kfa, 1), 1234);
        assert_eq!(kfa.kfatim, 0);
    }
}

// ---- QE.6b adversarial skeletons: error, never panic/hang ----

fn kfa_with_hinges(hinges: Vec<Hinge>) -> Vec<u8> {
    serialize(&Kfa {
        kv6_name: b"x.kv6".to_vec(),
        hinges,
        frmval: Vec::new(),
        seq: Vec::new(),
    })
}

#[test]
fn an_empty_rig_accepts_only_an_empty_frame_table() {
    let mut bytes = kfa_with_hinges(Vec::new());
    assert!(parse(&bytes).unwrap().frmval.is_empty());
    // The last two fields of this file are the frame and sequence counts.
    let frame_count = bytes.len() - 8;
    bytes[frame_count..frame_count + 4].copy_from_slice(&1_u32.to_le_bytes());
    let err = parse(&bytes).unwrap_err();
    assert_eq!(err, ParseError::FramesWithoutHinges { numfrm: 1 });
    assert_eq!(err.to_string(), "kfa declares 1 frame(s) but zero hinges");
}

#[test]
fn parse_rejects_out_of_range_hinge_parent() {
    // Pre-QE.6b: an OOB panic later, in sort_hinges.
    let bytes = kfa_with_hinges(vec![hinge_with_parent(5)]);
    let err = parse(&bytes).unwrap_err();
    assert_eq!(
        err,
        ParseError::BadHingeParent {
            hinge: 0,
            parent: 5
        }
    );
    assert_eq!(err.to_string(), "kfa hinge 0: parent 5 out of range");
    let bytes = kfa_with_hinges(vec![hinge_with_parent(-2)]);
    assert!(matches!(
        parse(&bytes),
        Err(ParseError::BadHingeParent { .. })
    ));
}

#[test]
fn parse_rejects_cyclic_hinge_parents() {
    // Pre-QE.6b: the loader hung forever (sort_hinges never
    // converged) - a denial-of-service on load.
    let bytes = kfa_with_hinges(vec![hinge_with_parent(1), hinge_with_parent(0)]);
    assert!(matches!(parse(&bytes), Err(ParseError::HingeCycle { .. })));
    // Self-parent is the 1-cycle.
    let bytes = kfa_with_hinges(vec![hinge_with_parent(0)]);
    let err = parse(&bytes).unwrap_err();
    assert_eq!(err, ParseError::HingeCycle { hinge: 0 });
    assert_eq!(err.to_string(), "kfa hinge 0: parent links form a cycle");
}

#[test]
fn parse_survives_absurd_counts_without_alloc_bomb() {
    // A tiny buffer claiming u32::MAX hinges must fail as
    // Truncated - not attempt a ~275 GiB Vec::with_capacity.
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&MAGIC.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes()); // name_len
    bytes.extend_from_slice(&u32::MAX.to_le_bytes()); // numhin
    assert!(matches!(parse(&bytes), Err(ParseError::Truncated { .. })));
}
