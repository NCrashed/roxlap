use super::*;

/// `assets/coco.kv6`, produced from `coco.kvx` via SLAB6.
const COCO_KV6: &[u8] = include_bytes!("../../../../assets/coco.kv6");

#[test]
fn procedural_builders_sample_each_coordinate_once_in_file_order() {
    use std::cell::Cell;

    for mode in 0..3 {
        let calls = Cell::new(0);
        let fill = |x, y, z| {
            let i = calls.get();
            assert_eq!((x, y, z), (i / 12, i / 4 % 3, i % 4));
            calls.set(i + 1);
            (x != 2).then_some(VoxColor(i))
        };
        let model = match mode {
            0 => Kv6::from_fn(5, 3, 4, fill),
            1 => Kv6::from_fn_shaded(5, 3, 4, fill),
            _ => Kv6::from_fn_keep_interior(5, 3, 4, fill, |_| true),
        };
        assert_eq!(calls.get(), 60);
        assert_eq!(model.xlen, [12, 12, 0, 12, 12]);
        assert_eq!(model.ylen[2], [0, 0, 0]);
        assert_eq!(
            model.voxels[0].col, 0,
            "black with zero brightness is solid"
        );
        assert_eq!(model.voxels[24].col, 36);
        assert_eq!([model.xpiv, model.ypiv, model.zpiv], [2.5, 1.5, 2.0]);
    }
}

#[test]
fn shaded_faces_and_normals_follow_a_cavity_across_slices() {
    let model = Kv6::from_fn_shaded(5, 5, 5, |x, y, z| {
        ([x, y, z] != [2, 2, 2]).then_some(VoxColor(x * 100 + y * 10 + z))
    });
    for (col, face, normal) in [
        (122, 2, [1., 0., 0.]),
        (322, 1, [-1., 0., 0.]),
        (212, 8, [0., 1., 0.]),
        (232, 4, [0., -1., 0.]),
        (221, 32, [0., 0., 1.]),
        (223, 16, [0., 0., -1.]),
    ] {
        let voxel = model
            .voxels
            .iter()
            .find(|v| v.col == col)
            .expect("cavity wall");
        assert_eq!(voxel.vis, face);
        assert_eq!(voxel.dir, crate::equivec::nearest_dir(normal));
    }
    assert_eq!(model.xlen, [25, 17, 20, 17, 25]);
    assert_eq!(model.ylen[2], [5, 3, 4, 3, 5]);
}

#[test]
fn interiors_cross_word_boundaries_in_both_directions() {
    let fill = |x: u32, y: u32, z: u32| Some(VoxColor((x * 3 + y) * 65 + z));
    let shaded = Kv6::from_fn_shaded(3, 3, 65, fill);
    assert_eq!(shaded.ylen[1], [65, 2, 65]);
    assert_eq!(color_at(&shaded, 1, 1, 31), None);
    assert_eq!(color_at(&shaded, 1, 1, 32), None);
    assert_eq!(color_at(&shaded, 1, 1, 64), fill(1, 1, 64));

    // A missing bit at the start of the next word exposes the last
    // cell in this one, even though bit zero of this word is solid.
    let gap = Kv6::from_fn(
        3,
        3,
        65,
        |x, y, z| {
            if z == 32 { None } else { fill(x, y, z) }
        },
    );
    assert_eq!(color_at(&gap, 1, 1, 31), fill(1, 1, 31));
    assert_eq!(color_at(&gap, 1, 1, 33), fill(1, 1, 33));

    let kept = Kv6::from_fn_keep_interior(3, 3, 65, fill, |col| {
        assert_eq!(col.0 / 65, 4, "only the central column can be enclosed");
        let z = col.0 % 65;
        assert!((1..64).contains(&z));
        z == 32
    });
    assert_eq!(kept.ylen[1], [65, 3, 65]);
    assert_eq!(color_at(&kept, 1, 1, 32), fill(1, 1, 32));
    assert_eq!(color_at(&kept, 1, 1, 31), None);
}

#[test]
fn cached_gradients_match_the_direction_table() {
    for x in -9..=9 {
        for y in -9..=9 {
            for z in -9..=9 {
                let n = [x, y, z];
                assert_eq!(
                    gradient_dir(n),
                    crate::equivec::nearest_dir(n.map(|v| v as f32)),
                    "{n:?}"
                );
            }
        }
    }
}

#[test]
fn empty_axes_leave_the_other_run_tables_intact() {
    for [nx, ny, nz] in [[0, 2, 3], [3, 0, 2], [2, 3, 0]] {
        let model = Kv6::from_fn_shaded(nx, ny, nz, |_, _, _| panic!("empty model"));
        assert!(model.voxels.is_empty());
        assert_eq!(model.xlen, vec![0; nx as usize]);
        assert_eq!(model.ylen, vec![vec![0; ny as usize]; nx as usize]);
    }
}

#[test]
fn solid_cube_builder_is_surface_only_and_consistent() {
    let cube = Kv6::solid_cube(4, VoxColor(0x8012_3456));
    assert_eq!((cube.xsiz, cube.ysiz, cube.zsiz), (4, 4, 4));
    // Pivot at the geometric centre.
    assert!((cube.xpiv - 2.0).abs() < f32::EPSILON);

    // Surface-only: a solid 4³ has 64 voxels, minus the 2³ interior
    // shell core (all six neighbours occupied) = 56 emitted.
    assert_eq!(cube.voxels.len(), 64 - 8);
    assert!(
        cube.voxels
            .iter()
            .all(|v| v.vis == 63 && v.col == 0x8012_3456)
    );

    // Run tables match the format contract.
    assert_eq!(cube.xlen.len(), 4);
    assert_eq!(cube.ylen.len(), 4);
    assert!(cube.ylen.iter().all(|row| row.len() == 4));
    let xlen_sum: usize = cube.xlen.iter().map(|&n| n as usize).sum();
    let ylen_sum: usize = cube
        .ylen
        .iter()
        .flat_map(|r| r.iter())
        .map(|&n| n as usize)
        .sum();
    assert_eq!(xlen_sum, cube.voxels.len());
    assert_eq!(ylen_sum, cube.voxels.len());
}

/// `from_fn_keep_interior` retains enclosed voxels whose colour the
/// predicate accepts — the storage policy for `BlendMode::Volumetric`
/// bodies (keep translucent interiors, still cull opaque ones).
#[test]
fn from_fn_keep_interior_retains_matching_interiors() {
    let col = VoxColor(0x8012_3456);
    // All-solid 4³: from_fn culls the 2³ interior (56 voxels); keeping the
    // interior gives the full 64.
    let shell = Kv6::from_fn(4, 4, 4, |_, _, _| Some(col));
    assert_eq!(shell.voxels.len(), 64 - 8, "from_fn is surface-only");

    let filled = Kv6::from_fn_keep_interior(4, 4, 4, |_, _, _| Some(col), |c| c == col);
    assert_eq!(filled.voxels.len(), 64, "keep_interior retains all 64");
    // The dead-centre voxel (1,1,1) is fully enclosed — absent in the
    // shell, present when kept.
    assert_eq!(color_at(&shell, 1, 1, 1), None);
    assert_eq!(color_at(&filled, 1, 1, 1), Some(col));

    // A predicate that rejects the colour culls interiors as usual.
    let culled = Kv6::from_fn_keep_interior(4, 4, 4, |_, _, _| Some(col), |_| false);
    assert_eq!(
        culled.voxels.len(),
        64 - 8,
        "predicate=false ⇒ surface-only"
    );
}

/// Decode the colour stored at local `(tx, ty, tz)`, or `None` if
/// no surface voxel sits there.
fn color_at(kv6: &Kv6, tx: u32, ty: u32, tz: u32) -> Option<VoxColor> {
    let mut vi = 0usize;
    for x in 0..kv6.xsiz {
        for y in 0..kv6.ysiz {
            let len = kv6.ylen[x as usize][y as usize] as usize;
            for _ in 0..len {
                let v = kv6.voxels[vi];
                if x == tx && y == ty && u32::from(v.z) == tz {
                    return Some(VoxColor(v.col));
                }
                vi += 1;
            }
        }
    }
    None
}

#[test]
fn carve_sphere_exposes_interior_with_colfunc() {
    const BASE: VoxColor = VoxColor(0x8011_2233);
    // A full solid 16³ cube — its occupancy predicate is "all".
    let mut cube = Kv6::from_fn_shaded(16, 16, 16, |_, _, _| Some(BASE));
    // Custom pivot to verify carve preserves it.
    cube.xpiv = 1.0;
    cube.ypiv = 2.0;
    cube.zpiv = 3.0;

    // colfunc encodes kv6-local coords into the low 24 bits so we
    // can assert the closure sees local (not some shifted) coords.
    let encode = |x: i32, y: i32, z: i32| VoxColor(((x << 16) | (y << 8) | z) as u32);
    cube.carve_sphere_with_colfunc([8, 8, 8], 4, |_, _, _| true, encode);

    // Sphere centre removed.
    assert_eq!(color_at(&cube, 8, 8, 8), None);
    // (8,8,3) sits just below the carved range (its +z neighbour
    // (8,8,4) is carved): solid, freshly exposed → colfunc colour
    // at its LOCAL coords.
    assert_eq!(color_at(&cube, 8, 8, 3), Some(encode(8, 8, 3)));
    // An original face voxel far from the cut keeps its colour.
    assert_eq!(color_at(&cube, 0, 8, 8), Some(BASE));

    // Pivot preserved across the rebuild.
    assert!((cube.xpiv - 1.0).abs() < f32::EPSILON);
    assert!((cube.ypiv - 2.0).abs() < f32::EPSILON);
    assert!((cube.zpiv - 3.0).abs() < f32::EPSILON);

    // Run tables stay consistent with the voxel list.
    let xlen_sum: usize = cube.xlen.iter().map(|&n| n as usize).sum();
    assert_eq!(xlen_sum, cube.voxels.len());
}

#[test]
fn carve_sphere_respects_caller_solid_predicate() {
    const BASE: VoxColor = VoxColor(0x80AA_BBCC);
    // Build from a half-solid predicate (only x < 8 solid), and
    // pass the SAME predicate as `solid`. A carve centred in the
    // solid half must not resurrect the air half.
    let solid = |x: i32, _y: i32, _z: i32| (0..8).contains(&x);
    #[allow(clippy::cast_sign_loss)]
    let mut m = Kv6::from_fn_shaded(16, 16, 16, |x, _, _| solid(x as i32, 0, 0).then_some(BASE));
    m.carve_sphere_with_colfunc([4, 8, 8], 3, solid, |_, _, _| VoxColor(0x8000_FF00));
    // Air half stays air (never solid → never emitted).
    assert_eq!(color_at(&m, 12, 8, 8), None);
    // Carved centre gone.
    assert_eq!(color_at(&m, 4, 8, 8), None);
}

#[test]
fn built_cube_round_trips_through_serialize_parse() {
    let cube = Kv6::solid_cube(5, VoxColor(0x80AB_CDEF));
    let bytes = serialize(&cube);
    let back = parse(&bytes).expect("parse built cube");
    assert_eq!(back.xsiz, cube.xsiz);
    assert_eq!(back.voxels.len(), cube.voxels.len());
    assert_eq!(
        serialize(&back),
        bytes,
        "serialize is stable across round-trip"
    );
}

#[test]
fn from_fn_skips_air_and_keeps_z_order() {
    // A single occupied column at (0,0,*): two voxels (z=0,1), both
    // surface; ordered ascending z.
    let kv6 = Kv6::from_fn(1, 1, 2, |_, _, _| Some(VoxColor(0x8000_FF00)));
    assert_eq!(kv6.voxels.len(), 2);
    assert_eq!(kv6.voxels[0].z, 0);
    assert_eq!(kv6.voxels[1].z, 1);
    assert_eq!(kv6.xlen, vec![2]);
    assert_eq!(kv6.ylen, vec![vec![2]]);
}

#[test]
fn parse_coco_header() {
    let kv6 = parse(COCO_KV6).expect("parse coco.kv6");
    assert_eq!(kv6.xsiz, 9);
    assert_eq!(kv6.ysiz, 11);
    assert_eq!(kv6.zsiz, 9);
    // Pivots are stored as f32 in kv6 (vs 8.8 fixed in kvx).
    assert!((kv6.xpiv - 2.0).abs() < f32::EPSILON);
    assert!((kv6.ypiv - 3.0).abs() < f32::EPSILON);
    assert!((kv6.zpiv - 9.0).abs() < f32::EPSILON);
    assert_eq!(kv6.voxels.len(), 148);
}

#[test]
fn coco_voxel_counts_consistent() {
    let kv6 = parse(COCO_KV6).expect("parse coco.kv6");
    assert_eq!(kv6.xlen.len(), kv6.xsiz as usize);
    assert_eq!(kv6.ylen.len(), kv6.xsiz as usize);
    for row in &kv6.ylen {
        assert_eq!(row.len(), kv6.ysiz as usize);
    }
    let xlen_sum: u64 = kv6.xlen.iter().map(|&n| u64::from(n)).sum();
    let ylen_sum: u64 = kv6
        .ylen
        .iter()
        .flat_map(|row| row.iter().map(|&n| u64::from(n)))
        .sum();
    let nv = kv6.voxels.len() as u64;
    assert_eq!(xlen_sum, nv);
    assert_eq!(ylen_sum, nv);
}

#[test]
fn from_fn_shaded_keeps_from_fn_geometry() {
    // Shading must not change which voxels are emitted or the run
    // tables — only vis/dir. (A hollow shell: surface of a 5³ cube.)
    let fill = |x: u32, y: u32, z: u32| {
        let on_face = x == 0 || x == 4 || y == 0 || y == 4 || z == 0 || z == 4;
        on_face.then_some(VoxColor(0x80_44_55_66))
    };
    let flat = Kv6::from_fn(5, 5, 5, fill);
    let shaded = Kv6::from_fn_shaded(5, 5, 5, fill);
    assert_eq!(flat.voxels.len(), shaded.voxels.len());
    assert_eq!(flat.xlen, shaded.xlen);
    assert_eq!(flat.ylen, shaded.ylen);
    for (f, s) in flat.voxels.iter().zip(&shaded.voxels) {
        assert_eq!((f.col, f.z), (s.col, s.z));
    }
    // And shading actually varied dir (not all 0 like from_fn).
    assert!(
        shaded.voxels.iter().any(|v| v.dir != 0),
        "from_fn_shaded left every dir flat"
    );
    assert!(flat.voxels.iter().all(|v| v.dir == 0 && v.vis == 63));
}

#[test]
fn from_fn_shaded_column_z_faces() {
    // A 1×1×2 stack: lower voxel's +z face and upper's -z face are
    // internal (the two touch); the four side faces + the outer z
    // face are exposed. Validates the VIS_*_Z constants' internal
    // consistency against the neighbour checks.
    let kv = Kv6::from_fn_shaded(1, 1, 2, |_, _, _| Some(VoxColor(0x80_80_80_80)));
    assert_eq!(kv.voxels.len(), 2);
    let (lower, upper) = (&kv.voxels[0], &kv.voxels[1]); // ascending z
    assert_eq!(lower.z, 0);
    assert_eq!(upper.z, 1);
    assert_eq!(lower.vis & VIS_POS_Z, 0, "lower +z should be internal");
    assert_eq!(lower.vis & VIS_NEG_Z, VIS_NEG_Z, "lower -z exposed");
    assert_eq!(upper.vis & VIS_NEG_Z, 0, "upper -z should be internal");
    assert_eq!(upper.vis & VIS_POS_Z, VIS_POS_Z, "upper +z exposed");
    // All four side faces exposed on both.
    let sides = VIS_NEG_X | VIS_POS_X | VIS_NEG_Y | VIS_POS_Y;
    assert_eq!(lower.vis & sides, sides);
    assert_eq!(upper.vis & sides, sides);
}

/// CALIBRATION: confirm every `vis` face bit matches voxlap's
/// authored convention, against `coco.kv6`. When two voxels are
/// stored adjacent along an axis, the face between them is internal,
/// so the corresponding bit must be clear in the authored `vis` —
/// interior-independent (the shared face is internal regardless of
/// any unstored solid), so it pins all six bits without needing
/// coco's full solid. (We don't assert the converse: a missing
/// stored neighbour may still be solid interior, leaving the bit
/// legitimately clear.)
#[test]
fn coco_vis_matches_authored_all_faces() {
    use std::collections::HashMap;
    let kv6 = parse(COCO_KV6).expect("parse coco.kv6");
    let mut pos: HashMap<(u32, u32, u32), u8> = HashMap::new();
    let mut vi = 0usize;
    for x in 0..kv6.xsiz {
        for y in 0..kv6.ysiz {
            let len = kv6.ylen[x as usize][y as usize] as usize;
            for _ in 0..len {
                pos.insert((x, y, u32::from(kv6.voxels[vi].z)), kv6.voxels[vi].vis);
                vi += 1;
            }
        }
    }
    let mut checked = 0u32;
    for (&(x, y, z), &vis) in &pos {
        let mut chk = |present: bool, bit: u8, face: &str| {
            if present {
                assert_eq!(
                    vis & bit,
                    0,
                    "coco ({x},{y},{z}): {face} internal but bit set"
                );
                checked += 1;
            }
        };
        chk(pos.contains_key(&(x + 1, y, z)), VIS_POS_X, "+x");
        chk(x > 0 && pos.contains_key(&(x - 1, y, z)), VIS_NEG_X, "-x");
        chk(pos.contains_key(&(x, y + 1, z)), VIS_POS_Y, "+y");
        chk(y > 0 && pos.contains_key(&(x, y - 1, z)), VIS_NEG_Y, "-y");
        chk(pos.contains_key(&(x, y, z + 1)), VIS_POS_Z, "+z");
        chk(z > 0 && pos.contains_key(&(x, y, z - 1)), VIS_NEG_Z, "-z");
    }
    assert!(
        checked > 100,
        "expected many adjacent faces in coco, got {checked}"
    );
}

#[test]
fn recompute_surface_matches_from_fn_shaded() {
    // recompute_surface on a flat-built model must reproduce exactly
    // what from_fn_shaded would have emitted (same vis + dir).
    let fill = |x: u32, y: u32, z: u32| {
        let cx = x as f32 - 4.0;
        let cy = y as f32 - 4.0;
        let cz = z as f32 - 4.0;
        (cx * cx + cy * cy + cz * cz <= 16.0).then_some(VoxColor(0x80_30_60_90))
    };
    let shaded = Kv6::from_fn_shaded(9, 9, 9, fill);
    let mut edited = Kv6::from_fn(9, 9, 9, fill); // flat vis/dir
    edited.recompute_surface(|x, y, z| {
        x >= 0 && y >= 0 && z >= 0 && fill(x as u32, y as u32, z as u32).is_some()
    });
    assert_eq!(edited.voxels.len(), shaded.voxels.len());
    for (e, s) in edited.voxels.iter().zip(&shaded.voxels) {
        assert_eq!((e.vis, e.dir), (s.vis, s.dir), "voxel z={}", e.z);
    }
}

#[test]
fn from_fn_shaded_slab_top_normal_points_up() {
    use crate::equivec::univec;
    // A solid slab filling z in [2,9]; the z=2 surface (smallest z =
    // "up" in voxlap z-down) faces empty above, so its outward normal
    // points toward -z. Check an interior-of-face voxel.
    let kv = Kv6::from_fn_shaded(8, 8, 12, |_, _, z| {
        (2..=9).contains(&z).then_some(VoxColor(0x80_aa_aa_aa))
    });
    let v = kv
        .voxels
        .iter()
        .enumerate()
        .find_map(|(i, v)| {
            // recover (x,y) for voxel i
            let mut acc = 0usize;
            for x in 0..kv.xsiz as usize {
                for (y, &len) in kv.ylen[x].iter().enumerate().take(kv.ysiz as usize) {
                    let len = len as usize;
                    if i < acc + len {
                        return (x == 4 && y == 4 && v.z == 2).then_some(*v);
                    }
                    acc += len;
                }
            }
            None
        })
        .expect("centre top-face voxel present");
    let n = univec()[v.dir as usize];
    assert!(
        n[2] < -0.5,
        "top-face normal should point -z (up), got {n:?}"
    );
}

#[test]
fn coco_palette_present_and_matches_kvx() {
    let kv6 = parse(COCO_KV6).expect("parse coco.kv6");
    let pal = kv6.palette.as_ref().expect("SPal trailer present");
    // First palette entry from the hex dump matches coco.kvx's first.
    assert_eq!((pal[0].r, pal[0].g, pal[0].b), (0x3f, 0x19, 0x19));
}

#[test]
fn coco_first_voxel_packed_colour() {
    let kv6 = parse(COCO_KV6).expect("parse coco.kv6");
    // From the hex dump: 60 a4 fc 80 → little-endian u32 0x80fca460.
    // High bit 0x80000000 is the brightness flag the engine sets on
    // every coloured voxel.
    let v0 = kv6.voxels[0];
    assert_eq!(v0.col, 0x80fc_a460);
    assert_eq!(v0.col & 0x8000_0000, 0x8000_0000);
}

#[test]
fn coco_roundtrips_byte_equal() {
    let kv6 = parse(COCO_KV6).expect("parse coco.kv6");
    let out = serialize(&kv6);
    assert_eq!(out.len(), COCO_KV6.len(), "length differs");
    assert_eq!(out.as_slice(), COCO_KV6, "byte content differs");
}

#[test]
fn only_a_complete_spal_trailer_supplies_a_palette() {
    let body = COCO_KV6.len() - 772;
    for end in [body, body + 3, body + 4, COCO_KV6.len() - 1] {
        let model = parse(&COCO_KV6[..end]).unwrap();
        assert!(model.palette.is_none());
        assert_eq!(serialize(&model), COCO_KV6[..body]);
    }
    let mut bytes = COCO_KV6.to_vec();
    bytes[body] = b'X';
    assert!(parse(&bytes).unwrap().palette.is_none());
    bytes[body] = b'S';
    bytes.push(0xff);
    assert_eq!(serialize(&parse(&bytes).unwrap()), COCO_KV6);
}

#[test]
fn truncation_reports_the_first_incomplete_field() {
    let model = Kv6::solid_box(1, 2, 1, VoxColor::rgb(10, 20, 30));
    let bytes = serialize(&model);
    // Two voxel records, one x count and two y counts.
    let mut at = 32;
    for need in [4, 2, 1, 1, 4, 2, 1, 1, 4, 2, 2] {
        for end in at..at + need {
            assert_eq!(
                parse(&bytes[..end]).unwrap_err(),
                ParseError::Truncated { at, need }
            );
        }
        at += need;
    }
    assert_eq!(at, bytes.len());
    assert_eq!(serialize(&parse(&bytes).unwrap()), bytes);
}

#[test]
fn parse_truncated_header_fails() {
    let err = parse(&[0u8; 16]).unwrap_err();
    assert_eq!(err, ParseError::TooSmall { got: 16 });
    assert!(err.to_string().contains("16 bytes"));
}

#[test]
fn parse_bad_magic_fails() {
    let mut bad = COCO_KV6.to_vec();
    bad[0] = b'X';
    let err = parse(&bad).unwrap_err();
    assert_eq!(err, ParseError::BadMagic { got: *b"Xvxl" });
    assert!(err.to_string().contains("0x58,0x76,0x78,0x6c"));
}

/// QE.6b — a 36-byte file claiming `u32::MAX` voxels (≈32 GiB of
/// records) must fail as `Truncated`, not allocation-bomb the
/// process on `Vec::with_capacity` first.
#[test]
fn parse_survives_absurd_numvoxs_without_alloc_bomb() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"Kvxl");
    for dim in [1u32, 1, 1] {
        bytes.extend_from_slice(&dim.to_le_bytes());
    }
    for piv in [0f32, 0.0, 0.0] {
        bytes.extend_from_slice(&piv.to_le_bytes());
    }
    bytes.extend_from_slice(&u32::MAX.to_le_bytes()); // numvoxs
    let err = parse(&bytes).unwrap_err();
    assert!(matches!(err, ParseError::Truncated { .. }));
    assert!(err.to_string().contains("offset 32"));
}

#[test]
fn carving_with_a_huge_radius_empties_the_model() {
    for radius in [50_000, u32::MAX] {
        let mut kv6 = Kv6::solid_cube(3, VoxColor(0x8012_3456));
        kv6.carve_sphere_with_colfunc([1; 3], radius, |_, _, _| true, |_, _, _| VoxColor(0));
        assert!(kv6.voxels.is_empty(), "radius {radius}");
    }
}
