use super::*;
use crate::vxl::{EMPTY_COLUMN_SLAB, slng};

const AIR: &[i32] = &[MAXZDIM, MAXZDIM];
const SOLID: &[i32] = &[0, MAXZDIM];

fn encode(
    spans: &[i32],
    neighbours: [&[i32]; 4],
    original: &[u8],
    mut colour: impl FnMut(i32) -> i32,
) -> Vec<[u8; 4]> {
    let mut buf = [0xcc; MAXCSIZ];
    let mut callback = |x, y, z| {
        assert_eq!((x, y), (4, 9));
        colour(z)
    };
    let written = compilerle(spans, neighbours, &mut buf, original, [4, 9], &mut callback);
    assert_eq!(
        slng(&buf[..written]),
        written,
        "allocator must recover the full length"
    );
    let mut back = [0; 258];
    expandrle(&buf[..written], &mut back);
    assert!(back.starts_with(spans));
    assert!(buf[written..].iter().all(|&b| b == 0xcc));
    buf[..written].as_chunks::<4>().0.to_vec()
}

#[test]
fn empty_and_full_height_columns_have_unambiguous_terminators() {
    assert_eq!(
        encode(AIR, [AIR; 4], &[], |_| panic!()),
        [EMPTY_COLUMN_SLAB]
    );
    for end in [254, 255, 256] {
        let spans = [0, end, MAXZDIM, MAXZDIM];
        let used = if end == MAXZDIM { 2 } else { 4 };
        let words = encode(&spans[..used], [AIR; 4], &EMPTY_COLUMN_SLAB, |z| z + 1);
        assert_eq!(words[0], [255, 0, 253, 0]);
        let mut i = 1;
        for z in 0..end {
            if z == 254 {
                assert_eq!(
                    words[i],
                    [if end == 255 { 2 } else { 0 }, 254, (end - 1) as u8, 254]
                );
                i += 1;
            }
            assert_eq!(words[i], (z + 1).to_le_bytes());
            i += 1;
        }
        if end < MAXZDIM {
            assert_eq!(words[i..], [[0, 255, 253, end as u8]]);
        } else {
            assert_eq!(words.len(), i);
        }
    }
}

#[test]
fn any_one_neighbour_can_expose_two_ceiling_lists() {
    for side in 0..4 {
        let mut neighbours = [SOLID; 4];
        neighbours[side] = &[0, 12, 14, 16, 19, MAXZDIM];
        let mut calls = Vec::new();
        let words = encode(
            &[10, 20, MAXZDIM, MAXZDIM],
            neighbours,
            &EMPTY_COLUMN_SLAB,
            |z| {
                calls.push(z);
                z
            },
        );
        assert_eq!(calls, [10, 12, 13, 16, 17, 18, 19]);
        assert_eq!(words[0], [4, 10, 10, 0]);
        assert_eq!(words[4], [5, 14, 13, 14]);
        assert_eq!(words[9], [0, 255, 253, 20]);
    }
}

#[test]
fn an_exposed_tail_gives_its_last_colour_to_the_bottom_slab() {
    let neighbours: [&[i32]; 4] = [&[0, 253, MAXZDIM, MAXZDIM]; 4];
    let words = encode(&[10, MAXZDIM], neighbours, &EMPTY_COLUMN_SLAB, |z| z);
    assert_eq!(
        words,
        [
            [4, 10, 10, 0],
            [10, 0, 0, 0],
            [253, 0, 0, 0],
            [254, 0, 0, 0],
            [0, 255, 255, 255],
            [255, 0, 0, 0],
        ]
    );
    // Skipping a buried stretch directly to 255 ends the column.
    let neighbours: [&[i32]; 4] = [&[0, 255, MAXZDIM, MAXZDIM]; 4];
    assert_eq!(
        encode(&[10, MAXZDIM], neighbours, &EMPTY_COLUMN_SLAB, |z| z),
        [[0, 10, 10, 0], [10, 0, 0, 0]]
    );
}

#[test]
fn original_records_win_and_unpainted_edits_inherit_the_nearest_rgb() {
    let original = [
        [4, 10, 11, 0],
        [0, 0, 0, 128],
        [11, 1, 0, 135],
        [15, 2, 0, 130],
        [0, 20, 20, 16],
        [20, 3, 0, 133],
    ];
    let mut calls = Vec::new();
    let words = encode(
        &[9, 22, MAXZDIM, MAXZDIM],
        [AIR; 4],
        original.as_flattened(),
        |z| {
            calls.push(z);
            if z == 12 { 42 } else { i32::MIN }
        },
    );
    assert_eq!(calls, [9, 12, 13, 14, 16, 17, 18, 19, 21]);
    assert_eq!(words[1], original[2], "skip a zero-RGB neighbour");
    assert_eq!(words[2], original[1], "keep an exact zero-RGB record");
    assert_eq!(words[4], 42i32.to_le_bytes());
    assert_eq!(words[5], original[2], "on a tie prefer the smaller z");
    assert_eq!(words[6], original[3]);
    assert_eq!(words[7], original[3]);
    assert_eq!(words[10], original[5]);
    assert_eq!(words[13], original[5]);
    let blank = encode(
        &[2, 3, MAXZDIM, MAXZDIM],
        [AIR; 4],
        &EMPTY_COLUMN_SLAB,
        |_| i32::MIN,
    );
    assert_eq!(blank[1], i32::MIN.to_le_bytes());
}

#[test]
fn a_run_ending_above_air_keeps_its_last_colour_even_when_buried() {
    let spans = [10, 20, MAXZDIM, MAXZDIM];
    let words = encode(&spans, [SOLID; 4], &EMPTY_COLUMN_SLAB, |z| z);
    assert_eq!(
        words,
        [
            [3, 10, 10, 0],
            [10, 0, 0, 0],
            [19, 0, 0, 0],
            [0, 255, 253, 20]
        ]
    );

    // A neighbouring run ending at 11 exposes z=11 itself.
    let neighbours: [&[i32]; 4] = [&[0, 11, MAXZDIM, MAXZDIM]; 4];
    let words = encode(&spans, neighbours, &EMPTY_COLUMN_SLAB, |z| z);
    assert_eq!(words[0], [11, 10, 19, 0]);
}

#[test]
fn split_limit_counts_words_in_the_current_slab_only() {
    let words = encode(&[0, 1, 2, MAXZDIM], [AIR; 4], &EMPTY_COLUMN_SLAB, |z| z + 1);
    assert_eq!(words[0], [2, 0, 0, 0]);
    assert_eq!(words[2], [0, 2, 255, 1]);
    assert_eq!(words.len(), 257);
}

#[test]
fn splitting_a_long_ceiling_keeps_the_buried_gap_out_of_the_floor() {
    // Only z = 1 is buried. The first header, one floor record and 253
    // ceiling records fill all 255 words before the final voxel.
    let rock = VoxColor::rgb(10, 20, 30);
    let mut world = Vxl::empty(4);
    world.reserve_edit_capacity(16 * MAXCSIZ);
    set_rect(&mut world, [0, 0, 0], [3, 3, 1], Some(rock));
    set_rect(&mut world, [1, 1, 2], [1, 1, 255], Some(rock));
    assert_eq!(&world.column_data(5)[..4], &[255, 0, 0, 0]);
    assert_eq!(world.voxel_color(1, 1, 1), None);
    for z in [0, 2, 254, 255] {
        assert_eq!(world.voxel_color(1, 1, z), Some(rock));
    }
    world.generate_mips(3);
    assert_eq!(world.mip_count(), 3);
}
