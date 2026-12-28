use roxlap_formats::voxel_clip::{DecodedClip, LoopMode, VoxelClip, VoxelFrame};

use super::*;

/// Build a [`VoxelFrame`] from a dense `fill(x, y, z)`.
pub(super) fn clip_frame(
    dims: [u32; 3],
    fill: impl Fn(u32, u32, u32) -> Option<u32>,
) -> VoxelFrame {
    let words = dims[2].div_ceil(32) as usize;
    let mut frame = VoxelFrame {
        occupancy: vec![0; (dims[0] * dims[1]) as usize * words],
        colors: vec![],
        color_offsets: vec![0],
    };
    for y in 0..dims[1] {
        for x in 0..dims[0] {
            let column = (x + y * dims[0]) as usize * words;
            for z in 0..dims[2] {
                if let Some(color) = fill(x, y, z) {
                    frame.occupancy[column + (z >> 5) as usize] |= 1 << (z & 31);
                    frame.colors.push(color);
                }
            }
            frame.color_offsets.push(frame.colors.len() as u32);
        }
    }
    frame
}

pub(super) fn two_frame_clip(dims: [u32; 3], a: VoxelFrame, b: VoxelFrame) -> DecodedClip {
    let pivot = dims.map(|d| d as f32 / 2.0);
    VoxelClip::from_frames(dims, pivot, 1.0, LoopMode::Loop, &[a, b], &[], 33, 0)
        .decode()
        .unwrap()
}

#[test]
fn clip_flipbook_draws_and_replaces_frames() {
    const RED: u32 = 0x80_FF_00_00;
    const GREEN: u32 = 0x80_00_FF_00;
    let dims = [8, 8, 8];
    let clip = two_frame_clip(
        dims,
        clip_frame(dims, |_, _, z| (z < 4).then_some(RED)),
        clip_frame(dims, |_, _, z| (z >= 4).then_some(GREEN)),
    );
    let mut book = ClipFlipbook::from_decoded(&clip);
    assert_eq!(book.frame_count(), 2);
    // Colours drawn, other than the black background.
    let colors = |book: &ClipFlipbook, frame| {
        let mut image = Frame::new(0, f32::INFINITY);
        let [s, h, f] = IDENTITY;
        let wrote = book.draw_frame(
            &mut image.fb,
            &mut image.zb,
            SIZE as usize,
            SIZE,
            SIZE,
            &cam_looking_y(),
            &settings(),
            frame,
            [0.0, 40.0, 0.0],
            s,
            h,
            f,
            0,
        );
        image.fb.retain(|&p| p != 0);
        assert_eq!(image.fb.len(), wrote as usize);
        image.fb.dedup();
        image.fb
    };
    assert_eq!(colors(&book, 0), [RED]);
    assert_eq!(colors(&book, 1), [GREEN]);
    assert!(colors(&book, 2).is_empty() && book.frame(2).is_none());

    let green = book.frame(1).unwrap().clone();
    assert!(book.set_frame(0, green.clone()));
    assert_eq!(colors(&book, 0), [GREEN]);
    assert!(!book.set_frame(9, green), "no such frame");
}
