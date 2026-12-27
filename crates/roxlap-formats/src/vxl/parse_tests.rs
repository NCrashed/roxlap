use super::*;

fn file(side: u32, columns: &[u8]) -> Vec<u8> {
    let mut bytes = MAGIC.to_le_bytes().to_vec();
    bytes.extend_from_slice(&side.to_le_bytes());
    bytes.extend_from_slice(&side.to_le_bytes());
    bytes.resize(108, 0);
    bytes.extend_from_slice(columns);
    bytes
}

#[test]
fn rejects_short_headers_before_reading_magic_or_dimensions() {
    let mut bytes = file(2, &[]);
    bytes[0] = 0xff;
    bytes[8] = 3;
    let err = parse(&bytes[..107]).unwrap_err();
    assert_eq!(err, ParseError::TooSmall { got: 107 });
    assert!(err.to_string().contains("107 bytes"));

    let err = parse(&bytes).unwrap_err();
    assert_eq!(err, ParseError::BadMagic { got: 0x0907_20ff });
    assert!(err.to_string().contains("0x090720ff"));

    bytes[0] = 0;
    let err = parse(&bytes).unwrap_err();
    assert_eq!(err, ParseError::NonSquareVsid { x: 2, y: 3 });
    assert!(err.to_string().contains("xdim=2, ydim=3"));
}

#[test]
fn rejects_impossible_sides_before_allocating_the_offset_table() {
    // Regression from fuzzing. A crafted side once reserved side² offsets
    // before comparing the count with the space for slab headers.
    for (vsid, data_len) in [(0, 0), (0, 4), (1, 0), (2, 15), (0xa5a5_a5a5, 43)] {
        let err = parse(&file(vsid, &vec![0xff; data_len])).unwrap_err();
        assert_eq!(err, ParseError::BadVsid { vsid, data_len });
        assert!(err.to_string().contains(&format!("vsid {vsid} ")));
    }
}

#[test]
fn bad_column_reports_the_missing_header_or_incomplete_terminal_slab() {
    let columns = [
        0, 5, 5, 0, 1, 2, 3, 4, // first column
        2, 7, 7, 0, 5, 6, 7, 8, // second column, next header at byte 16
        0, 9, 9, 8, 1, 2, 3, 4, // terminal slab with one colour
    ];
    let bytes = file(2, &columns);
    // Truncating the header or its colour points to the same slab.
    for missing in 1..=8 {
        let err = parse(&bytes[..bytes.len() - missing]).unwrap_err();
        assert_eq!(err, ParseError::BadColumn { idx: 1, at: 16 });
        assert_eq!(
            err.to_string(),
            "vxl column 1: slab walker overran data region at offset 16"
        );
    }
    assert_eq!(
        parse(&bytes).unwrap_err(),
        ParseError::BadColumn { idx: 2, at: 24 }
    );

    // A next pointer can jump past EOF without landing on another header.
    assert_eq!(
        parse(&file(1, &[255, 0, 0, 0])).unwrap_err(),
        ParseError::BadColumn { idx: 0, at: 1020 }
    );
}

#[test]
fn columns_end_at_the_last_colour_and_ignore_trailing_bytes() {
    let columns = [
        0, 255, 253, 0, // empty column
        0, 255, 254, 0, // buried floor without colours
        2, 7, 7, 0, 1, 2, 3, 4, 0, 255, 253, 8, // air below a run
        0, 254, 255, 0, 5, 6, 7, 8, 9, 10, 11, 12, // two floor colours
    ];
    let mut bytes = file(2, &columns);
    let canonical = bytes.clone();
    bytes.extend_from_slice(&[10, 20, 30, 40, 50]);
    let map = parse(&bytes).unwrap();
    assert_eq!(&*map.column_offset, &[0, 4, 8, 20, 32]);
    assert_eq!(&*map.mip_base_offsets, &[0, 5]);
    assert!(map.vbit.is_empty());
    assert_eq!(map.vbiti, 0);
    assert_eq!(&*map.data, &bytes[108..]);
    assert_eq!(serialize(&map), canonical);
}

#[test]
fn a_full_height_floor_has_256_colours() {
    let mut bytes = file(1, &[0, 0, 255, 0]);
    bytes.extend((0u32..256).flat_map(u32::to_le_bytes));
    let map = parse(&bytes).unwrap();
    assert_eq!(&*map.column_offset, &[0, 1028]);
    assert_eq!(map.column_data(0), &bytes[108..]);
    bytes.pop();
    assert_eq!(
        parse(&bytes).unwrap_err(),
        ParseError::BadColumn { idx: 0, at: 0 }
    );
}

#[test]
#[cfg(target_pointer_width = "64")]
fn file_size_must_fit_the_column_offsets() {
    let limit = u32::MAX as usize;
    assert_eq!(check_file_size(limit), Ok(()));
    let err = check_file_size(limit + 1).unwrap_err();
    assert_eq!(err, ParseError::FileTooLarge { got: limit + 1 });
    assert!(err.to_string().contains("4294967296 exceeds 4294967295"));
}

#[test]
fn short_camera_read_reports_the_missing_component() {
    let mut cur = Cursor::new(&[0; 23]);
    let err = ParseError::from(read_dpoint3d(&mut cur).unwrap_err());
    assert_eq!(err, ParseError::Truncated { at: 16, need: 8 });
    assert_eq!(err.to_string(), "vxl truncated: need 8 bytes at offset 16");
}
