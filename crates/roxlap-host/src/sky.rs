//! Sky textures. Across a texture is height, from the horizon to straight
//! up, and down it is direction, once around the camera.

use roxlap_core::sky::Sky;

const SKY_PNG: &[u8] = include_bytes!("../../../assets/sky.png");

/// `assets/sky.png`, or a plain gradient if it can't be used.
pub fn panorama() -> Sky {
    decode(SKY_PNG).unwrap_or_else(|e| {
        eprintln!("sky.png: {e}, using a gradient");
        Sky::blue_gradient()
    })
}

fn decode(bytes: &[u8]) -> Result<Sky, String> {
    let mut reader = png::Decoder::new(std::io::Cursor::new(bytes))
        .read_info()
        .map_err(|e| e.to_string())?;
    let mut data = vec![0; reader.output_buffer_size().ok_or("too large")?];
    let info = reader.next_frame(&mut data).map_err(|e| e.to_string())?;
    let channels = match (info.color_type, info.bit_depth) {
        (png::ColorType::Rgb, png::BitDepth::Eight) => 3,
        (png::ColorType::Rgba, png::BitDepth::Eight) => 4,
        other => return Err(format!("{other:?} is not 8-bit RGB or RGBA")),
    };
    let pixels = data[..info.buffer_size()]
        .chunks_exact(channels)
        .map(|p| pack([p[0], p[1], p[2]]))
        .collect();
    Ok(Sky::from_pixels(pixels, info.width, info.height))
}

/// A checkerboard that shows distortions. Each quarter of the horizon has
/// its own colour: red towards +x, green +y, blue -x and yellow -y. The
/// horizon is white and straight up is black.
pub fn checkerboard() -> Sky {
    const WIDTH: u32 = 64;
    const HEIGHT: u32 = 256;
    const QUARTERS: [[u8; 3]; 4] = [
        [0xe0, 0x40, 0x40],
        [0x40, 0xe0, 0x40],
        [0x40, 0x40, 0xe0],
        [0xe0, 0xd0, 0x40],
    ];
    let pixels = (0..HEIGHT)
        .flat_map(|y| (0..WIDTH).map(move |x| (x, y)))
        .map(|(x, y)| {
            let color = QUARTERS[(y / (HEIGHT / 4)) as usize];
            pack(match x {
                0 => [0xff; 3],
                x if x == WIDTH - 1 => [0; 3],
                x if (x / 8 + y / 16) % 2 == 1 => color.map(|c| c / 4),
                _ => color,
            })
        })
        .collect();
    Sky::from_pixels(pixels, WIDTH, HEIGHT)
}

/// Voxlap's pixel layout, with a neutral brightness of 0x80.
fn pack([r, g, b]: [u8; 3]) -> i32 {
    i32::from_be_bytes([0x80, r, g, b])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_embedded_panorama_decodes() {
        let sky = decode(SKY_PNG).unwrap();
        // `xsiz` is one less than the width.
        assert_eq!((sky.xsiz, sky.ysiz), (886, 1774));
        assert!(decode(b"not a png").is_err());
    }

    #[test]
    fn the_checkerboard_shows_direction_and_height() {
        let sky = checkerboard();
        let at = |x: usize, y: usize| sky.pixels[y * 64 + x].cast_unsigned();
        assert_eq!((at(0, 0), at(63, 0)), (0x80ff_ffff, 0x8000_0000));
        assert_eq!(
            [0, 64, 128, 192].map(|y| at(1, y)),
            [0x80e0_4040, 0x8040_e040, 0x8040_40e0, 0x80e0_d040]
        );
        // The tile above and the tile beside it are dark.
        assert_eq!((at(8, 0), at(1, 16)), (0x8038_1010, 0x8038_1010));
    }
}
