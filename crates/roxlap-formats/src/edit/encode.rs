//! Encode solid runs as VXL headers and exposed BGRA records.
//! All positions in the output are in four-byte words, like VXL nextptr.

use super::{MAXZDIM, build_color_table, nearest_original_color};
use crate::vxl::EMPTY_COLUMN_SLAB;

/// Recompile one column, preserving original colours, including zero RGB.
/// The callback only paints newly exposed voxels. A zero RGB from it asks
/// for the closest original material, or stays unchanged if none exists.
pub(super) fn compilerle(
    spans: &[i32],
    neighbours: [&[i32]; 4],
    buf: &mut [u8],
    original: &[u8],
    [x, y]: [i32; 2],
    colfunc: &mut dyn FnMut(i32, i32, i32) -> i32,
) -> usize {
    if spans[0] >= MAXZDIM {
        buf[..4].copy_from_slice(&EMPTY_COLUMN_SLAB);
        return 4;
    }

    let table = build_color_table(original);
    let mut ranges = table.as_slice();
    let mut colour = |z| {
        // Both the output and the original colour ranges are in z order.
        while z >= ranges[0].z_end {
            ranges = &ranges[1..];
        }
        let range = &ranges[0];
        if z >= range.z_start {
            return range.colors.as_chunks::<4>().0[(z - range.z_start) as usize];
        }
        let mut value = colfunc(x, y, z);
        if value & 0x00ff_ffff == 0 {
            value = nearest_original_color(&table, z).unwrap_or(value);
        }
        value.to_le_bytes()
    };

    let mut out = Slabs {
        words: buf.as_chunks_mut::<4>().0,
        header: 0,
        len: 0,
    };
    let mut sides = Neighbours(neighbours);
    let mut previous_end = 0;
    for &[top, end] in spans.as_chunks::<2>().0 {
        if top >= MAXZDIM {
            // The air terminal also closes the preceding ceiling list.
            let mut air = EMPTY_COLUMN_SLAB;
            air[3] = previous_end as u8;
            out.open(air);
            break;
        }
        out.start_floor(top, end, previous_end);
        out.run(top, end, &mut sides, &mut colour);
        if end >= MAXZDIM {
            out.finish_bottom();
            break;
        }
        previous_end = end;
    }
    out.len * 4
}

/// Each slice starts at the first neighbour run that can still contain z.
struct Neighbours<'a>([&'a [i32]; 4]);

impl Neighbours<'_> {
    /// A voxel is buried on all four sides until the first solid run ends.
    /// A neighbour still in air makes the voxel visible immediately.
    fn buried_until(&mut self, z: i32) -> Option<i32> {
        let mut until = MAXZDIM;
        for runs in &mut self.0 {
            while z >= runs[1] {
                *runs = &runs[2..];
            }
            if z < runs[0] {
                return None;
            }
            until = until.min(runs[1]);
        }
        Some(until)
    }
}

struct Slabs<'a> {
    words: &'a mut [[u8; 4]],
    header: usize,
    len: usize,
}

impl Slabs<'_> {
    fn push(&mut self, word: [u8; 4]) {
        self.words[self.len] = word;
        self.len += 1;
    }

    /// Link the preceding slab to a new terminal header.
    fn open(&mut self, header: [u8; 4]) {
        if self.len != 0 {
            self.words[self.header][0] =
                u8::try_from(self.len - self.header).expect("slab fits nextptr");
        }
        self.header = self.len;
        self.push(header);
    }

    fn start_floor(&mut self, top: i32, end: i32, ceiling: i32) {
        self.open([0, top as u8, (end - 1) as u8, ceiling as u8]);
    }

    fn close_floor(&mut self, end: i32) {
        self.words[self.header][2] = (end - 1) as u8;
    }

    fn run(
        &mut self,
        mut z: i32,
        end: i32,
        sides: &mut Neighbours<'_>,
        colour: &mut impl FnMut(i32) -> [u8; 4],
    ) {
        // A run ending above air always exposes its final voxel.
        let check_until = if end == MAXZDIM { end } else { end - 1 };
        let mut floor = true;
        while z < end {
            if self.len - self.header == usize::from(u8::MAX) {
                // A split in the ceiling must preserve the closed floor.
                // The continuation header supplies the ceiling end.
                if floor {
                    self.close_floor(z);
                }
                self.start_floor(z, end, z);
            }
            self.push(colour(z));
            z += 1;
            if z >= check_until {
                continue;
            }
            if let Some(until) = sides.buried_until(z) {
                if floor {
                    self.close_floor(z);
                    floor = false;
                } else {
                    // The preceding exposed stretch becomes this header's
                    // ceiling. An empty floor preserves the same solid run.
                    self.start_floor(z, z, z);
                }
                z = until.min(end - 1);
                if z == MAXZDIM - 1 {
                    // A buried run continues implicitly to the world bottom.
                    break;
                }
            }
        }
    }

    /// A terminal slab only counts its floor records in slng(). If there are
    /// colours after the floor, make the final record a one-voxel floor so
    /// the remaining records belong to its ceiling and the pool frees them.
    fn finish_bottom(&mut self) {
        let [_, first, last, _] = self.words[self.header];
        let floor_len = usize::from(last) + 1 - usize::from(first);
        if self.len > self.header + 1 + floor_len {
            self.len -= 1;
            let colour = self.words[self.len];
            self.open([0, 255, 255, 255]);
            self.push(colour);
        }
    }
}
