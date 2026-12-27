//! Downsample a 2×2 group of VXL columns. Gather all colours before
//! emitting any of them, since both heights in a pair share one colour.

use super::{EMPTY_COLUMN_SLAB, MAXZDIM, MipReuse, slab_is_empty_column};

const BOTTOM: usize = MAXZDIM as usize;
const BUCKETS: usize = BOTTOM / 2;
type Bgra = [u8; 4];

/// Four columns × two source heights per destination voxel.
struct Colours {
    lanes: [[Bgra; 8]; BUCKETS],
    counts: [u8; BUCKETS],
}

impl Colours {
    fn add(&mut self, start: usize, records: &[Bgra]) {
        for (z, &record) in (start..).zip(records) {
            let bucket = z / 2;
            let count = &mut self.counts[bucket];
            self.lanes[bucket][usize::from(*count)] = record;
            *count += 1;
        }
    }

    fn take(&mut self, bucket: usize) -> Bgra {
        let count = usize::from(std::mem::take(&mut self.counts[bucket]));
        if count == 0 {
            return [0; 4];
        }
        // Voxlap's qmulmip uses a fixed-point reciprocal and rounds each
        // channel independently. The largest sum is 8 × 255.
        const QMULMIP: [u32; 8] = [
            0x7fff, 0x4000, 0x2aaa, 0x2000, 0x1999, 0x1555, 0x1249, 0x1000,
        ];
        let mut sum = [0u32; 4];
        for colour in &self.lanes[bucket][..count] {
            for (s, &byte) in sum.iter_mut().zip(colour) {
                *s += u32::from(byte);
            }
        }
        let mul = QMULMIP[count - 1];
        sum.map(|s| u8::try_from(((2 * s + 1) * mul) >> 16).unwrap_or(255))
    }
}

/// Each slab contributes floor start/end, then ceiling start/end (ends
/// exclusive). A bedrock column stops after its final floor. An air tail
/// closes the preceding ceiling without introducing a floor at z=255.
#[derive(Default)]
struct Source {
    edges: Vec<usize>,
    cursor: usize,
}

impl Source {
    /// Record the merge events while reading the colours. Returns true
    /// if the column stays solid down to bedrock.
    fn gather(&mut self, mut words: &[[u8; 4]], colours: &mut Colours) -> bool {
        self.edges.clear();
        self.cursor = 0;
        while !slab_is_empty_column(&words[0]) {
            let [next, top, last, _] = words[0].map(usize::from);
            let floor_end = last + 1;
            let after_floor = 1 + floor_end.saturating_sub(top);
            colours.add(top, &words[1..after_floor]);
            self.edges.extend_from_slice(&[top, floor_end]);
            if next == 0 {
                return true;
            }

            // Ceiling records precede the header that supplies their end.
            let ceiling = &words[after_floor..next];
            words = &words[next..];
            let end = usize::from(words[0][3]);
            let start = end - ceiling.len();
            colours.add(start, ceiling);
            self.edges.extend_from_slice(&[start, end]);
        }
        false
    }

    fn height(&self) -> usize {
        self.edges.get(self.cursor).copied().unwrap_or(BOTTOM)
    }

    fn in_air(&self) -> bool {
        self.cursor.is_multiple_of(4)
    }

    fn in_colour_run(&self) -> bool {
        self.cursor % 2 == 1
    }
}

/// The first source wins ties, including zero-length floor or ceiling runs.
fn nearest(z: &[usize; 4]) -> (usize, usize) {
    let left = usize::from(z[1] < z[0]);
    let right = 2 + usize::from(z[3] < z[2]);
    let index = if z[right] < z[left] { right } else { left };
    (index, z[index])
}

/// Write straight into the level buffer. Keep both ends exclusive until
/// the slab is closed, when the on-disk floor end becomes inclusive.
struct Column<'a> {
    bytes: &'a mut Vec<u8>,
    header: usize,
    floor_end: usize,
    ceiling_end: Option<usize>,
}

impl<'a> Column<'a> {
    fn new(bytes: &'a mut Vec<u8>, top: usize) -> Self {
        Self {
            header: Self::push_header(bytes, top, 0),
            bytes,
            floor_end: top,
            ceiling_end: None,
        }
    }

    fn push_header(bytes: &mut Vec<u8>, top: usize, z0: usize) -> usize {
        let header = bytes.len();
        let z1 = u8::try_from(top).expect("mip floor fits in a byte");
        let z0 = u8::try_from(z0).expect("mip ceiling fits in a byte");
        bytes.extend_from_slice(&[0, z1, 0, z0]);
        header
    }

    fn close(&mut self, has_next: bool) {
        let end = u8::try_from(self.floor_end).expect("mip floor fits in a byte");
        self.bytes[self.header + 2] = end.wrapping_sub(1);
        if has_next {
            let words = (self.bytes.len() - self.header) / 4;
            self.bytes[self.header] = u8::try_from(words).expect("mip slab fits in 255 words");
        }
    }

    fn next_slab(&mut self, top: usize, z0: usize) {
        self.close(true);
        self.header = Self::push_header(self.bytes, top, z0);
        self.floor_end = top;
        self.ceiling_end = None;
    }

    fn write_run(&mut self, from: usize, to: usize, colours: &mut Colours) {
        let start = from / 2;
        let end = to.div_ceil(2);
        // A gap in the floor starts a ceiling. A gap in the ceiling
        // requires a continuation slab with an empty floor.
        if let Some(previous) = self.ceiling_end
            && previous < start
        {
            self.next_slab(previous, previous);
        }
        let cursor = if self.ceiling_end.is_none() && self.floor_end >= start {
            &mut self.floor_end
        } else {
            self.ceiling_end.get_or_insert(start)
        };
        while *cursor < end {
            self.bytes.extend_from_slice(&colours.take(*cursor));
            *cursor += 1;
        }
    }

    fn finish(mut self, bedrock: bool) {
        if bedrock {
            if let Some(end) = self.ceiling_end {
                self.next_slab(end, end);
            }
            self.close(false);
        } else {
            self.close(true);
            let end = self.ceiling_end.unwrap_or(self.floor_end);
            let mut tail = EMPTY_COLUMN_SLAB;
            tail[3] = u8::try_from(end).expect("mip ceiling fits in a byte");
            self.bytes.extend_from_slice(&tail);
        }
    }
}

fn merge(sources: &mut [Source; 4], colours: &mut Colours, bedrock: bool, bytes: &mut Vec<u8>) {
    let mut heights = sources.each_ref().map(Source::height);
    let (mut index, mut previous) = nearest(&heights);
    if previous == BOTTOM {
        bytes.extend_from_slice(&EMPTY_COLUMN_SLAB);
        return;
    }
    let mut column = Column::new(bytes, previous / 2);
    loop {
        // Only the winning source changes height at this boundary.
        sources[index].cursor += 1;
        heights[index] = sources[index].height();
        let (next, z) = nearest(&heights);
        if z >= BOTTOM {
            // Only a bedrock floor can still have pending colours here.
            if bedrock && sources.iter().any(Source::in_colour_run) {
                column.write_run(previous, BOTTOM, colours);
            }
            break;
        }
        if sources.iter().any(Source::in_colour_run) {
            column.write_run(previous, z, colours);
        } else if sources.iter().all(Source::in_air) && z / 2 >= previous.div_ceil(2) {
            column.next_slab(z / 2, previous.div_ceil(2));
        }
        index = next;
        previous = z;
    }
    column.finish(bedrock);
}

impl MipReuse<'_> {
    fn clean_column(&self, x: usize, y: usize, index: usize) -> Option<&[u8]> {
        let [left, top, right, bottom] = self.dirty;
        let x = i32::try_from(x).expect("world width fits in i32");
        let y = i32::try_from(y).expect("world height fits in i32");
        if (left..=right).contains(&x) && (top..=bottom).contains(&y) {
            return None;
        }
        let offset = |i: usize| (self.offsets[i] - self.offsets[0]) as usize;
        Some(&self.data[offset(index)..offset(index + 1)])
    }
}

/// Build one level and its absolute column offsets, including the end sentinel.
pub(super) fn build_mip_level(
    data: &[u8],
    src_offsets: &[u32],
    src_vsid: u32,
    dst_vsid: u32,
    reuse: Option<&MipReuse<'_>>,
) -> (Vec<u8>, Vec<u32>) {
    let stride = src_vsid as usize;
    let size = dst_vsid as usize;
    debug_assert_eq!(src_offsets.len(), stride * stride + 1);
    let mut bytes = Vec::with_capacity(size * size * 8);
    let mut offsets = Vec::with_capacity(size * size + 1);
    let absolute = |len| u32::try_from(data.len() + len).expect("mip offset fits in u32");

    // Reuse the colour buckets and edge lists across the whole level.
    let mut colours = Colours {
        lanes: [[[0; 4]; 8]; BUCKETS],
        counts: [0; BUCKETS],
    };
    let mut sources: [Source; 4] = Default::default();
    for y in 0..size {
        for x in 0..size {
            let index = offsets.len();
            offsets.push(absolute(bytes.len()));
            if let Some(old) = reuse.and_then(|r| r.clean_column(x, y, index)) {
                bytes.extend_from_slice(old);
                continue;
            }

            colours.counts.fill(0);
            let base = 2 * (y * stride + x);
            let mut bedrock = false;
            let indices = [base, base + 1, base + stride, base + stride + 1];
            for (source, i) in sources.iter_mut().zip(indices) {
                let column = &data[src_offsets[i] as usize..];
                bedrock |= source.gather(column.as_chunks::<4>().0, &mut colours);
            }
            merge(&mut sources, &mut colours, bedrock, &mut bytes);
        }
    }
    offsets.push(absolute(bytes.len()));
    (bytes, offsets)
}
