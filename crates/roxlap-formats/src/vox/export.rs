//! Map KV6 column runs and packed colours to the VOX model and palette.

use std::cmp::Reverse;
use std::collections::{HashMap, hash_map::Entry};

use crate::kv6::Voxel;

use super::{ExportError, Kv6, MAX_MODEL_DIM, VoxFile, VoxModel};

impl VoxFile {
    /// Build a single-model file from a kv6 sprite — the inverse of
    /// [`VoxModel::to_kv6`] up to palette quantisation: voxlap z-down
    /// flips back to MagicaVoxel z-up, brightness bytes are dropped
    /// (they belong to the engine's lighting, not the editor), and
    /// the colour set is packed into the 255 usable palette slots.
    /// With ≤ 255 distinct colours the mapping is exact; beyond that,
    /// colours quantise to 6-bit-per-channel buckets and the 255 most
    /// frequent buckets win (the rest snap to their nearest kept
    /// entry). The kv6 pivot has no `.vox` counterpart and is lost.
    ///
    /// # Panics
    /// If the model has no `.vox` form. Use [`Self::try_from_kv6`] for
    /// models that come from files.
    #[must_use]
    pub fn from_kv6(kv6: &Kv6) -> Self {
        Self::try_from_kv6(kv6).unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`Self::from_kv6`] for models of unknown size or origin.
    ///
    /// # Errors
    /// [`ExportError::BadModelSize`] if a side is zero or over
    /// [`MAX_MODEL_DIM`], [`ExportError::BadColumns`] if the column tables
    /// don't match the size or the stored voxels.
    pub fn try_from_kv6(kv6: &Kv6) -> Result<Self, ExportError> {
        let count = check(kv6)?;
        // Only voxels referenced by column runs contribute to the palette.
        let mut source = &kv6.voxels[..count];
        let palette = Palette::exact(source).unwrap_or_else(|| Palette::quantized(source));

        let mut voxels = Vec::with_capacity(count);
        for (x, y, len) in columns(kv6) {
            let (column, rest) = source.split_at(len);
            source = rest;
            for v in column {
                let z = kv6.zsiz - 1 - u32::from(v.z);
                voxels.push((x, y, z as u8, palette.index(v.col)));
            }
        }

        Ok(Self {
            models: vec![VoxModel {
                size_x: kv6.xsiz,
                size_y: kv6.ysiz,
                size_z: kv6.zsiz,
                voxels,
            }],
            palette: palette.entries,
        })
    }
}

/// Return the number of voxels in the column runs.
fn check(kv6: &Kv6) -> Result<usize, ExportError> {
    let [x, y, z] = [kv6.xsiz, kv6.ysiz, kv6.zsiz];
    if [x, y, z].iter().any(|n| !(1..=MAX_MODEL_DIM).contains(n)) {
        return Err(ExportError::BadModelSize { x, y, z });
    }
    let shape = kv6.ylen.len() == x as usize && kv6.ylen.iter().all(|r| r.len() == y as usize);
    let count = kv6.ylen.iter().flatten().map(|&n| usize::from(n)).sum();
    match kv6.voxels.get(..count) {
        Some(voxels) if shape && voxels.iter().all(|v| u32::from(v.z) < z) => Ok(count),
        _ => Err(ExportError::BadColumns),
    }
}

fn columns(kv6: &Kv6) -> impl Iterator<Item = (u8, u8, usize)> {
    (0..kv6.xsiz as usize).flat_map(move |x| {
        (0..kv6.ysiz as usize).map(move |y| (x as u8, y as u8, usize::from(kv6.ylen[x][y])))
    })
}

const RGB: u32 = 0x00ff_ffff;
const RGB6: u32 = 0x00fc_fcfc;

struct Palette {
    entries: [u32; 256],
    slots: HashMap<u32, u8>,
    mask: u32,
}

impl Palette {
    fn new(mask: u32) -> Self {
        Self {
            entries: [0; 256],
            slots: HashMap::new(),
            mask,
        }
    }

    fn index(&self, colour: u32) -> u8 {
        self.slots[&(colour & self.mask)]
    }

    // Assign slots in first-seen order and stop on the first colour that does not fit.
    fn exact(source: &[Voxel]) -> Option<Self> {
        let mut palette = Self::new(RGB);
        for voxel in source {
            let rgb = voxel.col & RGB;
            let next = palette.slots.len() + 1;
            if let Entry::Vacant(slot) = palette.slots.entry(rgb) {
                slot.insert(u8::try_from(next).ok()?);
                palette.entries[next] = abgr(rgb);
            }
        }
        Some(palette)
    }

    fn quantized(source: &[Voxel]) -> Self {
        let mut frequency = HashMap::new();
        for voxel in source {
            *frequency.entry(voxel.col & RGB6).or_insert(0u32) += 1;
        }
        let mut ranked: Vec<_> = frequency.into_iter().collect();
        ranked.sort_unstable_by_key(|&(rgb, count)| (Reverse(count), rgb));
        let (kept, discarded) = ranked.split_at(ranked.len().min(255));

        let mut palette = Self::new(RGB6);
        palette.slots.reserve(ranked.len());
        for (i, &(rgb, _)) in kept.iter().enumerate() {
            let slot = i + 1;
            palette.entries[slot] = abgr(rgb);
            palette.slots.insert(rgb, slot as u8);
        }
        // Search once per discarded bucket. On ties the first kept slot wins.
        for &(rgb, _) in discarded {
            let (i, _) = kept
                .iter()
                .enumerate()
                .min_by_key(|(_, (candidate, _))| colour_dist2(rgb, *candidate))
                .expect("discarded buckets imply a full palette");
            palette.slots.insert(rgb, (i + 1) as u8);
        }
        palette
    }
}

fn abgr(rgb: u32) -> u32 {
    let [_, r, g, b] = rgb.to_be_bytes();
    u32::from_le_bytes([r, g, b, 255])
}

fn colour_dist2(a: u32, b: u32) -> u32 {
    let d = |sh: u32| {
        let (x, y) = ((a >> sh) & 0xff, (b >> sh) & 0xff);
        x.abs_diff(y).pow(2)
    };
    d(16) + d(8) + d(0)
}
