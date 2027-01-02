//! The visual grid owns the whole 128-layer sand interval. Replace each
//! changed column once, so erosion and deposition share one VXL row walk.
use super::{BASE, tint};
use glam::IVec3;
use roxlap_formats::edit::{ScumCtx, delslab, insslab};
use roxlap_scene::{CHUNK_SIZE_XY, Grid};
const SIDE: usize = CHUNK_SIZE_XY as usize;

#[derive(Default)]
struct Tile {
    columns: Vec<usize>,
    layers: u128,
}

pub(super) struct Batch {
    width: usize,
    stride: usize,
    tiles: Vec<Tile>,
}

impl Batch {
    pub fn new(width: usize, height: usize) -> Self {
        let stride = width.div_ceil(SIDE);
        let tiles = (0..stride * height.div_ceil(SIDE))
            .map(|_| Tile::default())
            .collect();
        Self {
            width,
            stride,
            tiles,
        }
    }
    pub fn mark(&mut self, x: usize, y: usize, delta: u128) {
        let t = &mut self.tiles[x / SIDE + self.stride * (y / SIDE)];
        t.columns.push(x + self.width * y);
        t.layers |= delta;
    }
    pub fn flush(&mut self, g: &mut Grid, masks: &[u128]) {
        for (i, tile) in self.tiles.iter_mut().enumerate() {
            if tile.layers != 0 {
                let key = IVec3::new((i % self.stride) as i32, (i / self.stride) as i32, 0);
                tile.apply(g, key, self.width, masks);
            }
        }
    }
}

impl Tile {
    fn apply(&mut self, g: &mut Grid, key: IVec3, width: usize, masks: &[u128]) {
        let side = SIDE as i32;
        let origin = key * side;
        let mut lo = IVec3::new(side, side, BASE - 128 + self.layers.leading_zeros() as i32);
        let mut hi = IVec3::new(0, 0, BASE - 1 - self.layers.trailing_zeros() as i32);
        g.billboards = None;
        let vxl = g.ensure_chunk(key);
        let mut ctx = ScumCtx::new(vxl);
        ctx.set_colfunc(move |x, y, z| tint(origin + IVec3::new(x, y, z)));
        self.columns.sort_unstable();
        for at in self.columns.drain(..) {
            let x = (at % width % SIDE) as i32;
            let y = (at / width % SIDE) as i32;
            lo.x = lo.x.min(x);
            lo.y = lo.y.min(y);
            hi.x = hi.x.max(x);
            hi.y = hi.y.max(y);
            ctx.with_column(x, y, |runs| replace(runs, masks[at]));
        }
        ctx.finish();
        self.layers = 0;
        let levels = vxl.mip_count();
        if levels > 1 {
            vxl.remip_bbox(lo.x, lo.y, hi.x, hi.y, levels);
        }
        // Include newly exposed faces, as Grid's general edit path does.
        g.bump_chunk_version_bbox(
            key,
            (lo - 1).max(IVec3::ZERO),
            (hi + 1).min(IVec3::new(side - 1, side - 1, BASE)),
        );
    }
}

fn replace(runs: &mut [i32], mut mask: u128) {
    delslab(runs, BASE - 128, BASE);
    while mask != 0 {
        let low = mask.trailing_zeros();
        let end = low + (mask >> low).trailing_ones();
        insslab(runs, BASE - end as i32, BASE - low as i32);
        mask &= u128::MAX.checked_shl(end).unwrap_or(0);
    }
}
