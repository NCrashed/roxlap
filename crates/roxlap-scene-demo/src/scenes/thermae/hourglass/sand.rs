//! Two display samples per axis. The surface texture stays fixed in the
//! vessel. Only the free stream carries highlights down with the grains.
use super::{
    super::hall::paint,
    glass::{Glass, HALF, R},
};
use roxlap_fluids::granular::FULL;
use roxlap_render::Kv6;

const W: usize = (2 * R + 1) as usize;
const H: usize = (2 * HALF) as usize;

fn ochre(x: u32, y: u32, z: u32) -> u32 {
    let n = ((x * 9437) ^ (y * 2347) ^ z.wrapping_mul(7919)).wrapping_mul(0x9e37_79b9) >> 28;
    match n {
        0 => 0xff_db_85,
        1..=3 => 0xf2_b3_52,
        4..=6 => 0xdf_92_35,
        7 => 0xca_7c_2e,
        _ => 0xe9_a2_40,
    }
}

// Collapse the cross section only when the entire falling layer fits
// through the neck. A spill down the side of the glass keeps its shape.
fn jet(x: u32, y: u32, z: u32, tick: u32, q: u32) -> Option<u32> {
    if q == 0 {
        return None;
    }
    let d = |i: u32| (2 * i + 1).abs_diff(2 * W as u32);
    let r2 = d(x).pow(2) + d(y).pow(2);
    let colour = ochre(x, y, z.wrapping_sub(tick.wrapping_mul(2)));
    let outer = u32::from(colour == 0xff_db_85) * 8;
    let width = if q > 4 * FULL { 10 } else { 2 };
    (r2 <= width + outer).then_some(colour)
}

pub fn model(g: &Glass) -> Kv6 {
    let mut fills = vec![0; W * W * H];
    let mut stream = [Some(0_u32); H];
    for ([x, y, z], q) in g.bed.occupied() {
        let layer = (z + HALF) as usize;
        fills[((x + R) as usize * W + (y + R) as usize) * H + layer] = q;
        if x.abs().max(y.abs()) > 1 || (z < 0) != g.inverted {
            stream[layer] = None;
        } else if let Some(total) = &mut stream[layer] {
            *total += q;
        }
    }
    let w = 2 * W as u32;
    Kv6::from_fn(w, w, 2 * H as u32, |x, y, z| {
        let layer = z as usize / 2;
        let down = if g.inverted { 2 * H as u32 - 1 - z } else { z };
        if let Some(amount) = stream[layer] {
            return jet(x, y, down, g.running as u32, amount).map(paint);
        }
        let q = fills[(x as usize / 2 * W + y as usize / 2) * H + layer];
        if q == 0 {
            return None;
        }
        let sub = (x % 2) * 2 + (y % 2) + 4 * (1 - down % 2);
        let grains = (q * 8 + FULL / 2) / FULL;
        (sub < grains.max(1)).then(|| paint(ochre(x, y, z)))
    })
}
