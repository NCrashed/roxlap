//! Two promontories frame the harbour. The old town, the arena forecourt
//! and the farmsteads sit on terraces within one continuous height field.
use super::{
    arena,
    coast::{Surface, cypress, grain, paving, span, town},
};
use glam::IVec3;
use roxlap_scene::ColumnSpan;

pub(super) const REGION: [IVec3; 2] = [IVec3::new(-535, -587, 0), IVec3::new(467, 601, 228)];

fn hills(x: i32, y: i32) -> i32 {
    let a = f64::from(x);
    let b = f64::from(y);
    let ridge = (0.021 * a + 0.013 * b).sin() * 14.
        + (0.034 * b - 0.01 * a).cos() * 8.
        + (0.053 * a).sin() * 4.;
    let valley = (a * 0.012 + b * 0.007).sin() * 28.;
    let inland = (0.17 * (100. - a)).clamp(0., 74.);
    (142. + ridge + valley - inland).round() as i32
}

fn blend(a: i32, b: i32, d: i32, width: i32) -> i32 {
    a + (b - a) * d.clamp(0, width) / width
}

fn distance(x: i32, y: i32, [left, right, bottom, top]: [i32; 4]) -> i32 {
    (x - x.clamp(left, right))
        .abs()
        .max((y - y.clamp(bottom, top)).abs())
}

const TOWN: [i32; 4] = [-250, 196, -184, 184];

pub(super) fn in_town(x: i32, y: i32) -> bool {
    distance(x, y, TOWN) == 0
}

pub(super) fn avenue(x: i32, y: i32) -> bool {
    (x - 88).abs() <= 13 && y >= 35
}

pub(super) fn steps(x: i32, y: i32) -> bool {
    avenue(x, y) && (150..=218).contains(&y)
}

pub(crate) fn height(x: i32, y: i32) -> i32 {
    if steps(x, y) {
        return 154 - ((y - 150) / 2).min(32);
    }
    let d = distance(x, y, TOWN);
    if d == 0 {
        return town(x, y);
    }
    let mut land = hills(x, y);
    if d < 120 {
        let [left, right, bottom, top] = TOWN;
        let edge = town(x.clamp(left, right), y.clamp(bottom, top));
        land = blend(edge, land, d, 120);
    }
    let farms = distance(x, y, [-155, 10, -378, -224]);
    land = blend(142, land, farms, 40);
    let arena = distance(x, y, [-44, 222, 218, 448]);
    blend(122, land, arena, 34)
}

// No rectangular map edge. The eastern sea stays visible through the valley
// and the western strait separates the port from the volcanic island.
fn inland(x: i32, y: i32) -> i32 {
    let a = f64::from(x);
    let b = f64::from(y);
    let cape = ((b.abs() - 128.) * 0.88).clamp(0., 170.);
    let east = 248. + cape + 19. * (b * 0.031).cos() + 11. * (b * 0.058).sin();
    let west = -288. - ((b.abs() - 205.) * 1.25).clamp(0., 202.) + 18. * (b * 0.036).sin();
    let shore = 551. + 29. * (a * 0.024).cos() + 11. * (a * 0.067).sin() - 0.00072 * a * a;
    (east - a).min(a - west).min(shore - b.abs()) as i32
}

pub(super) fn bank(x: i32, y: i32) -> i32 {
    let rough = grain(x.div_euclid(5), y.div_euclid(5)) as i32;
    inland(x, y) - rough / 27 - ((x + y) as f64 * 0.095).sin().mul_add(4., 4.) as i32
}

fn lane(x: i32, y: i32) -> bool {
    let centre = match y {
        ..=-380 => -70 + (30. * (f64::from(y + 380) * 0.041).sin()) as i32,
        -379..=-183 => -70,
        35..=450 => 88,
        451.. => 88 + (33. * (f64::from(y - 450) * 0.029).sin()) as i32,
        _ => return false,
    };
    (x - centre).abs() <= 8
}

fn crossroad(x: i32, y: i32) -> bool {
    let v = y.abs();
    ((v - 197).abs() <= 6 && (-152..=116).contains(&x))
        || ((x + 146).abs() <= 7 && (184..=196).contains(&v))
        || ((y + 300).abs() < 9 && (-178..=26).contains(&x))
}

fn fields(x: i32, y: i32) -> u32 {
    let patch = grain(x.div_euclid(7), y.div_euclid(7));
    let n = grain(x, y);
    let mottling = (patch / 14 + n / 12) * 0x01_01_00;
    let furrow = (x + y.div_euclid(3)).rem_euclid(9);
    match (x, y) {
        (36..=175, -425..=-232) if furrow <= 1 => 0x87_5c_2e + mottling,
        (36..=175, -425..=-232) => 0xd2_99_36 + mottling,
        (-311..=-182, -416..=-249) if furrow <= 3 => 0x49_6d_27 + mottling,
        (-311..=-182, -416..=-249) => 0xa6_7a_3a + mottling,
        _ if n < 3 => 0xff_cb_59,
        _ => 0x4c_80_2e + mottling,
    }
}

pub(super) fn surface(x: i32, y: i32) -> Surface {
    if (-58..=236).contains(&x)
        && (210..=443).contains(&y)
        && let Some(s) = arena::paving(x, y)
    {
        return s;
    }
    if lane(x, y) || crossroad(x, y) {
        return Surface::Paved(paving(x, y));
    }
    Surface::Soft(fields(x, y))
}

pub(super) fn shore(cols: &mut Vec<ColumnSpan>, x: i32, y: i32) {
    let bank = bank(x, y);
    if bank < 0 {
        return;
    }
    let z = height(x, y);
    let top = blend(210, z, bank, 23);
    let rock = 0xa9_81_64_u32 + (grain(x.div_euclid(5), y.div_euclid(5)) % 34) * 0x01_01_01;
    span(cols, x, y, top + 1, 228, rock);
    let color = match bank {
        0..=5 => 0xff_da_8d,
        6..=19 => rock + 0x1d_19_16_u32,
        _ => super::coast::surface(x, y).rgb(),
    };
    span(cols, x, y, top, top, color);
}

// Umbrella pines have a broad, broken crown, distinct from the street cypresses.
fn pine(cols: &mut Vec<ColumnSpan>, x: i32, y: i32) {
    let base = height(x, y);
    let tip = base - 29 - (grain(x, y) % 15) as i32;
    for dx in -1..=1 {
        for dy in -1..=1 {
            span(cols, x + dx, y + dy, tip + 6, base + 2, 0x71_43_26);
        }
    }
    for dx in -15i32..=15 {
        for dy in -15i32..=15 {
            let d = dx * dx + dy * dy;
            let n = grain(x + dx, y + dy);
            let extra = grain(dx.div_euclid(4), dy.div_euclid(4));
            if d > 155 + (extra / 3) as i32 {
                continue;
            }
            let z = tip + d / 29 + (extra / 55) as i32;
            span(
                cols,
                x + dx,
                y + dy,
                z,
                tip + 13 + (n % 3) as i32,
                0x1d_58_34 + (n / 15 + extra / 12) * 0x01_01_00,
            );
        }
    }
}

pub(super) fn groves(mut plant: impl FnMut(i32, i32, super::coast::Grow)) {
    for y in [187, 210, 448, 477] {
        for x in [65, 111] {
            plant(x, y, cypress);
        }
    }
    for y in [-218, -303, -391] {
        for x in [-86, -54] {
            plant(x, y, cypress);
        }
    }
    // A jittered lattice makes the groves reproducible after an upgrade.
    for i in -10..=9 {
        for j in -11..=11 {
            let n = grain(i, j);
            let x = i * 47 + (n % 29) as i32;
            let y = j * 47 + (grain(j, i) % 27) as i32;
            if tree_site(x, y) && n > 69 {
                plant(x, y, pine);
            }
        }
    }
}

// Trellises follow the slope. Gaps between vines and a break across all
// the rows leave footpaths through the cultivated hillside.
pub(super) fn vineyard(cols: &mut Vec<ColumnSpan>) {
    for x in (-304..=-189).step_by(18) {
        for y in -411..=-254 {
            if (y + 300i32).abs() < 10 {
                continue;
            }
            let dx = x - (y + 330) / 3;
            let z = height(dx, y);
            let n = grain(dx, y);
            if y % 10 == 0 {
                span(cols, dx, y, z - 8, z, 0x68_3b_24);
            }
            for a in -2..=2 {
                let c = 0x40_68_21 + (n / 7) * 0x01_01_00;
                span(cols, dx + a, y, z - 6 - (n % 3) as i32, z - 2, c);
            }
        }
    }
}

fn tree_site(x: i32, y: i32) -> bool {
    bank(x, y) > 55
        && distance(x, y, [-250, 206, -184, 184]) > 24
        && distance(x, y, [-64, 242, 191, 460]) > 12
        && distance(x, y, [-335, 185, -440, -214]) > 19
        && !(-115..=-20).contains(&x)
        && !(32..=143).contains(&x)
}
