//! Open-roof boathouse cut into the west quay. The door occupies one
//! face between the pool and the dry room, never a water cell.
use super::{
    basin::{DOOR, EDGE, FRONT, STORE},
    hall::{BRASS, FLOOR, GOLD, IRON, TEAL, block, paint},
    valley::SIZE,
};
use glam::IVec3;
use roxlap_scene::{Grid, SpanOp};

pub const X: i32 = -EDGE * SIZE - SIZE / 2;
pub const Y: i32 = *DOOR.start() * SIZE - SIZE / 2;
const LEFT: i32 = STORE * SIZE - SIZE / 2;
const REAR: i32 = Y - SIZE;
const END: i32 = FRONT * SIZE + SIZE / 2;
pub const PANEL: i32 = 18;
pub const HEIGHT: i32 = PANEL * 3;
const CREAM: u32 = 0xff_e1_a4;

pub fn build(g: &mut Grid) {
    g.set_rect(
        IVec3::new(LEFT - 5, REAR - 4, -1),
        IVec3::new(X - 1, END + 3, FLOOR),
        None,
    );
    for x in LEFT..X {
        block(
            g,
            [x, REAR, 0],
            [x, END - 1, 0],
            if x.rem_euclid(6) == 0 {
                0x73_42_2d
            } else {
                0xca_83_44
            },
        );
    }
    for y in [REAR - 4, END] {
        block(g, [LEFT - 4, y, -22], [X, y + 3, 52], 0xc8_8d_61);
        block(g, [LEFT - 4, y, 53], [X, y + 3, 55], CREAM);
        block(g, [LEFT - 4, y, 56], [X, y + 3, 57], TEAL);
    }
    block(g, [LEFT - 5, REAR, -22], [LEFT - 1, END, 54], CREAM);
    block(g, [LEFT - 5, REAR, 55], [LEFT - 1, END, 57], TEAL);
    for y in [REAR, END - SIZE] {
        block(g, [X - 2, y, 1], [X + 1, y + SIZE - 1, 58], CREAM);
        block(g, [X - 3, y - 1, 59], [X + 2, y + SIZE, 60], BRASS);
        block(g, [X - 2, y, 61], [X + 1, y + SIZE - 1, 64], TEAL);
        block(g, [X - 1, y + 1, 65], [X, y + SIZE - 2, 66], GOLD);
    }
    for x in [LEFT + 4, LEFT + 27, LEFT + 50] {
        block(g, [x, REAR - 1, 5], [x + 10, REAR, 47], TEAL);
        block(g, [x + 1, REAR + 1, 10], [x + 9, REAR + 1, 43], 0x41_30_27);
        for z in [12, 26, 40] {
            block(g, [x, REAR + 2, z], [x + 10, REAR + 2, z + 1], BRASS);
        }
    }
    door(g, true);
}

pub fn timber(y: i32, h: i32) -> u32 {
    let (a, b) = (y.rem_euclid(PANEL), h.rem_euclid(PANEL));
    if a == 0 || b == 0 {
        return IRON;
    }
    if a == 1 || b == 1 || a == PANEL - 1 || b == PANEL - 1 {
        return BRASS;
    }
    if (a - b).abs() <= 1 || (a + b - PANEL).abs() <= 1 {
        return 0xff_c3_63;
    }
    [0x9b_39_1d, 0xc0_53_23, 0x00a0_3416][(a / 6) as usize]
}

pub fn door(g: &mut Grid, closed: bool) {
    let lo = IVec3::new(X - 2, Y, FLOOR - HEIGHT);
    let hi = IVec3::new(X + 1, Y + 2 * PANEL - 1, FLOOR - 1);
    if closed {
        g.set_rect_with_colfunc(lo, hi, SpanOp::Insert, |_, y, z| {
            paint(timber(y - Y, FLOOR - z - 1))
        });
    } else {
        g.set_rect(lo, hi, None);
    }
}
