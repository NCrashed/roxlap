//! Stone spans meet at expansion joints centred on the capitals.
use super::{GRANITE, GRANITE_BLOCK, IVec3, LEVELS, MasonryMaterial, SANDSTONE, STONE, regions};

pub(super) const COLUMNS: [i32; 6] = [-154, -118, -82, -46, -10, 16];
pub(super) const AXIS: i32 = 73;
pub(super) const BAYS: [[i32; 2]; 5] =
    [[-165, -119], [-117, -83], [-81, -47], [-45, -11], [-9, 24]];
pub(super) const PORTALS: [i32; 2] = [-58, -23];
pub(super) const TOWERS: [i32; 2] = [31, 51];

// A slender clay pedestal carries about 3.5 N per face at the neck.
// A deep chip shifts the weight of the bowl onto the surviving edge.
const FIRED_CLAY: MasonryMaterial = MasonryMaterial {
    compression_n: 8.,
    tension_n: 3.,
    ..STONE
};
const DRESSED_STONE: MasonryMaterial = MasonryMaterial {
    compression_n: 60.,
    tension_n: 48.,
    ..STONE
};
const ASHLAR: MasonryMaterial = MasonryMaterial {
    compression_n: 240.,
    tension_n: 125.,
    ..STONE
};
const BEAM: MasonryMaterial = MasonryMaterial {
    compression_n: 340.,
    tension_n: 220.,
    ..GRANITE_BLOCK
};

// Disjoint envelopes. Gaps, cuts and the actual profile of a capital all
// come from the grid. The stairs and rear sanctuary have their own footings.
fn arcade(mut emit: impl FnMut(IVec3, IVec3, u8, MasonryMaterial)) {
    regions(|lo, hi, id| {
        emit(
            lo,
            hi,
            id,
            if id == GRANITE {
                GRANITE_BLOCK
            } else {
                DRESSED_STONE
            },
        );
    });
    let mut visit = |lo, hi, id| emit(lo, hi, id, if id == GRANITE { BEAM } else { ASHLAR });
    visit(IVec3::new(-67, -60, 2), IVec3::new(-14, 60, 16), GRANITE);
    for side in [-1, 1] {
        let y = side * AXIS;
        for x in COLUMNS {
            visit(
                IVec3::new(x - 7, y - 7, 14),
                IVec3::new(x + 7, y + 7, 20),
                GRANITE,
            );
            visit(
                IVec3::new(x - 6, y - 6, 21),
                IVec3::new(x + 6, y + 6, 47),
                SANDSTONE,
            );
        }
        for x in PORTALS {
            for j in TOWERS {
                visit(
                    IVec3::new(x - 6, side * j - 6, 17),
                    IVec3::new(x + 6, side * j + 6, 47),
                    SANDSTONE,
                );
            }
        }
        for z in LEVELS {
            storey(side, z, &mut visit);
        }
    }
}

fn storey(side: i32, z: i32, mut visit: impl FnMut(IVec3, IVec3, u8)) {
    let y = side * AXIS;
    let v = side * 41;
    let end = (z + 38).min(159);
    visit(
        IVec3::new(-165, (side * 60).min(side * 87), z),
        IVec3::new(24, (side * 60).max(side * 87), z + 3),
        GRANITE,
    );
    for x in COLUMNS {
        visit(
            IVec3::new(x - 6, y - 6, z + 4),
            IVec3::new(x + 6, y + 6, end),
            SANDSTONE,
        );
    }
    for (a, b) in [(0, 3), (6, 7)] {
        visit(
            IVec3::new(-62, v - 17, z + a),
            IVec3::new(-19, v + 17, z + b),
            GRANITE,
        );
    }
    for x in PORTALS {
        visit(
            IVec3::new(x - 5, v - 17, z + 4),
            IVec3::new(x + 5, v + 17, z + 5),
            GRANITE,
        );
        for j in TOWERS {
            visit(
                IVec3::new(x - 6, side * j - 6, z + 8),
                IVec3::new(x + 6, side * j + 6, end),
                SANDSTONE,
            );
        }
    }
}

// Each of these stands on its own footing, separated from the neighbouring
// stone by an expansion joint. The two sides of the arch must share a solve.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in super::super) enum Zone {
    Arcade,
    Approach,
    Gate,
    Braziers,
    Stairs(i32),
}

impl Zone {
    pub(super) const ALL: [Self; 6] = [
        Self::Arcade,
        Self::Approach,
        Self::Gate,
        Self::Stairs(-1),
        Self::Stairs(1),
        Self::Braziers,
    ];

    pub(super) fn parts(self, mut emit: impl FnMut(IVec3, IVec3, u8, MasonryMaterial)) {
        match self {
            Self::Arcade => arcade(emit),
            Self::Approach => emit(
                [-202, -56, 142].into(),
                [-127, 56, 159].into(),
                SANDSTONE,
                STONE,
            ),
            Self::Gate => {
                // Leave a gap between the front pilasters and the last bay.
                emit(
                    [20, -58, 40].into(),
                    [24, 58, 159].into(),
                    SANDSTONE,
                    DRESSED_STONE,
                );
                emit(
                    [25, -66, 40].into(),
                    [48, 66, 159].into(),
                    SANDSTONE,
                    DRESSED_STONE,
                );
            }
            Self::Braziers => {
                for bowl in super::BRAZIERS {
                    let half = IVec3::new(6, 6, 0);
                    emit(
                        bowl - half,
                        (bowl + half).with_z(super::PAVING[0].z - 1),
                        SANDSTONE,
                        FIRED_CLAY,
                    );
                }
            }
            Self::Stairs(side) => {
                let y = side * 104;
                emit(
                    [-156, y - 15, 48].into(),
                    [-43, y + 15, 159].into(),
                    GRANITE,
                    BEAM,
                );
            }
        }
    }
}

pub(super) fn parts(mut emit: impl FnMut(IVec3, IVec3, u8, MasonryMaterial)) {
    for zone in Zone::ALL {
        zone.parts(&mut emit);
    }
}
