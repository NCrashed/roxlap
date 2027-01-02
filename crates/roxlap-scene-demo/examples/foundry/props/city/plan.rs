//! Independent building envelopes. Local +u points into the front door,
//! +v runs along the facade and height is measured up from the paving.
use crate::architecture::paint;
use glam::IVec3;
use roxlap_physics::TerrainMaterials;
use roxlap_scene::{ColumnSpan, GridId};

pub(super) const TEMPLE_STEPS: i32 = 6;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Design {
    House(u8),
    Adobe(u8),
    Rampart(bool),
    Silo,
    Temple,
    Shrine,
    Stoa,
    Fountain,
    Arena,
    Dam,
    Conduit,
    Cistern,
}

#[derive(Clone, Copy)]
pub(super) struct Plot {
    pub design: Design,
    pub centre: IVec3,
    turn: i32,
}

impl Plot {
    pub(super) const fn new(design: Design, at: [i32; 3], turn: i32) -> Self {
        Self {
            design,
            centre: IVec3::from_array(at),
            turn,
        }
    }

    pub fn at(self, u: i32, v: i32, h: i32) -> IVec3 {
        let (x, y) = match self.turn {
            1 => (-v, u),
            -1 => (v, -u),
            2 => (-u, -v),
            _ => (u, v),
        };
        self.centre + IVec3::new(x, y, -h)
    }

    pub fn cut_level(self) -> i32 {
        self.centre.z
            - match self.design {
                Design::Temple | Design::Shrine => 11,
                Design::Stoa => 7,
                _ => 3,
            }
    }

    pub fn channel_span(self) -> [i32; 2] {
        // Join the tank rim and the recessed inlet at the headwall.
        [-52, if self.centre.x == 164 { 54 } else { 51 }]
    }

    pub fn contains(self, at: IVec3) -> bool {
        let [lo, hi] = self.bounds();
        at.cmpge(lo).all() && at.cmple(hi).all()
    }

    pub fn bounds(self) -> [IVec3; 2] {
        let (a, b, top) = match self.design {
            Design::House(_) | Design::Adobe(_) => (26, 30, 83),
            Design::Rampart(_) => (13, 63, 92),
            Design::Silo => (21, 21, 79),
            Design::Temple => (52, 52, 98),
            Design::Shrine => (39, 37, 77),
            Design::Stoa => (17, 65, 56),
            Design::Fountain => (17, 17, 36),
            Design::Dam => (10, 63, 144),
            Design::Conduit => (51, 8, 111),
            Design::Cistern => (24, 24, 116),
            Design::Arena => (65, 54, 118),
        };
        if matches!(self.design, Design::Conduit) {
            let [start, end] = self.channel_span();
            return [self.at(start, -b, top), self.at(end, b, 0)];
        }
        let lo = self.at(-a, -b, top);
        let hi = self.at(a, b, 0);
        [lo.min(hi), lo.max(hi)]
    }
}

use Design::{Arena, Fountain, House, Shrine, Stoa, Temple};
// Stable order is part of city.rxsave. Leave alleys between registrations.
pub(super) const OLD_TOWN: usize = 15;
pub(super) const PLOTS: [Plot; OLD_TOWN + 8] = [
    Plot::new(Temple, [139, -22, 154], 0),
    Plot::new(Stoa, [7, -88, 154], -1),
    Plot::new(Shrine, [34, 128, 154], 1),
    Plot::new(Fountain, [2, 0, 154], 0),
    Plot::new(House(0), [-146, -80, 114], -1),
    Plot::new(House(1), [-146, 80, 114], 1),
    Plot::new(House(2), [-146, -153, 114], -1),
    Plot::new(House(3), [-146, 153, 114], 1),
    Plot::new(House(4), [-73, -146, 143], 0),
    Plot::new(House(5), [-73, 146, 143], 0),
    Plot::new(House(6), [-4, -157, 154], -1),
    Plot::new(House(7), [70, -157, 154], -1),
    Plot::new(House(8), [147, -132, 154], 0),
    Plot::new(House(9), [146, 122, 154], 0),
    Plot::new(House(10), [-48, 81, 143], 1),
    // Expansion joints on the two axes keep each quarter independently editable.
    Plot::new(Arena, [23, 272, 122], 0),
    Plot::new(Arena, [23, 381, 122], 0),
    Plot::new(Arena, [154, 272, 122], 0),
    Plot::new(Arena, [154, 381, 122], 0),
    Plot::new(House(11), [-112, -259, 142], 2),
    Plot::new(House(12), [-28, -259, 142], 0),
    Plot::new(House(13), [-112, -341, 142], 2),
    Plot::new(House(14), [-28, -341, 142], 0),
];

pub(super) struct Mason<'a> {
    pub plot: Plot,
    pub cols: &'a mut Vec<ColumnSpan>,
    pub materials: Option<(GridId, &'a mut TerrainMaterials)>,
}

impl Mason<'_> {
    // Paint in plot coordinates, independently of colour and orientation.
    // The map follows detached cells into the physics volumes.
    pub fn tag(&mut self, [x, y, z]: [i32; 3], [u, v, h]: [i32; 3], material: u8) {
        if let Some((grid, map)) = &mut self.materials {
            map.paint(
                *grid,
                self.plot.at(x, y, z),
                self.plot.at(u, v, h),
                material,
            );
        }
    }

    pub fn block(&mut self, a: [i32; 3], b: [i32; 3], rgb: u32) {
        let [u, v, h] = a;
        let [end, w, top] = b;
        for x in u..=end {
            for y in v..=w {
                let p = self.plot.at(x, y, h);
                self.cols.push(ColumnSpan {
                    x: p.x,
                    y: p.y,
                    z0: p.z,
                    z1: self.plot.centre.z - top,
                    color: paint(rgb),
                });
            }
        }
    }

    pub fn dot(&mut self, at: [i32; 3], rgb: u32) {
        self.block(at, at, rgb);
    }
}
