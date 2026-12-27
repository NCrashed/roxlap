//! Private per-session records. Cell counts and a checksum stay with the
//! worker. No allocation sizes are taken from the file.
use super::super::{Grid, Paint, SceneInstance, Stone, TerrainVoxel, column};
use crate::debris::storage::{Record, decode_cell, encode_cell};
use crc32fast::Hasher as Checksum;
use glam::IVec3;
use std::{
    hash::Hasher,
    io::{self, Read, Write},
};

#[derive(Clone)]
pub(super) struct Batch {
    pub stones: Vec<Stone>,
    pub paint: Paint,
}

pub(super) struct Header {
    pub(super) sizes: Vec<usize>,
    pub(super) scene: SceneInstance,
    pub(super) checksum: u64,
}

fn corrupt() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid rubble record")
}

impl Header {
    fn verify(&self, sum: &Checksum, mut input: impl Read) -> io::Result<()> {
        let mut trailing = [0];
        if sum.finish() != self.checksum || input.read(&mut trailing)? != 0 {
            return Err(corrupt());
        }
        Ok(())
    }
}

impl Record for Batch {
    type Header = Header;
    type Ready = (Self, Grid);

    fn encode(&self, out: &mut impl Write) -> io::Result<Header> {
        let mut sum = Checksum::new();
        for stone in &self.stones {
            // Feet follow the cell traversal order. A bit records the original
            // bearing even if the floor changes while the stone is on disk.
            let mut feet = stone.feet.iter().copied().peekable();
            for &at in &stone.cells {
                let v = self.paint.voxel(at).ok_or_else(corrupt)?;
                let bytes = encode_cell(at, v.color, v.material);
                let support = u8::from(feet.next_if_eq(&(at + IVec3::Z)).is_some());
                out.write_all(&bytes)?;
                out.write_all(&[support])?;
                sum.write(&bytes);
                sum.write_u8(support);
            }
        }
        Ok(Header {
            sizes: self.stones.iter().map(|s| s.cells.len()).collect(),
            scene: self.paint.scene,
            checksum: sum.finish(),
        })
    }

    fn decode(mut input: impl Read, header: &Header) -> io::Result<Self> {
        let mut paint = Paint {
            chunks: std::collections::HashMap::new(),
            scene: header.scene,
        };
        let mut stones = Vec::with_capacity(header.sizes.len());
        let mut sum = Checksum::new();
        for &n in &header.sizes {
            let mut cells = Vec::with_capacity(n);
            let mut feet = Vec::new();
            for _ in 0..n {
                let mut bytes = [0; 17];
                let mut support = [0];
                input.read_exact(&mut bytes)?;
                input.read_exact(&mut support)?;
                sum.write(&bytes);
                sum.write_u8(support[0]);
                let (at, color, material) = decode_cell(&bytes);
                paint.insert(TerrainVoxel {
                    at,
                    color,
                    material,
                });
                cells.push(at);
                if support[0] != 0 {
                    feet.push(at.checked_add(IVec3::Z).ok_or_else(corrupt)?);
                }
            }
            stones.push(Stone::new(cells, feet));
        }
        header.verify(&sum, input)?;
        Ok(Self { stones, paint })
    }

    fn prepare(self) -> io::Result<Self::Ready> {
        // Recreate the packed columns off-thread. The host only moves completed
        // chunks into the layer. The order matches the original deposits.
        let mut grid = Grid::new(roxlap_scene::GridTransform::identity());
        let spans: Vec<_> = self
            .stones
            .iter()
            .flat_map(|s| &s.cells)
            .map(|&at| column(self.paint.voxel(at).unwrap()))
            .collect();
        grid.set_columns(&spans);
        Ok((self, grid))
    }
}
