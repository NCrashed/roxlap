//! Stone properties belong to the scene. Re-reading a voxel after an edit
//! must give the same result even if the worker visited it in another order.
use super::{GRANITE, GRANITE_BLOCK, STONE, material};
use glam::IVec3;
use roxlap_physics::MasonryMaterial;
use std::{
    hash::{BuildHasher, BuildHasherDefault, DefaultHasher, RandomState},
    io,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Sandstone(pub(super) u32);

impl Sandstone {
    pub(super) fn new() -> io::Result<Self> {
        let stone = Self::choose(std::env::args(), || {
            if cfg!(test) {
                0
            } else {
                RandomState::new().hash_one(()) as u32
            }
        })?;
        eprintln!("Foundry aqueduct --masonry-seed={}", stone.0);
        Ok(stone)
    }

    pub(super) fn choose(
        args: impl IntoIterator<Item = impl AsRef<str>>,
        fresh: impl FnOnce() -> u32,
    ) -> io::Result<Self> {
        let mut replay = false;
        for arg in args {
            let arg = arg.as_ref();
            if let Some(value) = arg.strip_prefix("--masonry-seed=") {
                return value.parse().map(Self).map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "expected --masonry-seed=N (unsigned 32-bit integer)",
                    )
                });
            }
            replay |= matches!(arg, "--tour" | "--capture") || arg.starts_with("--bench");
        }
        Ok(Self(if replay { 0 } else { fresh() }))
    }

    fn sample(self, p: IVec3) -> f64 {
        let bits = BuildHasherDefault::<DefaultHasher>::default().hash_one((self.0, p));
        f64::from(bits as u32) / (1_u64 << 32) as f64
    }

    pub(super) fn at(self, p: IVec3) -> MasonryMaterial {
        if material(p.z) == GRANITE {
            return GRANITE_BLOCK;
        }
        // The visible courses are seven voxels tall. Most of the variation
        // belongs to a block, with finer grain breaking ties along its edge.
        let block = p.div_euclid(IVec3::new(8, 8, 7));
        let strength = 1. + 0.30 * self.sample(block) + 0.05 * self.sample(p);
        MasonryMaterial {
            compression_n: STONE.compression_n * strength,
            tension_n: STONE.tension_n * strength,
            ..STONE
        }
    }

    // Taper the chip away from peak stress. Hard grains resist deeper cuts.
    pub(super) fn depth(self, peak: IVec3, p: IVec3, tension: bool) -> i32 {
        let distance = (p - peak).abs().max_element();
        let grain = (self.sample(p) * 3.) as i32;
        let depth = (9 - distance / 2 - grain).max(4);
        // A joint pulling open sheds less stone than a crushed edge.
        if tension { depth / 2 } else { depth }
    }
}
