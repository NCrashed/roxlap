//! Lit colours of recently drawn voxel faces.

/// `(voxel, normal, lit colour)`.
type LitFace = ([i32; 3], [f32; 3], u32);

/// Remembers the lit colours of up to `SLOTS` voxel faces (a power of two).
///
/// Lighting is flat per voxel face, so the pixels a face covers share one
/// colour and one set of shadow rays. Valid for one grid or sprite, under one
/// set of lights.
pub(crate) struct FaceCache<const SLOTS: usize> {
    /// `None` when caching is off.
    slots: Option<Box<[LitFace; SLOTS]>>,
}

impl<const SLOTS: usize> FaceCache<SLOTS> {
    /// `enabled: false` lights every pixel, for when faces rarely repeat or
    /// are cheap to light.
    pub(crate) fn new(enabled: bool) -> Self {
        const { assert!(SLOTS.is_power_of_two()) };
        // No face has a NaN normal, so an empty slot matches none.
        let empty = ([0; 3], [f32::NAN; 3], 0);
        Self {
            slots: enabled.then(|| Box::new([empty; SLOTS])),
        }
    }

    /// Colour of the face of voxel `cell` with normal `n`; runs `light` unless
    /// it is cached.
    #[inline]
    pub(crate) fn get(&mut self, cell: [i32; 3], n: [f32; 3], light: impl FnOnce() -> u32) -> u32 {
        let Some(slots) = &mut self.slots else {
            return light();
        };
        // Multiplicative hash: spreads neighbouring voxels over the slots.
        let [x, y, z] = cell.map(|c| c as u32);
        let hash = x
            .wrapping_mul(0x9E37_79B1)
            .wrapping_add(y.wrapping_mul(0x85EB_CA77))
            .wrapping_add(z.wrapping_mul(0xC2B2_AE3D));
        let slot = &mut slots[(hash >> 16) as usize % SLOTS];
        if slot.0 != cell || slot.1 != n {
            *slot = (cell, n, light());
        }
        slot.2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Voxels and faces that share a slot must not get each other's colour.
    #[test]
    fn returns_the_right_face() {
        let normals = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]];
        for enabled in [false, true] {
            let mut faces = FaceCache::<64>::new(enabled);
            for round in 0..2 {
                for i in 0..2000 {
                    let cell = [i % 13 - 6, i / 13 % 11 - 5, i / 143];
                    for (k, n) in normals.into_iter().enumerate() {
                        let want = i as u32 * 3 + k as u32;
                        assert_eq!(faces.get(cell, n, || want), want, "round {round}");
                        let mut relit = false;
                        faces.get(cell, n, || {
                            relit = true;
                            want
                        });
                        assert_eq!(relit, !enabled, "a repeated face is lit once");
                    }
                }
            }
        }
    }
}
