//! The slab pool behind edits: a bitmap allocator over [`Vxl::data`], after
//! Voxlap's `vbuf`, `vbit`, `voxalloc` and `voxdealloc`.
//!
//! One bit covers one dword, the unit of a slab record. Existing columns
//! stay in place and new ones go into the free space behind or between
//! them. Read-only maps leave the bitmap empty and never allocate.

use core::ops::Range;

use super::{Vxl, slng};

impl Vxl {
    /// Upgrade this Vxl to a mutation-ready slab pool.
    ///
    /// Grows [`Vxl::data`] by `headroom_bytes` (rounded up to dword)
    /// and initialises [`Vxl::vbit`] with one bit per dword: bits in
    /// the prefix covered by every existing mip's columns are marked
    /// allocated; the appended headroom is free space available to
    /// [`Vxl::voxalloc`].
    ///
    /// Cost: O(total mip dwords) for the bit-marking pass, plus the
    /// data grow (one allocation + memcpy of existing bytes).
    ///
    /// [`serialize`](super::serialize) still writes only the columns.
    ///
    /// # Panics
    ///
    /// Panics if the new total byte length does not fit in `u32`
    /// (would prevent column offsets from indexing into the pool).
    pub fn reserve_edit_capacity(&mut self, headroom_bytes: usize) {
        let headroom_aligned = (headroom_bytes + 3) & !3;
        let old_len = self.data.len();
        let new_len = old_len + headroom_aligned;
        u32::try_from(new_len).expect("vbuf size fits in u32");

        let mut data = std::mem::take(&mut self.data).into_vec();
        data.reserve_exact(headroom_aligned);
        data.resize(new_len, 0);
        self.data = data.into_boxed_slice();
        self.resync_vbit();
    }

    /// Rebuild [`Vxl::vbit`] from the current layout: the columns of every
    /// mip are in use, everything between and behind them is free.
    ///
    /// Each column is measured with [`slng`]. The next offset says nothing
    /// about its end, because edits scatter the columns.
    pub(super) fn resync_vbit(&mut self) {
        let mut vbit = vec![0; (self.data.len() / 4).div_ceil(32)].into_boxed_slice();
        for mip in 0..self.mip_count() {
            let table = self.column_offset_for_mip(mip);
            for &offset in &table[..table.len() - 1] {
                let len = slng(&self.data[offset as usize..]);
                mark_used(&mut vbit, offset / 4..offset / 4 + (len / 4) as u32);
            }
        }
        self.vbit = vbit;
        self.vbiti = 0;
    }

    /// Allocate `n_bytes` of slab pool, returning a byte offset into
    /// [`Vxl::data`]. Voxlap's `voxalloc`, except that a full pool
    /// grows. Reserving enough up front avoids the copies.
    ///
    /// `n_bytes` MUST be a positive multiple of 4 (slab records are
    /// dword-aligned).
    ///
    /// # Panics
    ///
    /// - Panics if [`Vxl::reserve_edit_capacity`] was not called first
    ///   (`vbit` is empty).
    /// - Panics if `n_bytes == 0` or not a multiple of 4.
    /// - Panics if the pool would have to grow past 4 GiB, the reach of
    ///   the `u32` column offsets.
    pub fn voxalloc(&mut self, n_bytes: u32) -> u32 {
        assert!(
            !self.vbit.is_empty(),
            "voxalloc requires reserve_edit_capacity"
        );
        assert!(
            n_bytes > 0 && n_bytes.is_multiple_of(4),
            "voxalloc n_bytes must be a positive multiple of 4 (got {n_bytes})"
        );

        let words = n_bytes / 4;
        loop {
            if let Some(start) = self.find_free(words) {
                self.vbiti = start + words;
                mark_used(&mut self.vbit, start..self.vbiti);
                return start * 4;
            }
            self.grow_pool(n_bytes as usize);
        }
    }

    /// First dword of a free run of `words`, searched from the roving
    /// index and then once more from the start of the pool.
    #[inline]
    fn find_free(&mut self, words: u32) -> Option<u32> {
        let total = u32::try_from(self.data.len() / 4).expect("pool dwords fit in u32");
        let last = total.checked_sub(words)?;
        for _ in 0..2 {
            while self.vbiti < total {
                if !vbit_is_set(&self.vbit, self.vbiti) {
                    // Walk back to the first dword of this free run.
                    let mut start = self.vbiti;
                    while start > 0 && !vbit_is_set(&self.vbit, start - 1) {
                        start -= 1;
                    }
                    if start <= last
                        && word_masks(start..start + words)
                            .all(|(w, mask)| self.vbit[w] & mask == 0)
                    {
                        return Some(start);
                    }
                }
                self.vbiti += words;
            }
            self.vbiti = 0;
        }
        None
    }

    /// Append free space for at least `n_bytes`. Growing by half the pool
    /// keeps the copying cheap over many allocations.
    #[cold]
    #[inline(never)]
    fn grow_pool(&mut self, n_bytes: usize) {
        const MAX_POOL: usize = u32::MAX as usize & !3;
        let old_len = self.data.len();
        let new_len = (old_len + n_bytes.max(old_len / 2))
            .next_multiple_of(4)
            .min(MAX_POOL);
        assert!(
            new_len >= old_len + n_bytes,
            "voxalloc: slab pool cannot exceed 4 GiB"
        );
        let mut data = std::mem::take(&mut self.data).into_vec();
        data.reserve_exact(new_len - old_len);
        data.resize(new_len, 0);
        self.data = data.into_boxed_slice();
        let mut vbit = std::mem::take(&mut self.vbit).into_vec();
        vbit.resize((new_len / 4).div_ceil(32), 0);
        self.vbit = vbit.into_boxed_slice();
        self.vbiti = (old_len / 4) as u32;
    }

    /// Free the slab at `byte_offset` (which must point at the start
    /// of a slab chain previously returned by [`Vxl::voxalloc`] or
    /// recorded in a column table). Voxlap's `voxdealloc`
    ///
    /// Length is recovered by walking the slab chain via [`slng`] —
    /// the caller does not pass it.
    ///
    /// # Panics
    ///
    /// Panics if [`Vxl::reserve_edit_capacity`] was not called first.
    #[inline]
    pub fn voxdealloc(&mut self, byte_offset: u32) {
        assert!(
            !self.vbit.is_empty(),
            "voxdealloc requires reserve_edit_capacity"
        );
        let len_bytes = u32::try_from(slng(&self.data[byte_offset as usize..]))
            .expect("slab length fits in u32");
        let start = byte_offset / 4;
        for (w, mask) in word_masks(start..start + len_bytes / 4) {
            self.vbit[w] &= !mask;
        }
    }
}

/// The bitmap words covering a dword range, each with a mask of its bits.
#[inline]
fn word_masks(range: Range<u32>) -> impl Iterator<Item = (usize, u32)> {
    let Range { start, end } = range;
    let (first, last) = (start / 32, (end - 1) / 32);
    (first..end.div_ceil(32)).map(move |w| {
        let from = if w == first { start % 32 } else { 0 };
        let to = if w == last { (end - 1) % 32 } else { 31 };
        (w as usize, (u32::MAX << from) & (u32::MAX >> (31 - to)))
    })
}

fn mark_used(vbit: &mut [u32], range: Range<u32>) {
    for (w, mask) in word_masks(range) {
        vbit[w] |= mask;
    }
}

#[inline]
fn vbit_is_set(vbit: &[u32], dword_idx: u32) -> bool {
    let word = (dword_idx >> 5) as usize;
    let bit = dword_idx & 31;
    (vbit[word] >> bit) & 1 != 0
}
