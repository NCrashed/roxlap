//! Placement of the models' voxels in the shared colour buffers.

/// Per-entry placement of one model's `colors`
/// (and the parallel `dirs`) within the shared registry buffers: a
/// `[off, off+cap)` word window holding `len` live words. `cap >= len`
/// gives slack so a carve that *grows* the surface-voxel count can be
/// rewritten in place without relocating.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ColorSlot {
    pub(super) off: u32,
    pub(super) cap: u32,
    pub(super) len: u32,
}

/// First-fit suballocator over the parallel `colors`/`dirs` buffers
/// (same offsets/ranks → one allocator drives both). Each registry
/// entry owns a [`ColorSlot`]; growth past a slot's `cap` relocates it
/// (freeing the old block) via the free list or a bump tail, and only
/// when the tail would exceed `cap_total` does the caller grow + repack
/// the whole buffer. Pure (no GPU) so it unit-tests on its own.
#[derive(Debug, Default)]
pub(super) struct ColorsAllocator {
    /// Per-entry slot, indexed by entry id.
    pub(super) slots: Vec<ColorSlot>,
    /// Freed `(off, cap)` blocks available for first-fit reuse.
    pub(super) free: Vec<(u32, u32)>,
    /// Next bump-allocation position (words).
    pub(super) tail: u32,
    /// Total buffer capacity in words.
    cap_total: u32,
}

/// Slack-padded capacity for a `len`-word array: +25% + 16 words, so a
/// few extra surface voxels from a carve fit without relocating.
fn slot_cap(len: u32) -> u32 {
    len + len / 4 + 16
}

/// Capacity in words for a grown buffer, so that a burst of new models
/// doesn't grow it again each time.
pub(super) fn with_headroom(used: u32) -> u32 {
    used + used / 2 + 256
}

impl ColorsAllocator {
    #[cfg(test)]
    pub(super) fn slot(&self, entry: usize) -> ColorSlot {
        self.slots[entry]
    }

    /// Entries from `first` on, grouped into runs without gaps.
    // A recycled block may be much bigger than its new contents.
    // End the write there rather than staging its old capacity as padding.
    pub(super) fn upload_runs(&self, first: usize) -> impl Iterator<Item = &[ColorSlot]> {
        self.slots[first..].chunk_by(|a, b| a.off + a.cap == b.off && a.cap <= slot_cap(a.len))
    }

    /// (source, destination, words) to move the unchanged prefix on the GPU.
    /// Merge neighbours only when their displacement also matches, so slack
    /// in a recycled block cannot move the following entry to the wrong offset.
    pub(super) fn relocations(&self, old: &Self, prefix: usize) -> Vec<(u32, u32, u32)> {
        let mut runs = Vec::new();
        let mut next = None;
        for (src, dst) in old.slots[..prefix].iter().zip(&self.slots) {
            if dst.len == 0 {
                continue;
            }
            debug_assert_eq!(src.len, dst.len);
            if let Some((source, start, words)) = runs.last_mut()
                && next == Some(src.off)
                && src.off - *source == dst.off - *start
            {
                *words = dst.off - *start + dst.len;
            } else {
                runs.push((src.off, dst.off, dst.len));
            }
            next = Some(src.off + src.cap);
        }
        runs
    }

    pub(super) fn cap_total(&self) -> u32 {
        self.cap_total
    }

    /// Repack ALL entries compactly to fit `new_lens`, resetting the
    /// free list + tail and choosing a fresh `cap_total` with headroom.
    /// Used at initial build and on a buffer grow.
    pub(super) fn repack(&mut self, new_lens: &[u32]) {
        self.free.clear();
        let mut off = 0u32;
        let mut slots = Vec::with_capacity(new_lens.len());
        for &len in new_lens {
            // A 0-length (dead / removed) entry takes no space — keeps a
            // tombstone slot so entry ids stay positional.
            let cap = if len == 0 { 0 } else { slot_cap(len) };
            slots.push(ColorSlot { off, cap, len });
            off += cap;
        }
        self.slots = slots;
        self.tail = off;
        self.cap_total = with_headroom(off);
    }

    /// Fit `new_len` words into `entry`'s slot, moving it if it outgrew
    /// its slack. `None` means the buffer must grow and be repacked.
    pub(super) fn place(&mut self, entry: usize, new_len: u32) -> Option<u32> {
        let old = self.slots[entry];
        if new_len <= old.cap {
            self.slots[entry].len = new_len;
            return Some(old.off);
        }
        self.slots[entry] = self.allocate(new_len)?;
        self.release(old);
        Some(self.slots[entry].off)
    }

    /// Add a slot for a new entry. On `None` no slot is added, since the
    /// repack that must follow rebuilds them all.
    pub(super) fn push(&mut self, new_len: u32) -> Option<u32> {
        let slot = self.allocate(new_len)?;
        self.slots.push(slot);
        Some(slot.off)
    }

    /// Give `entry`'s block back and leave an empty slot, so the ids of
    /// other entries stay valid.
    pub(super) fn free(&mut self, entry: usize) {
        let slot = std::mem::take(&mut self.slots[entry]);
        self.release(slot);
    }

    /// The first freed block that is big enough, or space at the end.
    fn allocate(&mut self, len: u32) -> Option<ColorSlot> {
        if let Some(i) = self.free.iter().position(|&(_, cap)| cap >= len) {
            let (off, cap) = self.free.remove(i);
            return Some(ColorSlot { off, cap, len });
        }
        let (off, cap) = (self.tail, slot_cap(len));
        (off + cap <= self.cap_total).then(|| {
            self.tail += cap;
            ColorSlot { off, cap, len }
        })
    }

    fn release(&mut self, slot: ColorSlot) {
        if slot.cap > 0 {
            self.free.push((slot.off, slot.cap));
        }
    }
}
