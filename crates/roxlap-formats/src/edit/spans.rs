//! In-place operations on half-open solid runs. The last pair ends at
//! MAXZDIM and may itself contain voxels. Never look past that pair.

use super::MAXZDIM;

/// Length in integers, including the final pair. The rest is scratch.
fn used(spans: &[i32]) -> usize {
    let mut len = 2;
    while spans[len - 1] < MAXZDIM {
        len += 2;
    }
    len
}

/// Prepend one run to the affected suffix, shifting its terminator too.
fn prepend(spans: &mut [i32], run: [i32; 2]) {
    let len = used(spans);
    spans.copy_within(..len, 2);
    spans[..2].copy_from_slice(&run);
}

/// Keep the suffix starting at `offset` and retire the first stale pair.
/// Some readers stop at a top of 256 even when the last run is solid.
fn discard_prefix(spans: &mut [i32], offset: usize) {
    if offset == 0 {
        return;
    }
    let len = used(&spans[offset..]);
    spans.copy_within(offset..offset + len, 0);
    spans[len..len + 2].fill(MAXZDIM);
}

/// Carve `[y0, y1)` to air, clamping the end to the world bottom.
/// A split or a bottom-reaching carve can require one spare pair.
/// Empty intervals and empty buffers are ignored.
pub fn delslab(mut spans: &mut [i32], y0: i32, y1: i32) {
    let y1 = y1.min(MAXZDIM);
    if y0 >= y1 || spans.is_empty() {
        return;
    }
    while spans[1] <= y0 {
        spans = &mut spans[2..];
    }
    if spans[0] < y0 {
        if y1 < spans[1] {
            // Keep both pieces of this run.
            prepend(spans, [spans[0], y0]);
            spans[2] = y1;
            return;
        }
        spans[1] = y0;
        spans = &mut spans[2..];
    }
    if y1 == MAXZDIM {
        spans[..2].fill(MAXZDIM);
        return;
    }
    let mut next = 0;
    while spans[next + 1] <= y1 {
        next += 2;
    }
    discard_prefix(spans, next);
    spans[0] = spans[0].max(y1);
}

/// Insert solid voxels in `[y0, y1)`, merging touching runs. The caller
/// bounds `y1` to [`MAXZDIM`] and provides a spare pair for an insertion
/// wholly in air. Empty intervals and empty buffers are ignored.
pub fn insslab(mut spans: &mut [i32], y0: i32, y1: i32) {
    if y0 >= y1 || spans.is_empty() {
        return;
    }
    while spans[1] < y0 {
        spans = &mut spans[2..];
    }
    if y1 < spans[0] {
        prepend(spans, [y0, y1]);
        return;
    }

    // Merge into the last touched run. A bottom-reaching run or pure
    // terminator has no successor, even in an exactly sized buffer.
    let top = spans[0].min(y0);
    let mut last = 0;
    while spans[last + 1] < MAXZDIM && spans[last + 2] <= y1 {
        last += 2;
    }
    discard_prefix(spans, last);
    spans[0] = top;
    spans[1] = spans[1].max(y1);
}
