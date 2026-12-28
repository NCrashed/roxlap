//! Shared little-endian byte cursor for the format parsers.
//!
//! Returns a generic [`OutOfBounds`] error that each format converts
//! into its own `ParseError::Truncated` variant via `From`.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OutOfBounds {
    pub at: usize,
    pub need: usize,
}

// Keep each public error enum independent while translating the cursor's
// failed read into the same pair of fields in every participating format.
macro_rules! impl_truncated {
    ($error:ty) => {
        impl From<$crate::bytes::OutOfBounds> for $error {
            fn from(e: $crate::bytes::OutOfBounds) -> Self {
                Self::Truncated {
                    at: e.at,
                    need: e.need,
                }
            }
        }
    };
}
pub(crate) use impl_truncated;

pub(crate) struct Cursor<'a> {
    bytes: &'a [u8],
    pub(crate) pos: usize,
}

impl<'a> Cursor<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    pub(crate) fn remaining(&self) -> usize {
        self.rest().len()
    }

    pub(crate) fn rest(&self) -> &'a [u8] {
        &self.bytes[self.pos..]
    }

    pub(crate) fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], OutOfBounds> {
        let slice = self.rest().get(..n).ok_or(OutOfBounds {
            at: self.pos,
            need: n,
        })?;
        self.pos += n;
        Ok(slice)
    }

    pub(crate) fn read_array<const N: usize>(&mut self) -> Result<[u8; N], OutOfBounds> {
        Ok(self
            .read_bytes(N)?
            .try_into()
            .expect("read exactly N bytes"))
    }

    pub(crate) fn read_u8(&mut self) -> Result<u8, OutOfBounds> {
        self.read_array().map(u8::from_le_bytes)
    }

    pub(crate) fn read_u16(&mut self) -> Result<u16, OutOfBounds> {
        self.read_array().map(u16::from_le_bytes)
    }

    pub(crate) fn read_u32(&mut self) -> Result<u32, OutOfBounds> {
        self.read_array().map(u32::from_le_bytes)
    }

    pub(crate) fn read_i16(&mut self) -> Result<i16, OutOfBounds> {
        self.read_array().map(i16::from_le_bytes)
    }

    pub(crate) fn read_i32(&mut self) -> Result<i32, OutOfBounds> {
        self.read_array().map(i32::from_le_bytes)
    }

    pub(crate) fn read_f32(&mut self) -> Result<f32, OutOfBounds> {
        self.read_array().map(f32::from_le_bytes)
    }

    pub(crate) fn read_u32x3(&mut self) -> Result<[u32; 3], OutOfBounds> {
        Ok([self.read_u32()?, self.read_u32()?, self.read_u32()?])
    }

    pub(crate) fn read_f32x3(&mut self) -> Result<[f32; 3], OutOfBounds> {
        Ok([self.read_f32()?, self.read_f32()?, self.read_f32()?])
    }

    /// Keep the allocation bounded by the input, but still read each field
    /// so a short record reports the exact offset and size of the failed read.
    pub(crate) fn read_vec<T, E>(
        &mut self,
        count: usize,
        record_bytes: usize,
        mut read: impl FnMut(&mut Self) -> Result<T, E>,
    ) -> Result<Vec<T>, E> {
        let mut items = Vec::with_capacity(self.clamped_capacity(count, record_bytes));
        for _ in 0..count {
            items.push(read(self)?);
        }
        Ok(items)
    }

    /// The caller must bound the row count separately if rows can be empty.
    pub(crate) fn read_rows<T>(
        &mut self,
        rows: usize,
        columns: usize,
        record_bytes: usize,
        read: impl Fn(&mut Self) -> Result<T, OutOfBounds>,
    ) -> Result<Vec<Vec<T>>, OutOfBounds> {
        self.read_vec(rows, columns.saturating_mul(record_bytes), |cur| {
            cur.read_vec(columns, record_bytes, &read)
        })
    }

    /// QE.6b — capacity clamp for length-prefixed reads: a crafted
    /// count can't drive `Vec::with_capacity` past what the remaining
    /// bytes could possibly encode (`elem_size` = minimum bytes per
    /// element). A lying count still fails the subsequent reads with
    /// [`OutOfBounds`] — this only defuses the allocation bomb that
    /// would abort the process before those reads ran.
    pub(crate) fn clamped_capacity(&self, declared: usize, elem_size: usize) -> usize {
        declared.min(self.remaining() / elem_size.max(1))
    }
}

/// Write a count or byte length in the four bytes the formats give it.
/// Panics on longer data, which none of them can store.
pub(crate) fn put_u32_len(out: &mut Vec<u8>, len: usize) {
    let len = u32::try_from(len).expect("length must fit in u32");
    out.extend_from_slice(&len.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacity_counts_complete_records_in_the_unread_suffix() {
        let mut cur = Cursor::new(&[0; 17]);
        cur.read_u32().unwrap();
        assert_eq!(cur.clamped_capacity(usize::MAX, 4), 3);
        assert_eq!(cur.clamped_capacity(2, 4), 2);
        assert_eq!(cur.clamped_capacity(usize::MAX, 0), 13);
    }

    #[test]
    fn failed_reads_leave_the_cursor_at_the_first_missing_field() {
        let mut cur = Cursor::new(&[1, 2, 3]);
        assert_eq!(cur.read_u8(), Ok(1));
        for need in [3, usize::MAX] {
            assert_eq!(cur.read_bytes(need), Err(OutOfBounds { at: 1, need }));
        }
        assert_eq!(cur.read_u16(), Ok(0x0302));
    }
}
