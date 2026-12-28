//! Versioned, record-oriented destruction checkpoints. Write a host header
//! first, then the scene and physics records in a fixed order. Only publish
//! a newly constructed world after [Reader::finish] succeeds.
//!
//! Use [Journal] for a single-file incremental save with background commit.
//! [Writer::create] retains the synchronous, portable linear format.
mod journal;
use bincode::Options;
pub use journal::{Journal, SaveStats};
use serde::{Serialize, de::DeserializeOwned};
use std::{
    fs::File,
    io::{self, BufReader, Read, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

const MAGIC: &[u8; 8] = b"RXDEST\0\x01";
const MAX_RECORD: usize = 256 << 20;

pub(crate) fn damaged() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid destruction checkpoint")
}

fn codec() -> impl Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_limit(MAX_RECORD as u64)
}

enum Target {
    Linear(NamedTempFile),
    Incremental(Box<journal::Batch>),
}

/// A staged checkpoint. Dropping it before submission aborts the save.
pub struct Writer {
    target: Target,
    path: PathBuf,
}

impl Writer {
    /// Start a new checkpoint. The parent directory must exist.
    ///
    /// # Errors
    /// Reports temporary file creation and header write errors.
    pub fn create(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = std::path::absolute(path)?;
        let mut file = NamedTempFile::new_in(path.parent().ok_or_else(damaged)?)?;
        file.write_all(MAGIC)?;
        Ok(Self {
            target: Target::Linear(file),
            path,
        })
    }

    /// Append one length-delimited record with a CRC. Keep records below 256 MiB.
    ///
    /// # Errors
    /// Abort the writer on serialization, size or file errors.
    pub fn write<T: Serialize + ?Sized>(&mut self, value: &T) -> io::Result<()> {
        let bytes = codec().serialize(value).map_err(io::Error::other)?;
        self.bytes(bytes)
    }

    fn bytes(&mut self, bytes: Vec<u8>) -> io::Result<()> {
        if bytes.len() > MAX_RECORD {
            return Err(damaged());
        }
        match &mut self.target {
            Target::Linear(file) => {
                file.write_all(&(bytes.len() as u32).to_le_bytes())?;
                file.write_all(&crc32fast::hash(&bytes).to_le_bytes())?;
                file.write_all(&bytes)
            }
            Target::Incremental(batch) => {
                batch.push(bytes);
                Ok(())
            }
        }
    }

    /// Publish synchronously. For a background write use [Journal::submit].
    ///
    /// # Errors
    /// Returns the underlying sync or rename failure.
    pub fn commit(self) -> io::Result<()> {
        match self.target {
            Target::Linear(file) => {
                file.as_file().sync_all()?;
                file.persist(self.path).map_err(|e| e.error)?;
            }
            Target::Incremental(batch) => {
                batch.commit(&self.path)?;
            }
        }
        Ok(())
    }
}

/// A checkpoint cursor. Read the same record types in their original order.
pub struct Reader {
    file: BufReader<File>,
    remaining: u64,
    pages: Option<std::vec::IntoIter<journal::Block>>,
}

impl Reader {
    /// Open a checkpoint produced by this format version.
    ///
    /// # Errors
    /// Fails for missing files, bad signatures and unsupported versions.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut file = BufReader::new(File::open(path)?);
        let mut magic = [0; 8];
        file.read_exact(&mut magic)?;
        if &magic == journal::MAGIC {
            let pages = journal::pages(file.get_mut())?;
            return Ok(Self {
                file,
                remaining: 0,
                pages: Some(pages.into_iter()),
            });
        }
        if &magic != MAGIC {
            return Err(damaged());
        }
        let remaining = file.get_ref().metadata()?.len().saturating_sub(8);
        Ok(Self {
            file,
            remaining,
            pages: None,
        })
    }

    /// Verify and decode the next record.
    ///
    /// # Errors
    /// Fails on truncation, invalid lengths, damaged records or type errors.
    pub fn read<T: DeserializeOwned>(&mut self) -> io::Result<T> {
        codec().deserialize(&self.bytes()?).map_err(|_| damaged())
    }

    fn bytes(&mut self) -> io::Result<Vec<u8>> {
        if let Some(pages) = &mut self.pages {
            return pages.next().ok_or_else(damaged)?.read(self.file.get_mut());
        }
        let mut header = [0; 8];
        self.file.read_exact(&mut header)?;
        let n = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
        self.remaining = self
            .remaining
            .checked_sub(n as u64 + 8)
            .ok_or_else(damaged)?;
        if n > MAX_RECORD {
            return Err(damaged());
        }
        let mut bytes = vec![0; n];
        self.file.read_exact(&mut bytes)?;
        if crc32fast::hash(&bytes).to_le_bytes() != header[4..] {
            return Err(damaged());
        }
        Ok(bytes)
    }

    /// Check that the host consumed the entire file.
    ///
    /// # Errors
    /// Unexpected trailing records or bytes.
    pub fn finish(self) -> io::Result<()> {
        if self.remaining == 0 && self.pages.is_none_or(|p| p.len() == 0) {
            Ok(())
        } else {
            Err(damaged())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn aborted_replacement_keeps_the_previous_checkpoint_and_detects_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("slot");
        let mut w = Writer::create(&path).unwrap();
        w.write(&123_u32).unwrap();
        w.commit().unwrap();
        let mut w = Writer::create(&path).unwrap();
        w.write(&42_u32).unwrap();
        drop(w);
        assert_eq!(dir.path().read_dir().unwrap().count(), 1);
        let mut r = Reader::open(&path).unwrap();
        assert_eq!(r.read::<u32>().unwrap(), 123);
        r.finish().unwrap();
        let data = std::fs::read(&path).unwrap();
        for index in [0, 7, 9, 13, 16] {
            let mut broken = data.clone();
            broken[index] ^= 1;
            std::fs::write(&path, broken).unwrap();
            assert!(
                Reader::open(&path)
                    .and_then(|mut r| r.read::<u32>())
                    .is_err()
            );
        }
        std::fs::write(&path, [data.as_slice(), &[1]].concat()).unwrap();
        let mut r = Reader::open(&path).unwrap();
        assert_eq!(r.read::<u32>().unwrap(), 123);
        assert!(r.finish().is_err());
    }
}
