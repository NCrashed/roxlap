//! Two alternating commit pointers sit in separate 4 KiB sectors. The
//! payload and the new index reach disk before either pointer is touched.
use super::{File, MAX_RECORD, Path, codec, damaged, io};
use bincode::Options;
use serde::{Deserialize, Serialize};
use std::io::{Read, Seek, SeekFrom, Write};
use tempfile::NamedTempFile;

pub(in super::super) const MAGIC: &[u8; 8] = b"RXDEST\0\x02";
const DATA: u64 = 8192;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in super::super) struct Block {
    start: u64,
    len: u32,
    crc: u32,
}

impl Block {
    pub(super) fn key(self) -> (u32, u32) {
        (self.len, self.crc)
    }

    pub(in super::super) fn read(self, f: &mut File) -> io::Result<Vec<u8>> {
        if self.len as usize > MAX_RECORD || self.start < DATA {
            return Err(damaged());
        }
        f.seek(SeekFrom::Start(self.start))?;
        let mut bytes = vec![0; self.len as usize];
        f.read_exact(&mut bytes)?;
        if crc32fast::hash(&bytes) != self.crc {
            return Err(damaged());
        }
        Ok(bytes)
    }

    pub(super) fn append(f: &mut File, b: &[u8]) -> io::Result<Self> {
        if b.len() > MAX_RECORD {
            return Err(damaged());
        }
        let start = f.seek(SeekFrom::End(0))?;
        f.write_all(b)?;
        Ok(Self {
            start,
            len: b.len() as u32,
            crc: crc32fast::hash(b),
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Root {
    generation: u64,
    index: Block,
}

impl Root {
    fn offset(slot: u64) -> SeekFrom {
        SeekFrom::Start(slot * 4096 + 8)
    }

    fn read(f: &mut File, slot: u64) -> io::Result<Self> {
        f.seek(Self::offset(slot))?;
        let mut raw = [0; 28];
        f.read_exact(&mut raw)?;
        if crc32fast::hash(&raw[..24]).to_le_bytes() != raw[24..] {
            return Err(damaged());
        }
        codec().deserialize(&raw[..24]).map_err(|_| damaged())
    }

    fn records(self, f: &mut File) -> io::Result<Vec<Block>> {
        let bytes = self.index.read(f)?;
        let pages: Vec<Block> = codec().deserialize(&bytes).map_err(|_| damaged())?;
        for b in &pages {
            if b.start < DATA
                || b.len as usize > MAX_RECORD
                || b.start.saturating_add(u64::from(b.len)) > self.index.start
            {
                return Err(damaged());
            }
        }
        Ok(pages)
    }

    pub(super) fn publish(
        f: &mut File,
        previous: Option<Self>,
        pages: &[Block],
    ) -> io::Result<Self> {
        let generation = previous
            .map_or(Some(0), |p| p.generation.checked_add(1))
            .ok_or_else(damaged)?;
        let bytes = codec().serialize(pages).map_err(io::Error::other)?;
        let root = Self {
            generation,
            index: Block::append(f, &bytes)?,
        };
        f.sync_all()?;
        root.install(f)?;
        Ok(root)
    }

    fn install(self, f: &mut File) -> io::Result<()> {
        let raw = codec().serialize(&self).map_err(io::Error::other)?;
        f.seek(Self::offset(self.generation % 2))?;
        f.write_all(&raw)?;
        f.write_all(&crc32fast::hash(&raw).to_le_bytes())?;
        f.sync_all()?;
        Ok(())
    }
}

pub(super) struct Previous {
    pub file: File,
    pub root: Root,
    pub pages: Vec<Block>,
}

fn latest(f: &mut File) -> io::Result<(Root, Vec<Block>)> {
    let mut valid: Vec<_> = (0..2).filter_map(|s| Root::read(f, s).ok()).collect();
    valid.sort_by_key(|r| std::cmp::Reverse(r.generation));
    valid
        .into_iter()
        .find_map(|r| r.records(f).ok().map(|p| (r, p)))
        .ok_or_else(damaged)
}

pub(in super::super) fn pages(f: &mut File) -> io::Result<Vec<Block>> {
    latest(f).map(|(_, pages)| pages)
}

fn has_journal_header(file: &mut File) -> io::Result<bool> {
    if file.metadata()?.len() < 8 {
        return Ok(false);
    }
    let mut magic = [0; 8];
    file.read_exact(&mut magic)?;
    Ok(&magic == MAGIC)
}

impl Previous {
    pub fn open(path: &Path) -> io::Result<Option<Self>> {
        let mut file = match File::options().read(true).write(true).open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        file.try_lock().map_err(io::Error::from)?;
        if !has_journal_header(&mut file)? {
            return Ok(None);
        }
        let (root, pages) = latest(&mut file)?;
        Ok(Some(Self { file, root, pages }))
    }

    pub fn compact(&self) -> io::Result<bool> {
        let live = self
            .pages
            .iter()
            .map(|p| u64::from(p.len) + 16)
            .sum::<u64>();
        Ok(self.file.metadata()?.len() > DATA + (1 << 20) + 2 * live)
    }
}

pub(super) fn fresh(path: &Path) -> io::Result<NamedTempFile> {
    let mut temp = NamedTempFile::new_in(path.parent().ok_or_else(damaged)?)?;
    temp.write_all(MAGIC)?;
    temp.as_file().set_len(DATA)?;
    Ok(temp)
}
