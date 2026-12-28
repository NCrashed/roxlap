//! An incremental checkpoint retains immutable records in one file. Only
//! a fully published generation can be a source of unchanged chunk handles.
mod store;
mod terrain;
use super::{File, MAX_RECORD, Path, PathBuf, Reader, Target, Writer, codec, damaged, io};
use glam::IVec3;
use roxlap_formats::vxl::{self, Vxl};
use roxlap_scene::{GridId, SceneInstance, archive::ArchivedChunk};
use std::{
    collections::HashMap,
    sync::Arc,
    thread::{self, JoinHandle},
};
pub(super) use store::{Block, MAGIC, pages};
use store::{Previous, Root};

/// Number of payload records in the committed generation. Excludes its index.
#[derive(Clone, Copy, Debug, Default)]
pub struct SaveStats {
    /// Terrain chunks captured by the host instead of referencing an existing page.
    pub captured_chunks: usize,
    /// Payload records appended or copied during compaction.
    pub written: usize,
    /// Existing payloads referenced directly.
    pub reused: usize,
    /// True if old inaccessible records were reclaimed.
    pub compacted: bool,
}

type Key = (SceneInstance, GridId, IVec3, u64);
pub(super) struct Cache {
    path: PathBuf,
    root: Root,
    chunks: HashMap<Key, Block>,
}

/// One sequential save queue per host. A job owns its immutable snapshot.
/// Dropping the queue joins the writer, including on normal game shutdown.
#[derive(Default)]
pub struct Journal {
    job: Option<JoinHandle<Option<Arc<Cache>>>>,
    cache: Option<Arc<Cache>>,
}

impl Journal {
    fn join(&mut self) -> io::Result<()> {
        if let Some(job) = self.job.take() {
            self.cache = job
                .join()
                .map_err(|_| io::Error::other("checkpoint worker panicked"))?;
        }
        Ok(())
    }

    /// Begin capturing a generation at a tick boundary. Waits for any
    /// previous submission. The destination is only opened by the worker.
    ///
    /// # Errors
    /// A previous worker panicked or the path could not be resolved.
    pub fn begin(&mut self, path: impl AsRef<Path>) -> io::Result<Writer> {
        self.join()?;
        let path = std::path::absolute(path)?;
        let prior = self.cache.as_ref().filter(|c| c.path == path).cloned();
        let batch = Batch {
            prior,
            entries: Vec::new(),
        };
        Ok(Writer {
            target: Target::Incremental(Box::new(batch)),
            path,
        })
    }

    /// Encode captured chunks and publish in the background. The callback
    /// runs on the writer thread after sync. Keep it short and nonblocking.
    ///
    /// # Errors
    /// Rejects a linear writer, a second pending job or thread creation failure.
    pub fn submit(
        &mut self,
        out: Writer,
        done: impl FnOnce(io::Result<SaveStats>) + Send + 'static,
    ) -> io::Result<()> {
        let Target::Incremental(batch) = out.target else {
            return Err(damaged());
        };
        if self.job.is_some() {
            return Err(io::Error::other("checkpoint already pending"));
        }
        self.job = Some(
            thread::Builder::new()
                .name("roxlap-save".into())
                .spawn(move || match batch.commit(&out.path) {
                    Ok((stats, cache)) => {
                        done(Ok(stats));
                        Some(Arc::new(cache))
                    }
                    Err(e) => {
                        done(Err(e));
                        None
                    }
                })?,
        );
        Ok(())
    }
}

impl Drop for Journal {
    fn drop(&mut self) {
        let _ = self.join();
    }
}

enum Payload {
    Bytes(Vec<u8>),
    Packed(Box<Vxl>),
    Disk(ArchivedChunk),
    Reuse(Block),
}

pub(super) struct Batch {
    prior: Option<Arc<Cache>>,
    entries: Vec<(Option<Key>, Payload)>,
}

struct Sink {
    old: Option<Previous>,
    file: File,
    matches: HashMap<(u32, u32), Vec<Block>>,
    stats: SaveStats,
}

impl Sink {
    fn open(
        old: Option<Previous>,
        path: &Path,
    ) -> io::Result<(Self, Option<tempfile::NamedTempFile>)> {
        let replace = old
            .as_ref()
            .map(Previous::compact)
            .transpose()?
            .unwrap_or(true);
        let temp = replace.then(|| store::fresh(path)).transpose()?;
        let sink = Self::new(old, temp.as_ref().map(tempfile::NamedTempFile::as_file))?;
        Ok((sink, temp))
    }

    fn new(old: Option<Previous>, temp: Option<&File>) -> io::Result<Self> {
        let mut matches = HashMap::<_, Vec<Block>>::new();
        if temp.is_none() {
            for &b in &old.as_ref().unwrap().pages {
                let list = matches.entry(b.key()).or_default();
                if list.last() != Some(&b) {
                    list.push(b);
                }
            }
        }
        let file = match temp {
            Some(f) => f.try_clone()?,
            None => old.as_ref().unwrap().file.try_clone()?,
        };
        let stats = SaveStats {
            compacted: temp.is_some() && old.is_some(),
            ..Default::default()
        };
        Ok(Self {
            old,
            file,
            matches,
            stats,
        })
    }

    fn identical(&mut self, bytes: &[u8]) -> io::Result<Option<Block>> {
        let key = (bytes.len() as u32, crc32fast::hash(bytes));
        if let Some(options) = self.matches.get(&key) {
            for &b in options {
                // Checksums are only a lookup hint. Never alias different records.
                if b.read(&mut self.file)? == bytes {
                    return Ok(Some(b));
                }
            }
        }
        Ok(None)
    }

    fn store(&mut self, payload: Payload) -> io::Result<Block> {
        let bytes = match payload {
            Payload::Bytes(data) => data,
            Payload::Packed(v) => vxl::serialize(&v),
            Payload::Disk(disk) => vxl::serialize(&disk.read_uncached()?),
            Payload::Reuse(block) => {
                let old = self.old.as_mut().ok_or_else(damaged)?;
                let data = block.read(&mut old.file)?;
                if !self.stats.compacted {
                    self.stats.reused += 1;
                    return Ok(block);
                }
                data
            }
        };
        self.store_bytes(&bytes)
    }

    fn store_bytes(&mut self, bytes: &[u8]) -> io::Result<Block> {
        if let Some(b) = self.identical(bytes)? {
            self.stats.reused += 1;
            return Ok(b);
        }
        self.stats.written += 1;
        Block::append(&mut self.file, bytes)
    }
}

impl Batch {
    pub(super) fn push(&mut self, bytes: Vec<u8>) {
        self.entries.push((None, Payload::Bytes(bytes)));
    }

    fn previous(&self, path: &Path) -> io::Result<Option<Previous>> {
        let old = Previous::open(path)?;
        if self
            .entries
            .iter()
            .any(|(_, p)| matches!(p, Payload::Reuse(_)))
            && let Some(cache) = &self.prior
            && old.as_ref().map(|p| p.root) != Some(cache.root)
        {
            return Err(io::Error::other("checkpoint replaced during capture"));
        }
        Ok(old)
    }

    fn write(self, sink: &mut Sink) -> io::Result<(Vec<Block>, HashMap<Key, Block>)> {
        let mut chunks = HashMap::new();
        let mut blocks = Vec::with_capacity(self.entries.len());
        for (key, entry) in self.entries {
            if key.is_some() && !matches!(entry, Payload::Reuse(_)) {
                sink.stats.captured_chunks += 1;
            }
            let b = sink.store(entry)?;
            blocks.push(b);
            if let Some(key) = key {
                chunks.insert(key, b);
            }
        }
        Ok((blocks, chunks))
    }

    pub(super) fn commit(self, path: &Path) -> io::Result<(SaveStats, Cache)> {
        let old = self.previous(path)?;
        let (mut sink, temp) = Sink::open(old, path)?;
        let (blocks, chunks) = self.write(&mut sink)?;
        let prior = if temp.is_some() {
            None
        } else {
            sink.old.as_ref().map(|p| p.root)
        };
        let root = Root::publish(&mut sink.file, prior, &blocks)?;
        if let Some(temp) = temp {
            drop(sink.file);
            drop(sink.old);
            temp.persist(path).map_err(|e| e.error)?;
        }
        Ok((
            sink.stats,
            Cache {
                root,
                path: path.into(),
                chunks,
            },
        ))
    }
}
