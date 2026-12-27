//! Only the worker touches files or rebuilds voxel pages. One private file
//! per cold record, closed between jobs. Keep it until the host accepts a read.
use crate::{VoxelShape, VoxelVolume};
use glam::{DVec3, IVec3};
use roxlap_scene::VoxColor;
use std::{
    collections::HashMap,
    fs::File,
    io::{self, BufReader, BufWriter, Read, Write},
    sync::mpsc,
    thread,
};
use tempfile::{NamedTempFile, TempPath};

pub(crate) trait Record: Clone + Send + 'static {
    type Header: Send;
    type Ready: Send;
    fn encode(&self, out: &mut impl Write) -> io::Result<Self::Header>;
    fn decode(input: impl Read, header: &Self::Header) -> io::Result<Self>;
    fn prepare(self) -> io::Result<Self::Ready>;
}

#[derive(Clone)]
pub(super) struct Volume(pub VoxelVolume, pub DVec3, pub f64);

impl Record for Volume {
    type Header = (usize, DVec3, f64);
    type Ready = (VoxelVolume, VoxelShape);

    fn encode(&self, out: &mut impl Write) -> io::Result<Self::Header> {
        let volume = &self.0;
        for (p, color) in volume.cells() {
            out.write_all(&encode_cell(p, color, volume.material(p).unwrap()))?;
        }

        Ok((volume.cells().len(), self.1, self.2))
    }

    fn decode(input: impl Read, &(count, pivot, scale): &Self::Header) -> io::Result<Self> {
        Ok(Self(decode(input, count)?, pivot, scale))
    }

    fn prepare(self) -> io::Result<Self::Ready> {
        let Self(volume, pivot, scale) = self;
        let shape = volume
            .bake(pivot, scale)?
            .ok_or_else(|| io::Error::other("empty debris"))?;
        Ok((volume, shape))
    }
}

pub(crate) fn encode_cell(p: IVec3, color: VoxColor, material: u8) -> [u8; 17] {
    let mut bytes = [0; 17];
    for (word, n) in bytes
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip([p.x, p.y, p.z, color.0 as i32])
    {
        word.copy_from_slice(&n.to_le_bytes());
    }
    bytes[16] = material;
    bytes
}

pub(crate) fn decode_cell(buf: &[u8; 17]) -> (IVec3, VoxColor, u8) {
    let p =
        IVec3::from_array([0, 4, 8].map(|i| i32::from_le_bytes(buf[i..i + 4].try_into().unwrap())));
    let color = VoxColor(u32::from_le_bytes(buf[12..16].try_into().unwrap()));
    (p, color, buf[16])
}

fn decode(mut input: impl Read, count: usize) -> io::Result<VoxelVolume> {
    let mut volume = VoxelVolume::default();
    for _ in 0..count {
        let mut buf = [0; 17];
        input.read_exact(&mut buf)?;
        let (p, color, material) = decode_cell(&buf);
        volume.set_voxel(p, Some(color));
        volume.set_material(p, material);
    }
    if volume.cells().len() != count {
        return Err(io::Error::other("invalid debris cell coordinates"));
    }
    Ok(volume)
}

pub(super) enum Job<R> {
    Store(u64, R),
    Load(u64),
    Inspect(u64, mpsc::Sender<io::Result<R>>),
    Forget(u64),
    Stop,
}
pub(super) enum Reply<T> {
    Stored(bool),
    Loaded(io::Result<T>),
}

enum Backing<R: Record> {
    File(TempPath, R::Header),
    Memory(R),
}

impl<R: Record> Backing<R> {
    fn save(dir: &std::path::Path, record: &R) -> io::Result<Self> {
        let mut file = NamedTempFile::new_in(dir)?;
        let header = {
            let mut out = BufWriter::new(&mut file);
            let header = record.encode(&mut out)?;
            out.flush()?;
            header
        };
        Ok(Self::File(file.into_temp_path(), header))
    }

    fn read(&self) -> io::Result<R> {
        match self {
            Self::Memory(record) => Ok(record.clone()),
            Self::File(path, header) => R::decode(BufReader::new(File::open(path)?), header),
        }
    }
}

pub(super) struct Worker<R: Record> {
    pub tx: mpsc::Sender<Job<R>>,
    pub rx: mpsc::Receiver<(u64, Reply<R::Ready>)>,
    thread: Option<thread::JoinHandle<()>>,
}
impl<R: Record> Worker<R> {
    pub fn spawn(dir: std::path::PathBuf) -> io::Result<Self> {
        let (tx, jobs) = mpsc::channel();
        let (done, rx) = mpsc::channel();
        let worker = thread::Builder::new()
            .name("roxlap-debris".into())
            .spawn(move || {
                let mut store = HashMap::new();
                for job in jobs {
                    let (key, result) = match job {
                        Job::Store(key, volume) => {
                            let data = Backing::<R>::save(&dir, &volume)
                                .unwrap_or(Backing::Memory(volume));
                            let fallback = matches!(data, Backing::Memory(_));
                            store.insert(key, data);
                            (key, Reply::Stored(fallback))
                        }
                        Job::Load(key) => (
                            key,
                            Reply::Loaded(store[&key].read().and_then(Record::prepare)),
                        ),
                        Job::Inspect(key, send) => {
                            let _ = send.send(store[&key].read());
                            continue;
                        }
                        Job::Stop => break,
                        Job::Forget(key) => {
                            store.remove(&key);
                            continue;
                        }
                    };
                    if done.send((key, result)).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            tx,
            rx,
            thread: Some(worker),
        })
    }
}

// Do not leave named files behind on reset or normal process exit.
impl<R: Record> Drop for Worker<R> {
    fn drop(&mut self) {
        let _ = self.tx.send(Job::Stop);
        if let Some(worker) = self.thread.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_reads_and_duplicate_cells_never_create_partial_bodies() {
        assert_eq!(
            decode(&[0; 16][..], 1).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
        assert!(decode(&[0; 34][..], 2).is_err());
    }
}
