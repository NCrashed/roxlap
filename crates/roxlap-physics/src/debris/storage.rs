//! Only the worker touches files or rebuilds voxel pages. One private file
//! per cold body, closed between jobs. Keep it until the host accepts a read.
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

pub(super) enum Job {
    Store(u64, VoxelVolume),
    Load(u64, DVec3, f64),
    Forget(u64),
    Stop,
}
pub(super) enum Reply {
    Stored(bool),
    Loaded(io::Result<(VoxelVolume, VoxelShape)>),
}

enum Backing {
    File(TempPath, usize),
    // A full or unwritable temp directory must never destroy the only copy.
    Memory(VoxelVolume),
}

fn save(dir: &std::path::Path, volume: &VoxelVolume) -> io::Result<Backing> {
    let mut file = NamedTempFile::new_in(dir)?;
    {
        let mut out = BufWriter::new(&mut file);
        for (p, color) in volume.cells() {
            for n in p.to_array() {
                out.write_all(&n.to_le_bytes())?;
            }
            out.write_all(&color.0.to_le_bytes())?;
            out.write_all(&[volume.material(p).unwrap()])?;
        }
        out.flush()?;
    }
    Ok(Backing::File(file.into_temp_path(), volume.cells().len()))
}

fn decode(mut input: impl Read, count: usize) -> io::Result<VoxelVolume> {
    let mut volume = VoxelVolume::default();
    for _ in 0..count {
        let mut buf = [0; 17];
        input.read_exact(&mut buf)?;
        let p = IVec3::from_array(
            [0, 4, 8].map(|i| i32::from_le_bytes(buf[i..i + 4].try_into().unwrap())),
        );
        let color = VoxColor(u32::from_le_bytes(buf[12..16].try_into().unwrap()));
        volume.set_voxel(p, Some(color));
        volume.set_material(p, buf[16]);
    }
    if volume.cells().len() != count {
        return Err(io::Error::other("invalid debris cell coordinates"));
    }
    Ok(volume)
}

impl Backing {
    fn load(&self, pivot: DVec3, scale: f64) -> io::Result<(VoxelVolume, VoxelShape)> {
        let volume = match self {
            Self::Memory(v) => v.clone(),
            Self::File(path, count) => decode(BufReader::new(File::open(path)?), *count)?,
        };
        let shape = volume
            .bake(pivot, scale)?
            .ok_or_else(|| io::Error::other("empty debris"))?;
        Ok((volume, shape))
    }
}

pub(super) struct Worker {
    pub tx: mpsc::Sender<Job>,
    pub rx: mpsc::Receiver<(u64, Reply)>,
    thread: Option<thread::JoinHandle<()>>,
}
impl Worker {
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
                            let data = save(&dir, &volume).unwrap_or(Backing::Memory(volume));
                            let fallback = matches!(data, Backing::Memory(_));
                            store.insert(key, data);
                            (key, Reply::Stored(fallback))
                        }
                        Job::Load(key, pivot, scale) => {
                            (key, Reply::Loaded(store[&key].load(pivot, scale)))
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
impl Drop for Worker {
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
