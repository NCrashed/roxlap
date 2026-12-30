//! One compressed record at a time, including when saving a cold world.
use super::{
    FULL, Fill, FluidPage, FluidWorld, Inventory, LEN, Pos, network::Spec, terrain::origin,
};
use bincode::Options;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    fs::File,
    io::{self, BufReader, Read, Write},
    path::Path,
    sync::Arc,
};
use tempfile::{NamedTempFile, TempPath};

const LEGACY: &[u8; 8] = b"RXFLOW\0\x01";
const MAGIC: &[u8; 8] = b"RXFLOW\0\x02";
const NETWORKS: &[u8; 8] = b"RXFLOW\0\x03";
// A free-fall world uses the v3 layout, including an empty route list
// when necessary. Older readers must not resume it under different rules.
const FREE_FALL: &[u8; 8] = b"RXFLOW\0\x04";
// Only automatic networks need the exact surveyed footprint. In v5
// the free-fall setting is stored explicitly alongside the network list.
const GALLERIES: &[u8; 8] = b"RXFLOW\0\x05";
const HEADER: usize = 16 << 20;
const PAGE: usize = 96 << 10;

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid fluid checkpoint")
}

fn write<T: Serialize>(out: &mut impl Write, limit: usize, record: &T) -> io::Result<()> {
    let raw = bincode::options()
        .with_limit(limit as u64)
        .serialize(record)
        .map_err(|_| invalid())?;
    let packed = miniz_oxide::deflate::compress_to_vec_zlib(&raw, 1);
    out.write_all(&(packed.len() as u32).to_le_bytes())?;
    out.write_all(&packed)
}

fn read<T: DeserializeOwned>(input: &mut impl Read, limit: usize) -> io::Result<T> {
    let mut bytes = [0; 4];
    input.read_exact(&mut bytes)?;
    let len = u32::from_le_bytes(bytes) as usize;
    if len > limit * 2 {
        return Err(invalid());
    }
    let mut packed = vec![0; len];
    input.read_exact(&mut packed)?;
    let raw = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&packed, limit)
        .map_err(|_| invalid())?;
    bincode::options()
        .with_limit(limit as u64)
        .reject_trailing_bytes()
        .deserialize(&raw)
        .map_err(|_| invalid())
}

#[derive(Serialize, Deserialize)]
struct Header {
    grid: u64,
    checkpoint: u64,
    terrain: Vec<u8>,
    tick: u64,
    pipes: Vec<Vec<Pos>>,
    live: u64,
    cold: u64,
}

#[derive(Serialize, Deserialize)]
struct Record {
    key: Pos,
    revision: Option<(u64, u64)>,
    open: Vec<u64>,
    gates: Option<Box<[u8]>>,
    cells: Option<Box<[Fill]>>,
    quiet: u8,
}

impl From<&FluidPage> for Record {
    fn from(p: &FluidPage) -> Self {
        Self {
            key: p.key,
            revision: p.revision,
            open: p.open.to_vec(),
            gates: p.gates.clone(),
            cells: p.cells.clone(),
            quiet: p.quiet,
        }
    }
}

fn valid(f: Fill) -> bool {
    u64::from(f.water) + u64::from(f.steam) + u64::from(f.smoke) <= u64::from(FULL)
}

impl Record {
    fn page(self) -> io::Result<FluidPage> {
        origin(self.key)?;
        if self.quiet > 2
            || self
                .gates
                .as_ref()
                .is_some_and(|g| g.len() != LEN || g.iter().any(|&v| v > 15))
        {
            return Err(invalid());
        }
        let page = FluidPage {
            key: self.key,
            revision: self.revision,
            open: self.open.try_into().map_err(|_| invalid())?,
            cells: self.cells,
            heat: None,
            gates: self.gates,
            quiet: self.quiet,
        };
        page.check_contents()?;
        Ok(page)
    }
}

impl FluidPage {
    fn check_contents(&self) -> io::Result<()> {
        if self.gates.as_ref().is_some_and(|flags| {
            flags.iter().enumerate().any(|(i, f)| {
                f & super::displacement::SOLID != 0 && self.open[i / 64] & (1 << (i % 64)) == 0
            })
        }) {
            return Err(invalid());
        }
        if let Some(cells) = &self.cells {
            if cells.len() != LEN {
                return Err(invalid());
            }
            for (i, &f) in cells.iter().enumerate() {
                if !valid(f) || (f != Fill::default() && !self.contains(i)) {
                    return Err(invalid());
                }
            }
        }
        Ok(())
    }
}

// Keep the v1 record layout intact. A v2 record adds a lazily allocated
// field. Reading v1 therefore gives every carrier ambient temperature.
fn write_page(out: &mut impl Write, page: &FluidPage) -> io::Result<()> {
    write(out, PAGE, &(Record::from(page), &page.heat))
}
fn read_page(input: &mut impl Read, thermal: bool) -> io::Result<FluidPage> {
    if !thermal {
        return read::<Record>(input, PAGE)?.page();
    }
    let (record, heat): (Record, Option<Box<[u32]>>) = read(input, PAGE)?;
    let mut page = record.page()?;
    page.heat = heat;
    if !page.valid_heat() {
        return Err(invalid());
    }
    Ok(page)
}

/// Cloned worlds may share an immutable, closed temporary file. The last
/// reference unlinks it. No descriptor or 16³ cell slab stays pinned.
#[derive(Clone)]
pub(super) struct Cold {
    file: Arc<TempPath>,
    inventory: Inventory,
    pub(super) energy: u64,
}

impl Cold {
    fn store(page: &FluidPage, cache: Option<&Path>) -> io::Result<Self> {
        let mut file = match cache {
            Some(dir) => NamedTempFile::new_in(dir)?,
            None => NamedTempFile::new()?,
        };
        write_page(&mut file, page)?;
        file.flush()?;
        Ok(Self {
            file: Arc::new(file.into_temp_path()),
            inventory: page.inventory(),
            energy: page.energy(),
        })
    }
    pub(super) fn read(&self, key: Pos) -> io::Result<FluidPage> {
        let page = read_page(&mut File::open(&*self.file)?, true)?;
        if page.key != key || page.inventory() != self.inventory || page.energy() != self.energy {
            return Err(invalid());
        }
        Ok(page)
    }
}

impl FluidWorld {
    /// Pick a scratch directory on disk for future evictions. By default
    /// the OS temp directory is used. Scratch files are not save games.
    pub fn set_cache_dir(&mut self, dir: impl AsRef<Path>) {
        self.cache = Some(dir.as_ref().into());
    }

    /// Number of disk-resident pages.
    #[must_use]
    pub fn parked_pages(&self) -> usize {
        self.parked.len()
    }

    /// Audit live and frozen contents without reading cold files.
    #[must_use]
    pub fn total_inventory(&self) -> Inventory {
        let mut total = self.inventory();
        for p in self.parked.values() {
            total.water += p.inventory.water;
            total.steam += p.inventory.steam;
            total.smoke += p.inventory.smoke;
        }
        total
    }

    /// Spill the page at **page coordinates**, sealing every incident face.
    ///
    /// # Errors
    /// If scratch storage fails the original page stays in memory.
    pub fn park(&mut self, key: Pos) -> io::Result<bool> {
        let Some(page) = self.pages.get(&key) else {
            return Ok(false);
        };
        let cold = Cold::store(page, self.cache.as_deref())?;
        self.parked.insert(key, cold);
        self.evict(origin(key)?);
        Ok(true)
    }

    /// Resume unchanged terrain at page coordinates. For edited terrain
    /// use [`Self::install`] instead to recheck occupancy before opening.
    ///
    /// # Errors
    /// Returns disk and record errors without discarding the cold page.
    pub fn unpark(&mut self, key: Pos) -> io::Result<bool> {
        let Some(cold) = self.parked.get(&key) else {
            return Ok(false);
        };
        let page = cold.read(key)?;
        self.parked.remove(&key);
        self.pages.insert(key, page);
        self.wake(key);
        Ok(true)
    }

    /// Atomically replace one versioned checkpoint at a tick boundary.
    /// The caller can bundle a small terrain edit log or reference an
    /// external terrain checkpoint by ID. Header including pipes ≤16 MiB.
    ///
    /// # Errors
    /// Reports invalid records, header limits and disk failures.
    pub fn checkpoint(
        &self,
        path: impl AsRef<Path>,
        checkpoint: u64,
        terrain: &[u8],
    ) -> io::Result<()> {
        let path = path.as_ref();
        let mut file = NamedTempFile::new_in(parent(path))?;
        self.write_checkpoint(file.as_file_mut(), checkpoint, terrain)?;
        file.as_file().sync_all()?;
        file.persist(path).map_err(|e| e.error)?;
        Ok(())
    }

    /// Write one complete checkpoint to an application-owned stream. The
    /// caller owns the outer record framing and atomic publication.
    ///
    /// # Errors
    /// Reports invalid records, header limits and I/O errors.
    pub fn write_checkpoint(
        &self,
        file: &mut impl Write,
        checkpoint: u64,
        terrain: &[u8],
    ) -> io::Result<()> {
        self.write_header(file, checkpoint, terrain)?;
        for page in self.pages.values() {
            write_page(file, page)?;
        }
        for (&key, cold) in &self.parked {
            write_page(file, &cold.read(key)?)?;
        }
        Ok(())
    }

    fn checkpoint_version(&self) -> &'static [u8; 8] {
        if self.networks.iter().any(|n| n.spec.floor.is_some()) {
            GALLERIES
        } else if self.free_fall {
            FREE_FALL
        } else if self.networks.is_empty() {
            MAGIC
        } else {
            NETWORKS
        }
    }

    fn write_header(
        &self,
        file: &mut impl Write,
        checkpoint: u64,
        terrain: &[u8],
    ) -> io::Result<()> {
        let version = self.checkpoint_version();
        file.write_all(version)?;
        let header = Header {
            grid: self.grid,
            checkpoint,
            terrain: terrain.to_vec(),
            tick: self.tick,
            pipes: self.pipes.clone(),
            live: self.pages.len() as u64,
            cold: self.parked.len() as u64,
        };
        write(file, HEADER, &header)?;
        if version == GALLERIES {
            let specs: Vec<_> = self.networks.iter().map(|n| &n.spec).collect();
            write(file, HEADER, &(self.free_fall, specs))?;
        } else if version != MAGIC {
            // v3 and v4 used just the three fields of an authored rectangle.
            let rectangles: Vec<_> = self
                .networks
                .iter()
                .map(|n| (n.spec.min, n.spec.max, &n.spec.taps))
                .collect();
            write(file, HEADER, &rectangles)?;
        }
        Ok(())
    }

    /// Rebuild in isolation. Returns the new owner and its terrain attachment.
    /// Temporary files for cold pages are created alongside the checkpoint.
    ///
    /// # Errors
    /// Rejects mismatched grid or checkpoint ID, corrupt records and I/O errors.
    pub fn load(path: impl AsRef<Path>, grid: u64, checkpoint: u64) -> io::Result<(Self, Vec<u8>)> {
        let path = path.as_ref();
        Self::read_checkpoint(
            BufReader::new(File::open(path)?),
            grid,
            checkpoint,
            parent(path),
        )
    }

    /// Read exactly one bounded record, and check for end of input.
    /// Pass a slice or a length-limited reader for an embedded checkpoint.
    /// Cold pages use temporary files in the caller's scratch directory.
    ///
    /// # Errors
    /// Rejects trailing data and the same invalid state as [Self::load].
    pub fn read_checkpoint(
        mut input: impl Read,
        grid: u64,
        checkpoint: u64,
        scratch: impl AsRef<Path>,
    ) -> io::Result<(Self, Vec<u8>)> {
        let (header, version) = Header::read(&mut input, grid, checkpoint)?;
        let mut w = Self::for_grid(grid);
        w.set_cache_dir(scratch.as_ref());
        w.tick = header.tick;
        w.load_routes(&mut input, header.pipes, version)?;
        let thermal = version != *LEGACY;
        w.read_pages(&mut input, header.live, true, thermal)?;
        w.read_pages(&mut input, header.cold, false, thermal)?;
        if input.read(&mut [0])? != 0 {
            return Err(invalid());
        }
        Ok((w, header.terrain))
    }

    fn load_routes(
        &mut self,
        input: &mut impl Read,
        pipes: Vec<Vec<Pos>>,
        version: [u8; 8],
    ) -> io::Result<()> {
        for path in pipes {
            if !self.add_pipe(&path) {
                return Err(invalid());
            }
        }
        for spec in self.read_networks(input, version)? {
            if !self.install_network(spec) {
                return Err(invalid());
            }
        }
        Ok(())
    }

    fn read_networks(&mut self, input: &mut impl Read, version: [u8; 8]) -> io::Result<Vec<Spec>> {
        let specs = if version == *GALLERIES {
            let (free_fall, specs): (bool, Vec<Spec>) = read(input, HEADER)?;
            self.free_fall = free_fall;
            specs
        } else if version == *FREE_FALL || version == *NETWORKS {
            self.free_fall = version == *FREE_FALL;
            let rectangles: Vec<(Pos, Pos, Vec<Pos>)> = read(input, HEADER)?;
            rectangles
                .into_iter()
                .map(|(min, max, taps)| Spec {
                    min,
                    max,
                    taps,
                    floor: None,
                })
                .collect()
        } else {
            return Ok(Vec::new());
        };
        Ok(specs)
    }

    fn read_pages(
        &mut self,
        input: &mut impl Read,
        n: u64,
        live: bool,
        thermal: bool,
    ) -> io::Result<()> {
        for _ in 0..n {
            let page = read_page(input, thermal)?;
            let key = page.key;
            if self.pages.contains_key(&key) || self.parked.contains_key(&key) {
                return Err(invalid());
            }
            if live {
                if page.quiet < 2 {
                    self.awake.insert(key);
                }
                self.pages.insert(key, page);
            } else {
                self.parked
                    .insert(key, Cold::store(&page, self.cache.as_deref())?);
            }
        }
        Ok(())
    }
}

impl Header {
    fn read(input: &mut impl Read, grid: u64, checkpoint: u64) -> io::Result<(Self, [u8; 8])> {
        let mut magic = [0; 8];
        input.read_exact(&mut magic)?;
        if ![*MAGIC, *LEGACY, *NETWORKS, *FREE_FALL, *GALLERIES].contains(&magic) {
            return Err(invalid());
        }
        let header: Header = read(input, HEADER)?;
        if (header.grid, header.checkpoint) != (grid, checkpoint) {
            return Err(invalid());
        }
        Ok((header, magic))
    }
}

fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validate_page_shape_capacity_sleep_and_valve_bits() {
        let mut p = FluidPage::new([0; 3]);
        p.quiet = 2;
        p.open = [u64::MAX; 64];
        p.gates = Some(vec![7; LEN].into_boxed_slice());
        p.put(
            32,
            Fill {
                water: FULL - 5,
                steam: 3,
                smoke: 2,
            },
        );
        let record = || Record::from(&p);
        assert!(record().page().is_ok());
        let mut bad = record();
        bad.quiet = 3;
        assert!(bad.page().is_err());
        let mut bad = record();
        bad.gates.as_mut().unwrap()[0] = 15;
        assert!(bad.page().is_ok());
        let mut bad = record();
        bad.gates.as_mut().unwrap()[0] = 15;
        bad.open[0] = 0;
        assert!(bad.page().is_err());
        let mut bad = record();
        bad.gates.as_mut().unwrap()[32] = 8;
        assert!(bad.page().is_err());
        let mut bad = record();
        bad.gates.as_mut().unwrap()[0] = 16;
        assert!(bad.page().is_err());
        let mut bad = record();
        bad.gates = Some(Box::new([]));
        assert!(bad.page().is_err());
        let mut bad = record();
        bad.cells.as_mut().unwrap()[32].smoke += 1;
        assert!(bad.page().is_err());
        let mut bad = record();
        bad.open[0] = 0;
        assert!(bad.page().is_err());
        let mut bad = record();
        bad.cells = Some(Box::new([]));
        assert!(bad.page().is_err());
    }

    #[test]
    fn replay_rejects_duplicate_pages_and_preserves_sleep() {
        let p = FluidPage {
            quiet: 2,
            ..FluidPage::new([2; 3])
        };
        let mut bytes = Vec::new();
        write(&mut bytes, PAGE, &Record::from(&p)).unwrap();
        let mut w = FluidWorld::default();
        w.read_pages(&mut &bytes[..], 1, true, false).unwrap();
        assert!(w.awake.is_empty());
        assert!(w.read_pages(&mut &bytes[..], 1, false, false).is_err());
        let mut w = FluidWorld::default();
        w.read_pages(&mut &bytes[..], 1, false, false).unwrap();
        assert!(w.read_pages(&mut &bytes[..], 1, true, false).is_err());
        let mut cold = w.parked.remove(&p.key).unwrap();
        assert!(cold.read([3; 3]).is_err());
        cold.inventory.water = 1;
        assert!(cold.read(p.key).is_err());
    }
}

#[cfg(test)]
#[test]
fn bounded_records_reject_oversized_input_and_compress_empty_space() {
    let mut encoded = Vec::new();
    let raw: Vec<u8> = (0..119).collect();
    write(&mut encoded, 128, &raw).unwrap();
    assert_eq!(read::<Vec<u8>>(&mut &encoded[..], 128).unwrap(), raw);
    assert!(write(&mut Vec::new(), 32, &raw).is_err());
    let mut empty = Vec::new();
    write(&mut empty, PAGE, &vec![0u8; 4096]).unwrap();
    assert!(empty.len() < 512);
    assert!(read::<Vec<u8>>(&mut &empty[..], 512).is_err());
    let oversized = ([0xff; 4]).as_slice();
    assert_eq!(
        read::<u32>(&mut &*oversized, 128).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    assert_eq!(parent(Path::new("estuary.rxf")), Path::new("."));
}

#[test]
fn legacy_pages_start_at_ambient_and_malformed_thermal_slabs_are_rejected() {
    let mut w = FluidWorld::default();
    w.set_open([0; 3], true);
    w.add([0; 3], super::Species::Water, 1);
    let p = &w.pages[&[0; 3]];
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(LEGACY).unwrap();
    write(
        &mut file,
        HEADER,
        &Header {
            grid: 0,
            checkpoint: 9,
            terrain: vec![],
            tick: 42,
            pipes: vec![],
            live: 1,
            cold: 0,
        },
    )
    .unwrap();
    write(&mut file, PAGE, &Record::from(p)).unwrap();
    let (old, _) = FluidWorld::load(file.path(), 0, 9).unwrap();
    assert_eq!(old.temperature_c([0; 3]), Some(20.));
    assert_eq!(old.tick_number(), 42);
    for (len, index, heat) in [(1, 0, 0), (LEN, 0, 513), (LEN, 1, 1)] {
        let mut bad = p.clone();
        let mut q = vec![0; len];
        q[index] = heat;
        bad.heat = Some(q.into_boxed_slice());
        let mut bytes = Vec::new();
        write_page(&mut bytes, &bad).unwrap();
        assert!(read_page(&mut &bytes[..], true).is_err());
    }
}

#[test]
fn surveyed_checkpoints_reject_bad_masks_and_keep_the_free_fall_setting() {
    let a = [0; 3];
    let b = [2, 0, 0];
    for enabled in [false, true] {
        let mut w = FluidWorld::default();
        w.set_free_fall(enabled);
        assert!(w.add_pressure_network(a, b, &[a, b]));
        let mut bytes = Vec::new();
        w.write_checkpoint(&mut bytes, 42, &[]).unwrap();
        assert_eq!(&bytes[..8], if enabled { FREE_FALL } else { NETWORKS });
        for (max, mask) in [
            (b, vec![true; 3]),
            (b, vec![true; 2]),
            (b, vec![true; 4]),
            (b, vec![false, true, true]),
            ([-1, 0, 0], vec![]),
            ([2, -1, 0], vec![]),
        ] {
            let valid = mask == [true; 3];
            let spec = &mut w.networks[0].spec;
            spec.max = max;
            spec.floor = Some(mask);
            bytes.clear();
            w.write_checkpoint(&mut bytes, 42, &[]).unwrap();
            assert_eq!(&bytes[..8], GALLERIES);
            let restored =
                FluidWorld::read_checkpoint(bytes.as_slice(), 0, 42, std::env::temp_dir());
            if valid {
                assert_eq!(restored.unwrap().0.free_fall, enabled);
            } else {
                assert_eq!(restored.err().unwrap().kind(), io::ErrorKind::InvalidData);
            }
        }
    }
}
