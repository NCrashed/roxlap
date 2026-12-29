//! Indexed static terrain. The index is followed by all render backdrops,
//! then independent zlib-compressed VXL chunks. Reading a backdrop never
//! walks a fine column. Mutable access promotes a page into the ordinary grid.
use crate::{CHUNK_SIZE_XY, Grid, addr::chunk_index_in_range};
use glam::IVec3;
use miniz_oxide::{deflate::compress_to_vec_zlib, inflate::decompress_to_vec_zlib_with_limit};
use roxlap_formats::vxl::{self, Vxl};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

const MAGIC: &[u8; 8] = b"RXLPAK01";
const MAX_BLOCK: usize = 32 << 20;
const HEADER: u64 = 12;
const RECORD: u64 = 24;
type Entry = ([i32; 3], u32, u32, u32);

fn invalid(message: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// Write a static, compact grid in deterministic coordinate order. The
/// renderer supplies its own encoding of the always-resident levels.
///
/// # Errors
/// Returns an error on I/O failure or an unrepresentable payload.
pub fn write_archive(path: &Path, grid: &Grid, bake: impl Fn(&Vxl) -> Vec<u8>) -> io::Result<()> {
    let mut keys: Vec<_> = grid.chunk_indices().copied().collect();
    keys.sort_unstable_by_key(IVec3::to_array);
    let mut out = BufWriter::new(File::create(path)?);
    let count = u32::try_from(keys.len()).map_err(invalid)?;
    out.seek(SeekFrom::Start(HEADER + u64::from(count) * RECORD))?;
    let mut entries = keys
        .iter()
        .map(|&at| write_preview(&mut out, at, grid.chunk(at).expect("indexed chunk"), &bake))
        .collect::<io::Result<Vec<_>>>()?;
    for (at, entry) in keys.into_iter().zip(&mut entries) {
        let v = grid.chunk(at).expect("indexed chunk");
        entry.3 = write_block(&mut out, &vxl::serialize(v))?;
    }
    write_index(&mut out, count, entries)
}

fn write_preview(
    out: &mut impl Write,
    at: IVec3,
    v: &Vxl,
    bake: &impl Fn(&Vxl) -> Vec<u8>,
) -> io::Result<Entry> {
    if v.vsid != CHUNK_SIZE_XY || !v.vbit.is_empty() || v.mip_count() != 1 {
        return Err(invalid("compact the static grid before baking"));
    }
    let words = u32::try_from(v.data.len() / 4).map_err(invalid)?;
    let preview = write_block(out, &bake(v))?;
    Ok((at.to_array(), words, preview, 0))
}

fn write_index(out: &mut BufWriter<File>, count: u32, entries: Vec<Entry>) -> io::Result<()> {
    out.rewind()?;
    out.write_all(MAGIC)?;
    out.write_all(&count.to_le_bytes())?;
    for entry in entries {
        bincode::serialize_into(&mut *out, &entry).map_err(invalid)?;
    }
    out.flush()
}

fn write_block(out: &mut impl Write, bytes: &[u8]) -> io::Result<u32> {
    let compressed = compress_to_vec_zlib(bytes, 2);
    if bytes.len().max(compressed.len()) > MAX_BLOCK {
        return Err(invalid("oversized terrain block"));
    }
    out.write_all(&compressed)?;
    u32::try_from(compressed.len()).map_err(invalid)
}

#[derive(Clone, Copy, Debug)]
struct Block {
    start: u64,
    len: u32,
}

impl Block {
    fn read(self, file: &Mutex<File>) -> io::Result<Vec<u8>> {
        let mut bytes = vec![0; self.len as usize];
        {
            let mut reader = file.lock().expect("terrain file lock");
            reader.seek(SeekFrom::Start(self.start))?;
            reader.read_exact(&mut bytes)?;
        }
        decompress_to_vec_zlib_with_limit(&bytes, MAX_BLOCK)
            .map_err(|_| invalid("corrupt terrain block"))
    }
}

type Live = Arc<Mutex<HashSet<IVec3>>>;

/// Cloneable read handle. Concurrent queries and worker tasks share one
/// decoded copy until eviction. No GPU resources are held by this handle.
#[derive(Clone, Debug)]
pub struct ArchivedChunk {
    at: IVec3,
    file: Arc<Mutex<File>>,
    preview: Block,
    fine: Block,
    words: u32,
    value: Arc<OnceLock<io::Result<Vxl>>>,
    live: Live,
}

impl ArchivedChunk {
    /// Upper bound for the fine colour payload, excluding column headers.
    #[must_use]
    pub fn detail_words(&self) -> usize {
        (self.words - CHUNK_SIZE_XY * CHUNK_SIZE_XY) as usize
    }

    /// Read just the precomputed render payload.
    ///
    /// # Errors
    /// Reports file or compression errors.
    pub fn backdrop(&self) -> io::Result<Vec<u8>> {
        self.preview.read(&self.file)
    }

    /// Avoid scheduling the same failed disk read on every render frame.
    /// Evicting this page also clears its error.
    #[must_use]
    pub fn failed(&self) -> bool {
        self.value.get().is_some_and(Result::is_err)
    }

    /// Whether the exact geometry can be borrowed without waiting for disk I/O.
    /// Keep a cloned handle alive to prevent eviction during a multi-chunk edit.
    #[must_use]
    pub fn is_loaded(&self) -> bool {
        self.value.get().is_some_and(Result::is_ok)
    }

    /// Stream one exact page for export without pinning it in the gameplay cache.
    ///
    /// # Errors
    /// Reports unreadable blocks, malformed VXL and size mismatches.
    pub fn read_uncached(&self) -> io::Result<Vxl> {
        let v = vxl::parse(&self.fine.read(&self.file)?).map_err(invalid)?;
        if v.vsid != CHUNK_SIZE_XY || v.data.len() != self.words as usize * 4 {
            return Err(invalid("terrain chunk size mismatch"));
        }
        Ok(v)
    }

    /// Read the exact VXL once, sharing it with collision queries.
    ///
    /// # Errors
    /// Reports corrupt or unreadable geometry instead of treating it as air.
    pub fn load(&self) -> io::Result<&Vxl> {
        self.value
            .get_or_init(|| {
                self.live.lock().expect("terrain cache").insert(self.at);
                self.read_uncached()
            })
            .as_ref()
            .map_err(|e| io::Error::new(e.kind(), e.to_string()))
    }

    pub(super) fn exact(&self) -> &Vxl {
        self.load()
            .unwrap_or_else(|e| panic!("terrain chunk {}: {e}", self.at))
    }

    fn into_owned(self) -> Vxl {
        self.exact();
        match Arc::try_unwrap(self.value) {
            Ok(cell) => cell.into_inner().unwrap().unwrap(),
            Err(shared) => shared.get().unwrap().as_ref().unwrap().clone(),
        }
    }
}

#[derive(Default, Debug)]
pub(crate) struct Archive {
    pub(crate) pages: HashMap<IVec3, ArchivedChunk>,
    live: Live,
}

impl Archive {
    // Share immutable file ranges without tying eviction in one scene
    // to the lifetime of a read or a worker in the other.
    pub(crate) fn mirror_page(&mut self, at: IVec3, page: Option<ArchivedChunk>) {
        self.pages.remove(&at);
        self.live.lock().expect("terrain cache").remove(&at);
        if let Some(page) = page {
            self.pages.insert(
                at,
                ArchivedChunk {
                    live: self.live.clone(),
                    value: Arc::default(),
                    ..page
                },
            );
        }
    }
}

fn block_lengths((_, words, preview, fine): Entry) -> io::Result<u64> {
    let columns = (CHUNK_SIZE_XY * CHUNK_SIZE_XY) as usize;
    if !(columns..=MAX_BLOCK / 4).contains(&(words as usize))
        || preview.min(fine) == 0
        || preview.max(fine) as usize > MAX_BLOCK
    {
        return Err(invalid("invalid terrain block size"));
    }
    Ok(u64::from(preview) + u64::from(fine))
}

fn read_header(input: &mut impl Read, size: u64) -> io::Result<(u32, u64)> {
    let mut header = [0; HEADER as usize];
    input.read_exact(&mut header)?;
    let count = u32::from_le_bytes(header[8..].try_into().unwrap());
    let end = HEADER + u64::from(count) * RECORD;
    if &header[..8] != MAGIC || end > size || count > 1 << 20 {
        return Err(invalid("invalid terrain index"));
    }
    Ok((count, end))
}

fn index(file: &File) -> io::Result<Vec<Entry>> {
    let mut input = BufReader::new(file);
    let size = file.metadata()?.len();
    let (count, mut end) = read_header(&mut input, size)?;
    let mut entries = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let entry: Entry = bincode::deserialize_from(&mut input).map_err(invalid)?;
        end += block_lengths(entry)?;
        entries.push(entry);
    }
    if end != size {
        return Err(invalid("terrain archive length mismatch"));
    }
    Ok(entries)
}

impl Grid {
    /// Register immutable chunks with an integer translation before rendering.
    /// This reads only the index. Coordinates must not overlap any existing grid data.
    ///
    /// # Errors
    /// Fails without changing the grid on a bad index, collision or file error.
    pub fn mount_archive(&mut self, path: &Path, shift: IVec3) -> io::Result<()> {
        let file = File::open(path)?;
        let entries = index(&file)?;
        let file = Arc::new(Mutex::new(file));
        let mut preview = HEADER + entries.len() as u64 * RECORD;
        let mut fine = preview + entries.iter().map(|e| u64::from(e.2)).sum::<u64>();
        let mut pages = HashMap::new();
        for (xyz, words, p, f) in entries {
            let at = IVec3::from_array(xyz)
                .checked_add(shift)
                .filter(|&at| chunk_index_in_range(at))
                .ok_or_else(|| invalid("terrain position"))?;
            if self.has_chunk(at) || pages.contains_key(&at) {
                return Err(invalid(format!("overlapping terrain at {at}")));
            }
            pages.insert(
                at,
                ArchivedChunk {
                    at,
                    file: file.clone(),
                    words,
                    preview: Block {
                        start: preview,
                        len: p,
                    },
                    fine: Block {
                        start: fine,
                        len: f,
                    },
                    value: Arc::default(),
                    live: self.archive.live.clone(),
                },
            );
            preview += u64::from(p);
            fine += u64::from(f);
        }
        for at in pages.keys() {
            self.bump_chunk_version(*at);
        }
        self.archive.pages.extend(pages);
        self.note_chunk_set_changed();
        Ok(())
    }

    /// All coordinates, including unloaded immutable chunks.
    pub fn chunk_indices(&self) -> impl Iterator<Item = &IVec3> {
        self.chunks.keys().chain(self.archive.pages.keys())
    }

    /// Membership without disk I/O.
    #[must_use]
    pub fn has_chunk(&self, at: IVec3) -> bool {
        self.chunks.contains_key(&at) || self.archive.pages.contains_key(&at)
    }

    /// Access a disk page without faulting in geometry.
    #[must_use]
    pub fn archived_chunk(&self, at: IVec3) -> Option<&ArchivedChunk> {
        self.archive.pages.get(&at)
    }

    pub(crate) fn archived_vxl(&self, at: IVec3) -> Option<&Vxl> {
        self.archived_chunk(at).map(ArchivedChunk::exact)
    }

    pub(crate) fn promote_chunk(&mut self, at: IVec3) {
        if let Some(page) = self.archive.pages.remove(&at) {
            self.chunks.insert(at, page.into_owned());
            self.archive.live.lock().expect("terrain cache").remove(&at);
        }
    }

    /// Number of disk chunks in the CPU read cache, excluding edited chunks.
    #[must_use]
    pub fn archive_resident(&self) -> usize {
        self.archive.live.lock().expect("terrain cache").len()
    }

    /// Release distant read-only pages. Only loaded pages are visited.
    /// A page still in use by a worker gets another chance next frame.
    pub fn retain_archive(&mut self, keep: impl Fn(IVec3) -> bool) {
        let archive = &mut self.archive;
        archive.live.lock().expect("terrain cache").retain(|at| {
            let Some(page) = archive.pages.get_mut(at) else {
                return false;
            };
            if keep(*at) {
                return true;
            }
            let Some(cell) = Arc::get_mut(&mut page.value) else {
                return true;
            };
            cell.take();
            false
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GridTransform, Scene, VoxColor};
    use std::fs;

    #[test]
    fn block_limits_include_the_endpoints() {
        let max = u32::try_from(MAX_BLOCK).unwrap();
        let cols = CHUNK_SIZE_XY * CHUNK_SIZE_XY;
        let size = |words, preview, fine| block_lengths(([0; 3], words, preview, fine));
        assert_eq!(size(cols, 1, 2).unwrap(), 3);
        assert_eq!(size(max / 4, max, max).unwrap(), u64::from(max) * 2);
        assert!(size(cols - 1, 1, 1).is_err());
        assert!(size(max / 4 + 1, 1, 1).is_err());
        assert!(size(cols, 0, 1).is_err());
        assert!(size(cols, 1, 0).is_err());
        assert!(size(cols, 1, max + 1).is_err());
        assert!(size(cols, max + 1, 1).is_err());
    }

    #[test]
    fn an_empty_archive_mounts() {
        let path = std::env::temp_dir().join(format!("roxlap-empty-{}.rxp", std::process::id()));
        let mut grid = Grid::new(GridTransform::identity());
        write_archive(&path, &grid, |_| vec![1]).unwrap();
        grid.mount_archive(&path, IVec3::ZERO).unwrap();
        assert_eq!(grid.chunk_indices().count(), 0);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn bad_index_is_atomic_and_a_bad_detail_block_does_not_replace_the_preview() {
        let path = std::env::temp_dir().join(format!("roxlap-bad-{}.rxp", std::process::id()));
        let mut g = Grid::new(GridTransform::identity());
        g.set_voxel(IVec3::ZERO, Some(VoxColor(0x8012_3456)));
        assert!(write_archive(&path, &g, |_| vec![7]).is_err());
        g.compact_chunks();
        write_archive(&path, &g, |_| vec![7]).unwrap();
        let mut data = fs::read(&path).unwrap();
        let mut grid = Grid::new(GridTransform::identity());
        for len in [0, 11, 12, 35, data.len() - 1] {
            fs::write(&path, &data[..len]).unwrap();
            assert!(grid.mount_archive(&path, IVec3::ZERO).is_err());
            assert_eq!(grid.chunk_count(), 0);
        }
        *data.last_mut().unwrap() ^= 1;
        fs::write(&path, &data).unwrap();
        grid.mount_archive(&path, IVec3::ZERO).unwrap();
        assert!(grid.mount_archive(&path, IVec3::ZERO).is_err());
        let page = grid.archived_chunk(IVec3::ZERO).unwrap();
        assert!(!page.failed());
        assert!(page.load().is_err());
        assert!(page.failed());
        assert_eq!(page.backdrop().unwrap(), [7]);
        grid.retain_archive(|_| false);
        assert!(!grid.archived_chunk(IVec3::ZERO).unwrap().failed());
        drop(grid);
        fs::remove_file(path).unwrap();
    }

    /// Terrain on disk holds up live voxels, and the fog twin makes room
    /// for it without reading it.
    #[test]
    fn islands_and_fog_see_archived_terrain() {
        let path = std::env::temp_dir().join(format!("roxlap-support-{}.rxp", std::process::id()));
        let stone = Some(VoxColor(0x8012_3456));
        let mut source = Grid::new(GridTransform::identity());
        source.set_rect(IVec3::new(128, 5, 100), IVec3::new(130, 7, 255), stone);
        source.compact_chunks();
        write_archive(&path, &source, |_| vec![1]).unwrap();
        let mut grid = Grid::new(GridTransform::identity());
        for far in [IVec3::X << 24, IVec3::Z * i32::MAX] {
            assert!(grid.mount_archive(&path, far).is_err(), "shift {far}");
        }
        grid.mount_archive(&path, IVec3::ZERO).unwrap();
        let (lo, hi) = (IVec3::new(120, 5, 100), IVec3::new(127, 7, 102));
        grid.set_rect(lo, hi, stone);
        grid.retain_archive(|_| false);
        assert_eq!(
            crate::fow::grid_chunk_bbox(&grid),
            Some(([0; 3], [2, 1, 1]))
        );
        assert!(crate::fow::chunk_sig(&grid, IVec3::X).1);
        assert_eq!(grid.archive_resident(), 0);
        assert!(crate::detect_islands(&grid, lo, lo, 4096).is_empty());
        drop(grid);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn cpu_march_sees_archived_stone_alongside_live_edits() {
        let path = std::env::temp_dir().join(format!("roxlap-roof-{}.rxp", std::process::id()));
        let mut source = Grid::new(GridTransform::identity());
        let stone = Some(VoxColor(0x8012_3456));
        source.set_voxel(IVec3::new(1, 2, 7), stone);
        source.compact_chunks();
        write_archive(&path, &source, |_| vec![1]).unwrap();
        let mut grid = Grid::new(GridTransform::identity());
        let roof = IVec3::new(4, 0, -1);
        grid.mount_archive(&path, roof).unwrap();
        grid.set_voxel(IVec3::new(1, 2, 7), stone);
        let occupied = |g: &Grid, at: IVec3| {
            g.dda_brick_cache
                .current(at, 0, g.chunk_version(at))
                .map(|map| map.empty_box(IVec3::new(1, 2, 7)).is_none())
        };
        assert_eq!(grid.ensure_dda_bricks(1), 0);
        assert_eq!(occupied(&grid, IVec3::ZERO), Some(true));
        assert_eq!(occupied(&grid, roof), Some(true));
        grid.retain_archive(|_| false);
        grid.set_voxel(IVec3::new(1, 2, 7), None);
        grid.ensure_dda_bricks(0);
        assert_eq!(occupied(&grid, roof), Some(true));
        assert!(grid.archived_chunk(roof).is_some());
        drop(grid);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn cold_chunks_have_bounds_and_exact_collisions_and_only_edits_stick() {
        let path = std::env::temp_dir().join(format!("roxlap-chunks-{}.rxp", std::process::id()));
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let g = scene.grid_mut(id).unwrap();
        let color = VoxColor(0x8012_3456);
        for x in [-1, 0, 5] {
            g.set_voxel(IVec3::new(x * 128, 0, 7), Some(color));
        }
        g.compact_chunks();
        write_archive(&path, g, |_| vec![1, 9]).unwrap();
        let mut grid = Grid::new(GridTransform::identity());
        grid.mount_archive(&path, IVec3::X).unwrap();
        assert_eq!(grid.chunk_count(), 3);
        assert!(grid.bounding_radius() > 350.);
        let first = IVec3::ZERO;
        assert_eq!(
            grid.archived_chunk(first).unwrap().backdrop().unwrap(),
            [1, 9]
        );
        assert_eq!(grid.archive_resident(), 0);
        let hit = IVec3::Z * 7;
        assert!(grid.voxel_solid(hit));
        assert_eq!(grid.voxel_color(hit), Some(color));
        assert_eq!(grid.archive_resident(), 1);
        let page = grid.archived_chunk(IVec3::X).unwrap().clone();
        std::thread::spawn(move || {
            page.load().unwrap();
        })
        .join()
        .unwrap();
        assert_eq!(grid.archive_resident(), 2);
        grid.retain_archive(|idx| idx == first);
        assert_eq!(grid.archive_resident(), 1);
        grid.retain_archive(|_| false);
        assert_eq!(grid.archive_resident(), 0);
        grid.set_voxel(hit, None);
        grid.retain_archive(|_| false);
        assert!(!grid.voxel_solid(hit));
        assert_eq!(grid.chunks.len(), 1);
        assert_eq!(grid.chunk_count(), 3);
        assert!(grid.archived_chunk(first).is_none());
        assert!(grid.voxel_solid(hit + IVec3::X * 128));
        let relight = hit + IVec3::X * 128;
        grid.bake_bbox(relight, relight, crate::BakeMode::Directional);
        assert!(grid.archived_chunk(IVec3::X).is_none());
        assert_eq!(grid.chunks.len(), 2);
        grid.bake(crate::BakeMode::Directional);
        assert_eq!(grid.chunks.len(), 3);
        drop(grid);
        fs::remove_file(path).unwrap();
    }
}
