//! The device, small chunks, cameras and pixel helpers of the tests.

use std::sync::{Mutex, MutexGuard, PoisonError};

use roxlap_formats::vxl::Vxl;
use roxlap_gpu::{
    Camera, GpuInitError, GpuRendererSettings, GpuSceneResident, GridUpload, HeadlessGpu,
    HeadlessSceneRenderer, SceneUpload, decompress_chunk,
};

/// Frame size of [`new_renderer`].
pub const W: u32 = 64;
pub const H: u32 = 64;
/// Index of its centre pixel.
pub const CENTRE: usize = (H / 2 * W + W / 2) as usize;

/// The usual colour of the chunks below: `0x80ff_8000` (brightness 1).
const ORANGE: [u8; 4] = [0x00, 0x80, 0xff, 0x80];

/// One device at a time. `None` skips the test: there is no adapter.
pub fn try_init() -> Option<(HeadlessGpu, MutexGuard<'static, ()>)> {
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
    let guard = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    match HeadlessGpu::new_blocking(GpuRendererSettings::default()) {
        Ok(gpu) => Some((gpu, guard)),
        Err(GpuInitError::NoAdapter) => {
            eprintln!("[skip] no GPU adapter reachable");
            None
        }
        Err(e) => {
            eprintln!("[skip] GPU init failed ({e})");
            None
        }
    }
}

/// A grid with nothing but `chunk`, at chunk `[0, 0, 0]`.
pub fn one_chunk(chunk: &Vxl) -> GridUpload {
    grid_with(chunk, [0; 3], [1; 3])
}

/// A grid of `dims` chunks from `[0, 0, 0]` on, empty except for `chunk` at
/// `at`.
pub fn grid_with(chunk: &Vxl, at: [i32; 3], dims: [u32; 3]) -> GridUpload {
    GridUpload {
        vsid: chunk.vsid,
        origin_chunk: [0; 3],
        chunks_dims: dims,
        pool_dims: dims,
        chunks: vec![(at, decompress_chunk(chunk))],
    }
}

pub fn upload(gpu: &HeadlessGpu, grids: Vec<GridUpload>) -> GpuSceneResident {
    GpuSceneResident::upload(&gpu.device, &SceneUpload { grids })
}

pub fn new_renderer(gpu: &HeadlessGpu) -> HeadlessSceneRenderer {
    HeadlessSceneRenderer::new(&gpu.device, &gpu.queue, W, H)
}

/// A frame of an untransformed one-grid scene, always at mip 0.
pub fn draw(
    gpu: &HeadlessGpu,
    renderer: &HeadlessSceneRenderer,
    scene: &GpuSceneResident,
    cam: &Camera,
) -> Vec<u32> {
    let (device, queue) = (&gpu.device, &gpu.queue);
    renderer.render(device, queue, scene, &[*cam], cam.fov_y_rad, 64, 0.0)
}

/// A camera facing `+z`, with world `+y` at the bottom of the frame.
pub fn looking_down(position: [f32; 3], fov_y_rad: f32) -> Camera {
    Camera {
        position,
        right: [1.0, 0.0, 0.0],
        down: [0.0, 1.0, 0.0],
        forward: [0.0, 0.0, 1.0],
        fov_y_rad,
    }
}

/// A level camera facing `+y`.
pub fn looking_along_y(position: [f32; 3], fov_y_rad: f32) -> Camera {
    Camera {
        position,
        right: [1.0, 0.0, 0.0],
        down: [0.0, 0.0, 1.0],
        forward: [0.0, 1.0, 0.0],
        fov_y_rad,
    }
}

/// A `vsid × vsid` chunk with one coloured run per column: `run(x)` gives its
/// first and last z, `bgra(z)` the colours. Below it is voxlap's bedrock,
/// solid down to z = 255 without a colour of its own.
fn chunk(vsid: u32, run: impl Fn(u32) -> (u8, u8), bgra: impl Fn(u8) -> [u8; 4]) -> Vxl {
    let mut data = Vec::new();
    let mut column_offset = Vec::new();
    let offset = |data: &Vec<u8>| u32::try_from(data.len()).expect("offset fits");
    for _y in 0..vsid {
        for x in 0..vsid {
            column_offset.push(offset(&data));
            let (top, bot) = run(x);
            data.extend([0, top, bot, 0]);
            data.extend((top..=bot).flat_map(&bgra));
        }
    }
    column_offset.push(offset(&data));
    Vxl {
        vsid,
        ipo: [0.0; 3],
        ist: [1.0, 0.0, 0.0],
        ihe: [0.0, 0.0, 1.0],
        ifo: [0.0, 1.0, 0.0],
        mip_base_offsets: Box::new([0, column_offset.len()]),
        data: data.into_boxed_slice(),
        column_offset: column_offset.into_boxed_slice(),
        vbit: Box::new([]),
        vbiti: 0,
    }
}

/// An orange floor at z = 100.
pub fn floor_chunk(vsid: u32) -> Vxl {
    block_chunk(vsid, 100, 100)
}

/// Orange in every column, for z in `top..=bot`.
pub fn block_chunk(vsid: u32, top: u8, bot: u8) -> Vxl {
    block_chunk_bgra(vsid, top, bot, ORANGE)
}

/// [`block_chunk`] in another colour.
pub fn block_chunk_bgra(vsid: u32, top: u8, bot: u8, bgra: [u8; 4]) -> Vxl {
    chunk(vsid, |_| (top, bot), |_| bgra)
}

/// [`block_chunk`] in red, with each voxel's z as its blue byte. A pixel then
/// tells which layer it shows.
pub fn graded_block_chunk(vsid: u32, top: u8, bot: u8) -> Vxl {
    chunk(vsid, |_| (top, bot), |z| [z, 0x00, 0xff, 0x80])
}

/// [`floor_chunk`] with a wall on it for x in `wx0..wx1`, up to z = `wtop`.
pub fn floor_with_wall_chunk(vsid: u32, wx0: u32, wx1: u32, wtop: u8) -> Vxl {
    let top = |x| if (wx0..wx1).contains(&x) { wtop } else { 100 };
    chunk(vsid, |x| (top(x), 100), |_| ORANGE)
}

/// Orange at about full brightness, not the bluish sky.
pub fn is_block_color(p: u32) -> bool {
    let (r, g, b) = rgb(p);
    r > 180 && (80..=175).contains(&g) && b < 70
}

/// Channels of a read-back `0xAABBGGRR` pixel.
pub fn rgb(p: u32) -> (u32, u32, u32) {
    (p & 0xff, (p >> 8) & 0xff, blue(p))
}

pub fn blue(p: u32) -> u32 {
    (p >> 16) & 0xff
}

pub fn lum(p: u32) -> u32 {
    let (r, g, b) = rgb(p);
    r + g + b
}
