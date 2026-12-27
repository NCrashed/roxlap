//! One chunk as storage buffers, with a debug shader that reads single
//! voxels back. It checks that an upload survives the round trip.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::bindings::{
    bgl_storage_entries, bgl_storage_entry, bgl_uniform_entry, bind_group, bind_group_layout,
    buffer, compute_pipeline, dispatch_pixels, read_words, shader, uniform_buffer,
};
#[cfg(doc)]
use crate::decompress::MipUpload;
use crate::decompress::{CHUNK_Z, ChunkUpload};

/// Uniform handed to `debug_read.wgsl` — the voxel coordinate to
/// probe plus the chunk extents the shader needs to index occupancy.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ProbeUniform {
    coord: [u32; 3],
    vsid: u32,
    chunk_z: u32,
    _pad: [u32; 3],
}

/// GPU-side storage for one decompressed chunk. Owns its buffers;
/// dropping releases them.
pub struct GpuChunkResident {
    /// XY extent of the chunk in voxels (typically 128). Copied from
    /// [`ChunkUpload::vsid`]; the probe shader needs it to index columns.
    pub vsid: u32,
    /// Storage buffer holding [`MipUpload::occupancy`]: 1 bit per
    /// voxel, `bit(x, y, z) = (word[i >> 5] >> (i & 31)) & 1` with
    /// `i = x + y*vsid + z*vsid*vsid`.
    pub occupancy: wgpu::Buffer,
    /// Storage buffer holding [`MipUpload::color_offsets`]:
    /// `vsid² + 1` u32s; column `(x, y)`'s colours span
    /// `colors[offsets[x + y*vsid] .. offsets[x + y*vsid + 1]]`.
    pub color_offsets: wgpu::Buffer,
    /// Storage buffer holding [`MipUpload::colors`]: one packed u32
    /// per solid voxel in ascending-z column order — voxlap wire format
    /// (blue in bits 0-7, green 8-15, red 16-23, brightness 24-31 with
    /// `0x80` = neutral).
    pub colors: wgpu::Buffer,
    /// Size of [`Self::occupancy`] in bytes (word count × 4), for
    /// memory accounting.
    pub occupancy_bytes: u64,
    /// Size of [`Self::color_offsets`] in bytes.
    pub color_offsets_bytes: u64,
    /// Size of [`Self::colors`] in bytes.
    pub colors_bytes: u64,

    probe_uniform: wgpu::Buffer,
    probe_output: wgpu::Buffer,
    probe_bg: wgpu::BindGroup,
    probe_pipeline: wgpu::ComputePipeline,
}

impl GpuChunkResident {
    /// Upload `chunk` to `device`.
    pub fn upload(device: &wgpu::Device, chunk: &ChunkUpload) -> Self {
        let storage = |label, words: &[u32]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(words),
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let mip = &chunk.mips[0];
        let occupancy = storage("roxlap-gpu chunk.occupancy", &mip.occupancy);
        let color_offsets = storage("roxlap-gpu chunk.color_offsets", &mip.color_offsets);
        let colors = storage("roxlap-gpu chunk.colors", &mip.colors);

        let probe_uniform = uniform_buffer::<ProbeUniform>(device, "roxlap-gpu chunk.probe");
        let probe_output = buffer(
            device,
            "roxlap-gpu chunk.probe_output",
            4,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let mut entries = vec![bgl_uniform_entry(0), bgl_storage_entry(4, false)];
        entries.extend(bgl_storage_entries(1..=3));
        let bgl = bind_group_layout(device, "roxlap-gpu chunk.probe", &entries);
        let module = shader(
            device,
            "debug_read.wgsl",
            include_str!("../shaders/debug_read.wgsl"),
        );
        let probe_bg = bind_group(
            device,
            "roxlap-gpu chunk.probe",
            &bgl,
            &[
                (0, (&probe_uniform).into()),
                (1, (&occupancy).into()),
                (2, (&color_offsets).into()),
                (3, (&colors).into()),
                (4, (&probe_output).into()),
            ],
        );
        Self {
            vsid: chunk.vsid,
            occupancy_bytes: size_of_val(mip.occupancy.as_slice()) as u64,
            color_offsets_bytes: size_of_val(mip.color_offsets.as_slice()) as u64,
            colors_bytes: size_of_val(mip.colors.as_slice()) as u64,
            occupancy,
            color_offsets,
            colors,
            probe_uniform,
            probe_output,
            probe_bg,
            probe_pipeline: compute_pipeline(
                device,
                "roxlap-gpu chunk.probe",
                &bgl,
                &module,
                "debug_read",
            ),
        }
    }

    /// Total resident bytes (occupancy + offsets + colours) — for
    /// the upload-time benchmark.
    pub fn resident_bytes(&self) -> u64 {
        self.occupancy_bytes + self.color_offsets_bytes + self.colors_bytes
    }

    /// Round-trip read of a single voxel via the debug shader.
    /// Returns `Some(rgb)` for a solid voxel (textured or bedrock),
    /// `None` for empty / out-of-bounds.
    ///
    /// Blocks until the GPU finishes. For tests, not for the browser.
    ///
    /// # Panics
    /// If the device is lost.
    pub fn read_voxel_blocking(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        x: u32,
        y: u32,
        z: u32,
    ) -> Option<u32> {
        let uniform = ProbeUniform {
            coord: [x, y, z],
            vsid: self.vsid,
            chunk_z: CHUNK_Z,
            _pad: [0; 3],
        };
        queue.write_buffer(&self.probe_uniform, 0, bytemuck::bytes_of(&uniform));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        dispatch_pixels(
            &mut encoder,
            "roxlap-gpu chunk.probe",
            &self.probe_pipeline,
            &self.probe_bg,
            (1, 1),
        );
        queue.submit([encoder.finish()]);
        let value = read_words(device, queue, &self.probe_output, 0, 1).expect("device lost")[0];
        if value == 0 { None } else { Some(value) }
    }
}
