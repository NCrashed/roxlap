//! A device without a window, for tests and offline tools.

use crate::{GpuInitError, GpuRendererSettings, device};

/// Bare wgpu device + queue with no surface. Suitable for
/// `wgpu::ComputePass` work that doesn't present.
pub struct HeadlessGpu {
    /// The wgpu device — create buffers/pipelines against this exactly
    /// as with the windowed renderer's device.
    pub device: wgpu::Device,
    /// The device's submission queue for uploads + compute dispatches.
    pub queue: wgpu::Queue,
    /// Human-readable adapter description
    /// (`"name (backend, device_type)"`) for logs and test skips.
    pub adapter_info: String,
}

impl HeadlessGpu {
    /// # Errors
    /// Returns [`GpuInitError::NoAdapter`] if no compatible adapter
    /// is present (no Vulkan/Metal/DX12 driver),
    /// [`GpuInitError::RequestDevice`] if device creation fails, or
    /// [`GpuInitError::Startup`] if the initial transfer fails.
    pub async fn new(settings: GpuRendererSettings) -> Result<Self, GpuInitError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let (adapter, device, queue) = device::open(&instance, None, settings, |_| {}).await?;
        let adapter_info = device::describe(&adapter.get_info());
        Ok(Self {
            device,
            queue,
            adapter_info,
        })
    }

    /// Synchronous wrapper for tests / hosts without an async runtime.
    ///
    /// # Errors
    /// See [`Self::new`].
    pub fn new_blocking(settings: GpuRendererSettings) -> Result<Self, GpuInitError> {
        pollster::block_on(Self::new(settings))
    }
}
