//! Adapter, device and swapchain choices shared by the window and
//! headless renderers.

use crate::{GpuInitError, GpuRendererSettings, PowerPreference};

#[cfg(not(target_arch = "wasm32"))]
mod startup;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use startup::open;

/// Storage buffers per shader stage needed for GPU sprite shadows: the
/// sprite pass binds its own 14 plus the 9 terrain buffers a shadow ray
/// marches. Devices granting fewer draw sprites without shadows.
pub(crate) const SPRITE_SHADOW_MIN_STORAGE_BUFFERS: u32 = 23;

/// Pick an adapter at the requested power preference. The browser path
/// passes no surface, so that probing doesn't bind the canvas (see
/// [`crate::GpuRenderer`]); WebGPU has one surface-independent adapter.
///
/// `Low` also matters on broken hybrid-GPU driver stacks: rendering on
/// the GPU that owns the display avoids the cross-GPU present.
pub(crate) async fn request_adapter(
    instance: &wgpu::Instance,
    compatible_surface: Option<&wgpu::Surface<'static>>,
    settings: GpuRendererSettings,
) -> Result<wgpu::Adapter, GpuInitError> {
    let power_preference = match settings.power_preference {
        PowerPreference::Low => wgpu::PowerPreference::LowPower,
        PowerPreference::High => wgpu::PowerPreference::HighPerformance,
    };
    instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference,
            compatible_surface,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
        .map_err(|_| GpuInitError::NoAdapter)
}

pub(crate) async fn request_device(
    adapter: &wgpu::Adapter,
) -> Result<(wgpu::Device, wgpu::Queue), GpuInitError> {
    Ok(adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("roxlap-gpu device"),
            required_features: wgpu::Features::empty(),
            required_limits: required_limits(&adapter.limits()),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
        })
        .await?)
}

/// `"name (backend, device type)"`, for logs and title bars.
pub(crate) fn describe(info: &wgpu::AdapterInfo) -> String {
    format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type)
}

/// A whole grid is a few storage buffers of hundreds of MiB, well past
/// wgpu's default 128 MiB binding limit, so take what the adapter offers.
/// The scene pass needs 16 storage buffers per stage; ask for the sprite
/// shadow count where it is available.
fn required_limits(adapter: &wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits {
        max_storage_buffer_binding_size: adapter.max_storage_buffer_binding_size,
        max_buffer_size: adapter.max_buffer_size,
        max_storage_buffers_per_shader_stage: adapter
            .max_storage_buffers_per_shader_stage
            .min(SPRITE_SHADOW_MIN_STORAGE_BUFFERS),
        ..wgpu::Limits::default()
    }
}

/// Prefer 8-bit, non-sRGB formats. Voxel colours are already
/// sRGB-encoded, so an sRGB swapchain would apply the curve twice. Some
/// adapters list a 16-bit format first, which needs a device feature
/// that isn't requested here.
pub(crate) fn surface_format(formats: &[wgpu::TextureFormat]) -> wgpu::TextureFormat {
    use wgpu::TextureFormat::{Bgra8Unorm, Rgba8Unorm};
    let find = |ok: fn(&wgpu::TextureFormat) -> bool| formats.iter().copied().find(ok);
    find(|f| matches!(f, Bgra8Unorm | Rgba8Unorm))
        .or_else(|| find(|f| !f.is_srgb()))
        .unwrap_or(formats[0])
}

/// Mailbox, then Immediate. Fifo is the one mode every surface offers.
pub(crate) fn present_mode(modes: &[wgpu::PresentMode], uncapped: bool) -> wgpu::PresentMode {
    [wgpu::PresentMode::Mailbox, wgpu::PresentMode::Immediate]
        .into_iter()
        .find(|m| uncapped && modes.contains(m))
        .unwrap_or(wgpu::PresentMode::Fifo)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_swapchain_format_never_reapplies_gamma_when_avoidable() {
        use wgpu::TextureFormat as F;
        let wide = F::Rgba16Unorm;
        assert_eq!(
            surface_format(&[wide, F::Bgra8UnormSrgb, F::Bgra8Unorm]),
            F::Bgra8Unorm
        );
        assert_eq!(surface_format(&[F::Bgra8UnormSrgb, wide]), wide);
        assert_eq!(surface_format(&[F::Bgra8UnormSrgb]), F::Bgra8UnormSrgb);
    }

    #[test]
    fn uncapped_presentation_falls_back_to_fifo() {
        use wgpu::PresentMode as P;
        let all = [P::Fifo, P::Immediate, P::Mailbox];
        assert_eq!(present_mode(&all, true), P::Mailbox);
        assert_eq!(present_mode(&all[..2], true), P::Immediate);
        assert_eq!(present_mode(&all[..1], true), P::Fifo);
        assert_eq!(present_mode(&all, false), P::Fifo);
    }
}
