//! A device request alone can succeed on an already wedged GPU.

use std::sync::mpsc;
use std::time::{Duration, Instant};

#[cfg(test)]
mod tests;

use super::{
    GpuInitError, GpuRendererSettings, PowerPreference, describe, request_adapter, request_device,
};
use crate::GpuInitStage;

type Ready = (wgpu::Adapter, wgpu::Device, wgpu::Queue);

pub(crate) async fn open(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'static>>,
    settings: GpuRendererSettings,
    mut report: impl FnMut(GpuInitStage),
) -> Result<Ready, GpuInitError> {
    let adapter = request_adapter(instance, surface, settings).await?;
    let info = adapter.get_info();
    let failure = match try_open(instance, adapter, &mut report).await {
        Ok(ready) => return Ok(ready),
        Err(e) if matches!(settings.power_preference, PowerPreference::High) => e,
        Err(e) => return Err(e),
    };

    // Keep the original API mask and surface requirements. On a single-GPU
    // machine LowPower can return the very same adapter or a CPU driver.
    let low = GpuRendererSettings {
        power_preference: PowerPreference::Low,
        ..settings
    };
    let backup = request_adapter(instance, surface, low)
        .await
        .ok()
        .filter(|a| is_backup(info.device_type, a.get_info().device_type));
    let Some(backup) = backup else {
        return Err(failure);
    };
    log::warn!("{failure}, trying {}", backup.get_info().name);
    try_open(instance, backup, &mut report).await
}

fn is_backup(failed: wgpu::DeviceType, candidate: wgpu::DeviceType) -> bool {
    failed == wgpu::DeviceType::DiscreteGpu && candidate == wgpu::DeviceType::IntegratedGpu
}

fn request_timeout(backend: wgpu::Backend, kind: wgpu::DeviceType) -> Option<Duration> {
    (backend == wgpu::Backend::Vulkan && kind == wgpu::DeviceType::DiscreteGpu)
        .then_some(Duration::from_secs(3))
}

async fn try_open(
    instance: &wgpu::Instance,
    adapter: wgpu::Adapter,
    report: &mut impl FnMut(GpuInitStage),
) -> Result<Ready, GpuInitError> {
    let info = adapter.get_info();
    let name = describe(&info);
    report(GpuInitStage::Device(name.clone()));
    let failed = |reason| GpuInitError::Startup {
        adapter: name.clone(),
        reason,
    };
    let (device, queue) = if let Some(limit) = request_timeout(info.backend, info.device_type) {
        let candidate = adapter.clone();
        bounded_request(limit, move || {
            pollster::block_on(request_device(&candidate))
        })
        .map_err(failed)??
    } else {
        request_device(&adapter).await?
    };
    probe(instance, &device, &queue).map_err(failed)?;
    Ok((adapter, device, queue))
}

/// Vulkan can spend a full kernel timeout inside request_device even though
/// the wgpu API is async. The worker never owns the surface. If the receiver
/// has moved on, the worker also drops the late device and queue.
fn bounded_request<T: Send + 'static>(
    timeout: Duration,
    request: impl FnOnce() -> T + Send + 'static,
) -> Result<T, String> {
    let (send, receive) = mpsc::sync_channel(0);
    std::thread::Builder::new()
        .name("roxlap-gpu-open".into())
        .spawn(move || {
            let _ = send.send(request());
        })
        .map_err(|error| error.to_string())?;
    receive.recv_timeout(timeout).map_err(|error| match error {
        mpsc::RecvTimeoutError::Timeout => format!("device request timeout after {timeout:?}"),
        mpsc::RecvTimeoutError::Disconnected => "device request worker stopped".into(),
    })
}

/// Force a real transfer before surface configuration or mapped scene uploads.
/// An empty submission can complete without ever touching the hardware.
fn probe(
    instance: &wgpu::Instance,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<(), String> {
    use wgpu::ErrorFilter::{Internal, OutOfMemory, Validation};
    let (send, events) = mpsc::channel();
    let lost = send.clone();
    device.set_device_lost_callback(move |reason, message| {
        let _ = lost.send(Err(format!("device lost ({reason:?}) {message}")));
    });
    let oom = device.push_error_scope(OutOfMemory);
    let internal = device.push_error_scope(Internal);
    let validation = device.push_error_scope(Validation);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("roxlap-gpu startup probe"),
        size: 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, b"ROXL");
    queue.submit([]);
    buffer.map_async(wgpu::MapMode::Read, .., move |result| {
        let _ = send.send(result.map_err(|e| e.to_string()));
    });
    for scope in [validation, internal, oom] {
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(error.to_string());
        }
    }

    wait_for_probe(Duration::from_secs(2), |wait| {
        // This instance is private to the renderer. Unlike Device::poll(Wait),
        // polling it lets wgpu deliver device loss without a fatal wait error.
        instance.poll_all(wait);
        events.try_recv().ok()
    })?;
    let bytes = buffer.get_mapped_range(..).map_err(|e| e.to_string())?;
    if &*bytes != b"ROXL" {
        return Err("GPU readback mismatch".into());
    }
    Ok(())
}

fn wait_for_probe(
    timeout: Duration,
    mut poll: impl FnMut(bool) -> Option<Result<(), String>>,
) -> Result<(), String> {
    let start = Instant::now();
    loop {
        if let Some(result) = poll(false) {
            return result;
        }
        let pause = timeout
            .saturating_sub(start.elapsed())
            .min(Duration::from_millis(1));
        if pause.is_zero() {
            return Err("GPU queue timeout".into());
        }
        std::thread::sleep(pause);
    }
}
