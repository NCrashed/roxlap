use super::*;

#[test]
fn only_a_different_hardware_class_can_take_over() {
    use wgpu::DeviceType::{Cpu, DiscreteGpu, IntegratedGpu};
    assert!(is_backup(DiscreteGpu, IntegratedGpu));
    assert!(!is_backup(DiscreteGpu, DiscreteGpu));
    assert!(!is_backup(DiscreteGpu, Cpu));
    assert!(!is_backup(IntegratedGpu, IntegratedGpu));
    assert!(!is_backup(Cpu, IntegratedGpu));
}

#[test]
fn the_device_deadline_is_for_discrete_vulkan_only() {
    use wgpu::Backend::{Metal, Vulkan};
    use wgpu::DeviceType::{DiscreteGpu, IntegratedGpu};
    assert_eq!(
        request_timeout(Vulkan, DiscreteGpu),
        Some(Duration::from_secs(3))
    );
    assert_eq!(request_timeout(Vulkan, IntegratedGpu), None);
    assert_eq!(request_timeout(Metal, DiscreteGpu), None);
}

#[test]
fn the_host_can_distinguish_a_bad_adapter_from_no_adapter() {
    use std::error::Error;
    let failure = GpuInitError::Startup {
        adapter: "Discrete GPU".into(),
        reason: "queue timeout".into(),
    };
    assert_eq!(
        failure.to_string(),
        "Discrete GPU failed to start (queue timeout)"
    );
    assert!(failure.source().is_none());
    assert!(
        GpuInitError::NoAdapter
            .to_string()
            .contains("no compatible adapter")
    );
    assert!(GpuInitError::NoAdapter.source().is_none());
}

#[test]
fn a_stalled_queue_is_not_ready() {
    assert!(
        wait_for_probe(Duration::ZERO, |wait| {
            assert!(!wait, "a blocking poll defeats the timeout");
            None
        })
        .unwrap_err()
        .contains("timeout")
    );
}

#[test]
fn completion_and_device_loss_are_distinct() {
    let mut events = [None, Some(Ok(()))].into_iter();
    wait_for_probe(Duration::from_secs(1), |_| events.next().unwrap()).unwrap();
    let err = wait_for_probe(Duration::ZERO, |_| Some(Err("lost".into()))).unwrap_err();
    assert_eq!(err, "lost");
}

#[test]
fn only_a_working_device_can_finish_startup() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let settings = GpuRendererSettings {
        power_preference: PowerPreference::Low,
        ..GpuRendererSettings::default()
    };
    let ready = pollster::block_on(open(&instance, None, settings, |_| {}));
    if matches!(ready, Err(GpuInitError::NoAdapter)) {
        eprintln!("no adapter available");
        return;
    }
    let (_, device, queue) = ready.unwrap();
    device.destroy();
    assert!(probe(&instance, &device, &queue).is_err());
}

#[test]
fn late_device_is_discarded_by_the_worker() {
    let (resume, wait) = mpsc::channel();
    let (finished, done) = mpsc::channel();
    let error = bounded_request(Duration::ZERO, move || {
        wait.recv().unwrap();
        finished.send(()).unwrap();
    })
    .unwrap_err();
    assert!(error.contains("timeout"));
    resume.send(()).unwrap();
    done.recv_timeout(Duration::from_secs(2)).unwrap();
}

#[test]
fn ready_devices_survive_the_handoff() {
    assert_eq!(bounded_request(Duration::from_secs(2), || 42).unwrap(), 42);
}
