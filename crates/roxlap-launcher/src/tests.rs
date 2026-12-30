use super::*;
use roxlap_render::GpuInitStage;
use std::sync::{Arc, Mutex};
use winit::dpi::PhysicalSize;

#[test]
fn desktop_filters_choices_before_selection() {
    let menu = SettingsDialog::default();
    let modes = menu.for_desktop(PhysicalSize::new(1300, 810));
    assert_eq!(modes.sizes.len(), 3);
    assert_eq!(
        modes.settings(0, 3, 0).unwrap().window_size,
        Some(PhysicalSize::new(1280, 720).into())
    );
    assert!(modes.settings(0, 4, 0).is_none());
    assert_eq!(
        menu.for_desktop(PhysicalSize::new(1299, 810)).sizes.len(),
        2
    );
    assert_eq!(
        menu.for_desktop(PhysicalSize::new(1300, 809)).sizes.len(),
        2
    );
    assert_eq!(menu.for_desktop(PhysicalSize::new(1, 1)).sizes.len(), 1);
}

#[test]
fn auto_widths_are_game_policy_and_do_not_override_explicit_detail() {
    let mut display = Display {
        auto: AutoWidths {
            normal: 1024,
            low_power: 400,
        },
        ..Display::default()
    };
    let desktop = PhysicalSize::new(1600, 900);
    assert_eq!(display.grid(desktop, false), (1024, 576));
    assert_eq!(display.grid(desktop, true), (400, 225));
    display.auto.low_power = 0;
    assert_eq!(display.grid(desktop, true), (1, 1));
    display.detail = Detail::Width(0);
    assert_eq!(display.grid(desktop, false), (1, 1));
    display.detail = Detail::Native;
    assert_eq!(display.grid(desktop, true), (1600, 900));
}

#[test]
fn milestones_and_worker_share_one_ordered_log() {
    let output = Arc::new(Mutex::new(Vec::new()));
    let lines = output.clone();
    let log = StartupLog::new(move |line| lines.lock().unwrap().push(line.to_owned()));
    let boot = Startup::new(
        log.clone(),
        GpuLabels {
            device: "Открытие",
            ..GpuLabels::default()
        },
    );
    boot.gpu(GpuInitStage::Device("Radeon".into()));
    std::thread::spawn(move || log.report("title frame submitted"))
        .join()
        .unwrap();
    let got = output.lock().unwrap();
    assert_eq!(got.len(), 3);
    for (line, step) in got
        .iter()
        .zip(["adapter Radeon", "Открытие", "title frame submitted"])
    {
        assert!(line.starts_with(&format!("Startup: {step} [")), "{line}");
        assert!(line.ends_with(" ms]"));
    }
}

#[test]
fn startup_file_is_live_and_preserves_the_original_sink() {
    let path = std::env::temp_dir().join(format!("roxlap-startup-{}.log", std::process::id()));
    let output = Arc::new(Mutex::new(Vec::new()));
    let lines = output.clone();
    let log = StartupLog::new(move |line| lines.lock().unwrap().push(line.to_owned()));
    assert!(log.with_file(path.join("missing")).is_err());
    let boot = Startup::new(log.with_file(&path).unwrap(), GpuLabels::default());
    for stage in [
        GpuInitStage::Instance,
        GpuInitStage::Surface,
        GpuInitStage::Adapter,
        GpuInitStage::Presentation,
    ] {
        boot.gpu(stage);
    }
    let file = std::fs::read_to_string(&path).unwrap();
    let lines = output.lock().unwrap();
    assert_eq!(lines.len(), 4);
    assert_eq!(file.lines().collect::<Vec<_>>(), *lines);
    for (line, word) in lines
        .iter()
        .zip(["drivers", "window", "adapter", "presentation"])
    {
        assert!(line.contains(word));
    }
    drop(boot);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn custom_menu_keeps_titles_and_maps_the_actual_presets() {
    let menu = SettingsDialog {
        sizes: &[],
        details: &[("Film", Detail::Width(864))],
        ..SettingsDialog::default()
    }
    .for_desktop(PhysicalSize::new(1920, 1080));
    let choice = menu.settings(2, 0, 0).unwrap();
    assert_eq!(choice.detail, Detail::Width(864));
    assert_eq!(choice.backend, roxlap_render::BackendPreference::Cpu);
    assert_eq!(choice.window("Храм").title, "Храм");
    assert!(menu.settings(1, 1, 0).is_none());
    assert_eq!(
        menu.settings(0, 0, 0).unwrap().backend,
        roxlap_render::BackendPreference::PreferGpu
    );
    assert_eq!(
        menu.settings(1, 0, 0).unwrap().backend,
        roxlap_render::BackendPreference::RequireGpu
    );
}

#[test]
fn gpu_attempts_follow_the_current_initialization_only() {
    let boot = Startup::new(StartupLog::new(|_| {}), GpuLabels::default());
    assert_eq!(boot.gpu_attempts(), 0);
    boot.gpu(GpuInitStage::Adapter);
    boot.gpu(GpuInitStage::Device("discrete".into()));
    assert_eq!(boot.gpu_attempts(), 1);
    boot.gpu(GpuInitStage::Device("integrated".into()));
    boot.gpu(GpuInitStage::Presentation);
    assert_eq!(boot.gpu_attempts(), 2);
    boot.gpu(GpuInitStage::Instance);
    assert_eq!(boot.gpu_attempts(), 0);
}
