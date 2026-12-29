use super::*;
use crate::{Detail, Startup, StartupLog};
use std::{sync::mpsc, thread, time::Duration};

#[test]
#[ignore = "opens a native dialog, run on a test desktop"]
fn native_controls_return_selected_values_and_cancel_cleanly() {
    for command in [IDOK, IDCANCEL] {
        let title = format!("Roxlap 🎮 Проверка {} {command}", std::process::id());
        let target = wide(&title);
        let driver = thread::spawn(move || {
            for _ in 0..500 {
                // Unique per-process title. Send only to this test's modal window.
                unsafe {
                    let hwnd = FindWindowW(ptr::null(), target.as_ptr());
                    if !hwnd.is_null() && IsWindowVisible(hwnd) != 0 {
                        for (id, index) in [(RENDERER, 4), (SCREEN_MODE, 1), (DETAIL, 2)] {
                            SendDlgItemMessageW(hwnd, id, CB_SETCURSEL, index, 0);
                        }
                        PostMessageW(hwnd, WM_COMMAND, command as usize, 0);
                        return;
                    }
                }
                thread::sleep(Duration::from_millis(10));
            }
            panic!("test settings window never appeared");
        });
        let result = SettingsDialog {
            title: &title,
            ..SettingsDialog::default()
        }
        .choose()
        .unwrap();
        driver.join().unwrap();
        if command == IDCANCEL {
            assert!(result.is_none());
        } else {
            let display = result.unwrap();
            assert_eq!(display.api, roxlap_render::GpuBackends::VULKAN);
            assert_eq!(display.detail, Detail::Width(480));
            assert_eq!(
                display.window_size,
                Some(PhysicalSize::new(800, 480).into())
            );
        }
    }
}

#[test]
#[ignore = "opens a native dialog, run on a test desktop"]
fn diagnostic_deadline_requests_retry_without_exiting() {
    let (tx, rx) = mpsc::channel();
    let options = ProgressDialog {
        delay: Duration::ZERO,
        retry: Some(("Next", Duration::from_millis(150))),
        ..ProgressDialog::default()
    };
    let boot = Startup::new(StartupLog::stderr(), crate::GpuLabels::default())
        .with_dialog(options, move |action| tx.send(action).unwrap());
    boot.report("Драйвер");
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        StartupAction::Retry
    );
}

#[test]
fn fast_boot_never_requests_a_retry_or_cancellation() {
    let (tx, rx) = mpsc::channel();
    let boot = Startup::new(StartupLog::stderr(), crate::GpuLabels::default()).with_dialog(
        ProgressDialog::default(),
        move |action| {
            tx.send(action).unwrap();
        },
    );
    boot.report("Ready");
    drop(boot);
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(2)),
        Err(mpsc::RecvTimeoutError::Disconnected)
    );
}

#[test]
#[ignore = "opens a native dialog, run on a test desktop"]
fn normal_startup_can_be_cancelled_but_cannot_retry() {
    let (tx, rx) = mpsc::channel();
    let options = ProgressDialog {
        title: "Roxlap normal startup check",
        delay: Duration::ZERO,
        ..ProgressDialog::default()
    };
    let boot = Startup::new(StartupLog::stderr(), crate::GpuLabels::default())
        .with_dialog(options, move |action| tx.send(action).unwrap());
    boot.report("Checking");
    for _ in 0..500 {
        // Only address the test worker's dialog.
        unsafe {
            let hwnd = FindWindowW(ptr::null(), wide(options.title).as_ptr());
            if !hwnd.is_null() && IsWindowVisible(hwnd) != 0 {
                assert!(GetDlgItem(hwnd, 204).is_null());
                PostMessageW(hwnd, WM_CLOSE, 0, 0);
                break;
            }
        }
        thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(2)).unwrap(),
        StartupAction::Cancel
    );
}
