//! A message pump independent of the potentially blocked driver thread.
use super::{Template, wide};
use crate::{Startup, StartupLog};
use std::{
    cell::Cell,
    io,
    sync::mpsc::{self, Receiver, Sender, TryRecvError},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
use windows_sys::Win32::{Foundation::HWND, UI::WindowsAndMessaging::*};

const STATUS: i32 = 201;
const CLOCK: i32 = 202;
const NEXT: i32 = 204;

/// Host action requested while the driver thread may still be blocked.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StartupAction {
    /// The player closed the dialog or pressed Cancel.
    Cancel,
    /// The player asked for a retry or the opt-in deadline expired.
    Retry,
}

/// Configuration for the pre-render progress window. By default, there is
/// no retry button or deadline. Time is measured from the start of the worker.
#[derive(Clone, Copy)]
pub struct ProgressDialog {
    /// Window title.
    pub title: &'static str,
    /// Short API name shown next to the timer.
    pub api: &'static str,
    /// Hint below the timer.
    pub hint: &'static str,
    /// Cancel button label.
    pub cancel: &'static str,
    /// Optional retry button and time limit, for diagnostic tools.
    pub retry: Option<(&'static str, Duration)>,
    /// Delay before opening the window, to avoid flashing on fast launches.
    pub delay: Duration,
}

impl Default for ProgressDialog {
    fn default() -> Self {
        Self {
            title: "Starting",
            api: "Auto",
            hint: "Waiting for the graphics driver.",
            cancel: "Cancel",
            retry: None,
            delay: Duration::from_millis(800),
        }
    }
}

impl Startup {
    /// Show progress on a separate thread until this startup guard is dropped.
    /// The callback runs on that thread after the window closes, only on cancel
    /// or retry. The host decides how to handle a stalled driver. The library
    /// never terminates the process. A failure to show progress is logged.
    #[must_use]
    pub fn with_dialog(
        mut self,
        options: ProgressDialog,
        action: impl FnOnce(StartupAction) + Send + 'static,
    ) -> Self {
        let log = self.log.clone();
        let (tx, rx) = mpsc::channel();
        let worker = thread::Builder::new()
            .name("startup-dialog".into())
            .spawn(move || {
                let state = Dialog {
                    options,
                    start: Instant::now(),
                    label: Cell::new(""),
                    rx,
                };
                if let Some(request) = state.run(&log) {
                    action(request);
                }
            });
        match worker {
            Ok(worker) => {
                self.dialog = Some(Worker {
                    tx: Some(tx),
                    worker,
                });
            }
            Err(err) => self.log.report(format_args!("dialog: {err}")),
        }
        self
    }
}

pub(crate) struct Worker {
    tx: Option<Sender<&'static str>>,
    worker: JoinHandle<()>,
}

impl Worker {
    pub fn report(&self, label: &'static str) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(label);
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.tx.take();
        // Bound the wait even if the OS or the host's callback is unresponsive.
        let until = Instant::now() + Duration::from_millis(250);
        while !self.worker.is_finished() && Instant::now() < until {
            thread::sleep(Duration::from_millis(5));
        }
    }
}

struct Dialog {
    options: ProgressDialog,
    start: Instant,
    label: Cell<&'static str>,
    rx: Receiver<&'static str>,
}

impl Dialog {
    fn ready(&self) -> bool {
        while self.start.elapsed() < self.options.delay {
            let left = self.options.delay.saturating_sub(self.start.elapsed());
            match self.rx.recv_timeout(left) {
                Ok(step) => self.label.set(step),
                Err(mpsc::RecvTimeoutError::Disconnected) => return false,
                Err(mpsc::RecvTimeoutError::Timeout) => break,
            }
        }
        true
    }

    fn run(&self, log: &StartupLog) -> Option<StartupAction> {
        if !self.ready() {
            return None;
        }
        let request = match self.show() {
            Ok(1) => StartupAction::Cancel,
            Ok(2) => StartupAction::Retry,
            Ok(_) => return None,
            Err(error) => {
                log.report(format_args!("dialog: {error}"));
                return None;
            }
        };
        log.report(format_args!(
            "{request:?} requested during {}",
            self.label.get()
        ));
        Some(request)
    }

    fn show(&self) -> io::Result<isize> {
        let mut template = Template::new(self.options.title, 280, 112);
        template.label(STATUS, [12, 12, 257, 16], self.label.get());
        template.label(CLOCK, [12, 33, 257, 12], "");
        template.label(-1, [12, 52, 257, 28], self.options.hint);
        if let Some((button, _)) = self.options.retry {
            template.button(NEXT, [76, 84, 112, 19], button);
        }
        template.button(IDCANCEL, [195, 84, 73, 19], self.options.cancel);
        // The entire modal dispatch occurs on this worker, within this borrow.
        unsafe { template.run(Some(dialog), std::ptr::from_ref(self) as isize) }
    }

    fn tick(&self, hwnd: HWND) {
        loop {
            match self.rx.try_recv() {
                Ok(step) => self.label.set(step),
                Err(TryRecvError::Disconnected) => {
                    unsafe {
                        EndDialog(hwnd, 0);
                    }
                    return;
                }
                Err(TryRecvError::Empty) => break,
            }
        }
        let elapsed = self.start.elapsed();
        let secs = elapsed.as_secs();
        let clock = format!(
            "{}     ·     {:02}:{:02}",
            self.options.api,
            secs / 60,
            secs % 60
        );
        // SetDlgItemTextW copies each string during the call.
        unsafe {
            SetDlgItemTextW(hwnd, STATUS, wide(self.label.get()).as_ptr());
            SetDlgItemTextW(hwnd, CLOCK, wide(&clock).as_ptr());
            if self
                .options
                .retry
                .is_some_and(|(_, limit)| elapsed >= limit)
            {
                EndDialog(hwnd, 2);
            }
        }
    }
}

unsafe extern "system" fn dialog(hwnd: HWND, msg: u32, wp: usize, lp: isize) -> isize {
    // All state is borrowed from Dialog::show on this same thread.
    unsafe {
        if msg == WM_INITDIALOG {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, lp);
            if SetTimer(hwnd, 1, 100, None) == 0 {
                EndDialog(hwnd, -1);
                return 1;
            }
        }
        let state = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const Dialog;
        let Some(state) = state.as_ref() else {
            return 0;
        };
        match (msg, (wp & 0xffff) as i32) {
            (WM_INITDIALOG | WM_TIMER, _) => state.tick(hwnd),
            (WM_COMMAND, NEXT) if state.options.retry.is_some() => {
                EndDialog(hwnd, 2);
            }
            (WM_COMMAND, IDCANCEL) | (WM_CLOSE, _) => {
                EndDialog(hwnd, 1);
            }
            _ => return 0,
        }
    }
    1
}
