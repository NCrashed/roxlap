//! Native controls that work before any graphics driver is ready.
mod progress;
mod template;

use crate::{Display, SettingsDialog};
pub(crate) use progress::Worker;
pub use progress::{ProgressDialog, StartupAction};
use std::{cell::Cell, io, ptr};
use template::Template;
use windows_sys::Win32::{
    Foundation::HWND, System::LibraryLoader::GetModuleHandleW, UI::WindowsAndMessaging::*,
};
use winit::dpi::PhysicalSize;

const RENDERER: i32 = 101;
const SCREEN_MODE: i32 = 102;
const DETAIL: i32 = 103;

fn wide(text: &str) -> Vec<u16> {
    // An embedded terminator would change the layout of all following controls.
    text.encode_utf16()
        .take_while(|&unit| unit != 0)
        .chain([0])
        .collect()
}

/// Report a fatal startup error without relying on a console or a renderer.
pub fn show_error(title: &str, message: &str) {
    // Both UTF-16 buffers live for the duration of this synchronous call.
    unsafe {
        MessageBoxW(
            ptr::null_mut(),
            wide(message).as_ptr(),
            wide(title).as_ptr(),
            MB_ICONERROR,
        );
    }
}

impl SettingsDialog<'_> {
    /// Open a modal settings window. Cancel, Escape and close return `Ok(None)`.
    /// Call on the window thread after configuring the process DPI mode.
    ///
    /// # Errors
    /// Fails if the detail list is empty or Win32 cannot open the dialog.
    pub fn choose(&self) -> io::Result<Option<Display>> {
        if self.details.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "missing detail choices",
            ));
        }
        // Reserve room on the primary display for the window frame and taskbar.
        let desktop = unsafe {
            PhysicalSize::new(
                GetSystemMetrics(SM_CXSCREEN) as u32,
                GetSystemMetrics(SM_CYSCREEN) as u32,
            )
        };
        let state = Selection {
            menu: self.for_desktop(desktop),
            result: Cell::new(None),
        };
        let mut template = Template::new(self.title, 256, 150);
        for (caption, (id, y, height)) in self.captions.into_iter().zip([
            (RENDERER, 13, 80),
            (SCREEN_MODE, 37, 158),
            (DETAIL, 61, 211),
        ]) {
            template.label(-1, [12, y + 3, 77, 12], caption);
            template.combo(id, [90, y, 154, height]);
        }
        template.label(-1, [12, 87, 232, 29], self.help);
        template.button(IDOK, [108, 120, 65, 19], self.buttons[0]);
        template.button(IDCANCEL, [179, 120, 65, 19], self.buttons[1]);
        // The modal callback borrows the stack slot only until run returns.
        unsafe {
            template.run(Some(dialog), (&raw const state) as isize)?;
        }
        Ok(state.result.get())
    }
}

struct Selection<'a> {
    menu: SettingsDialog<'a>,
    result: Cell<Option<Display>>,
}

fn populate(hwnd: HWND, id: i32, labels: impl IntoIterator<Item = impl AsRef<str>>) {
    // The combo copies each string during CB_ADDSTRING.
    unsafe {
        for label in labels {
            SendDlgItemMessageW(
                hwnd,
                id,
                CB_ADDSTRING,
                0,
                wide(label.as_ref()).as_ptr() as isize,
            );
        }
        SendDlgItemMessageW(hwnd, id, CB_SETCURSEL, 0, 0);
    }
}

fn init(hwnd: HWND, menu: &SettingsDialog<'_>) {
    populate(hwnd, RENDERER, menu.renderers);
    let [full, window] = menu.modes;
    let sizes = menu
        .sizes
        .iter()
        .map(|(x, y)| format!("{window} · {x} × {y}"));
    populate(
        hwnd,
        SCREEN_MODE,
        std::iter::once(full.to_owned()).chain(sizes),
    );
    populate(hwnd, DETAIL, menu.details.iter().map(|d| d.0));
}

unsafe extern "system" fn dialog(hwnd: HWND, msg: u32, wp: usize, lp: isize) -> isize {
    // WM_INITDIALOG receives the Selection borrowed by choose(). Use shared
    // references throughout because Win32 can re-enter a dialog procedure.
    unsafe {
        match (msg, (wp & 0xffff) as i32) {
            (WM_INITDIALOG, _) => {
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, lp);
                init(hwnd, &(*(lp as *const Selection)).menu);
            }
            (WM_COMMAND, IDOK) => {
                let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const Selection;
                let Some(state) = ptr.as_ref() else {
                    return 0;
                };
                let index = |id| SendDlgItemMessageW(hwnd, id, CB_GETCURSEL, 0, 0) as usize;
                if let Some(settings) =
                    state
                        .menu
                        .settings(index(RENDERER), index(SCREEN_MODE), index(DETAIL))
                {
                    state.result.set(Some(settings));
                    EndDialog(hwnd, 1);
                }
            }
            (WM_COMMAND, IDCANCEL) | (WM_CLOSE, _) => {
                EndDialog(hwnd, 0);
            }
            _ => return 0,
        }
    }
    1
}

#[cfg(test)]
mod tests;
