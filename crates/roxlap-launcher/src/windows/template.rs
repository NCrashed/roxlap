//! Standard DLGTEMPLATE, followed by DWORD-aligned DLGITEMTEMPLATEs.
//! Building the template in memory keeps resources and rc.exe out of host builds.
use super::{wide, *};

pub(super) struct Template(Vec<u16>);

impl Template {
    pub fn new(title: &str, w: u16, h: u16) -> Self {
        let style = WS_POPUP | WS_CAPTION | WS_SYSMENU | (DS_CENTER | DS_SETFONT) as u32;
        // Style, extended style, control count, bounds, no menu, default class.
        let mut words = vec![
            style as u16,
            (style >> 16) as u16,
            0,
            0,
            0,
            0,
            0,
            w,
            h,
            0,
            0,
        ];
        words.extend(wide(title));
        words.push(10);
        words.extend(wide("Segoe UI"));
        Self(words)
    }

    pub fn label(&mut self, id: i32, bounds: [u16; 4], text: &str) {
        self.item(id, bounds, 0x82, 0, text);
    }

    pub fn button(&mut self, id: i32, bounds: [u16; 4], text: &str) {
        let style = WS_TABSTOP
            | if id == IDOK {
                BS_DEFPUSHBUTTON as u32
            } else {
                0
            };
        self.item(id, bounds, 0x80, style, text);
    }

    pub fn combo(&mut self, id: i32, bounds: [u16; 4]) {
        self.item(
            id,
            bounds,
            0x85,
            WS_TABSTOP | WS_VSCROLL | CBS_DROPDOWNLIST as u32,
            "",
        );
    }

    fn item(&mut self, id: i32, bounds: [u16; 4], class: u16, flags: u32, text: &str) {
        self.0[4] += 1;
        if self.0.len() % 2 != 0 {
            self.0.push(0);
        }
        let style = WS_CHILD | WS_VISIBLE | flags;
        self.0.extend([style as u16, (style >> 16) as u16, 0, 0]);
        self.0.extend(bounds);
        self.0.extend([id as u16, 0xffff, class]);
        self.0.extend(wide(text));
        self.0.push(0); // No creation data.
    }

    // The caller must pass the state expected by the dialog procedure.
    pub unsafe fn run(mut self, callback: DLGPROC, state: isize) -> io::Result<isize> {
        self.0.push(0);
        let aligned: Vec<u32> = self
            .0
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u32::from(pair[0]) | (u32::from(pair[1]) << 16))
            .collect();
        // This call is synchronous. The DWORD storage and caller's state are
        // live until Win32 destroys the dialog and returns to this thread.
        let code = unsafe {
            DialogBoxIndirectParamW(
                GetModuleHandleW(ptr::null()),
                aligned.as_ptr().cast(),
                ptr::null_mut(),
                callback,
                state,
            )
        };
        if code == -1 {
            Err(io::Error::last_os_error())
        } else {
            Ok(code)
        }
    }
}
