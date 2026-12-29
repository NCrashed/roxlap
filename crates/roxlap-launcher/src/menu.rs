//! Ordered choices used by the native dialog and available for custom UIs.
use crate::{Detail, Display};
use roxlap_render::{BackendPreference, GpuBackends};
use winit::dpi::{PhysicalSize, Size};

const SIZES: &[(u32, u32)] = &[
    (800, 480),
    (960, 540),
    (1280, 720),
    (1600, 900),
    (1920, 1080),
    (2560, 1440),
    (3200, 1800),
    (3840, 2160),
];
const DETAILS: &[(&str, Detail)] = &[
    ("Auto", Detail::Auto),
    ("Low · 288 px", Detail::Width(288)),
    ("Medium · 480 px", Detail::Width(480)),
    ("High · 768 px", Detail::Width(768)),
    ("960 px", Detail::Width(960)),
    ("1280 px", Detail::Width(1280)),
    ("1600 px", Detail::Width(1600)),
    ("1920 px", Detail::Width(1920)),
    ("2560 px", Detail::Width(2560)),
    ("3200 px", Detail::Width(3200)),
    ("3840 px", Detail::Width(3840)),
    ("1:1 · Native", Detail::Native),
];

/// Labels and choices for the Windows settings dialog. The first entry in
/// each list is preselected. All sizes are physical pixels, smallest first.
#[derive(Clone, Copy)]
pub struct SettingsDialog<'a> {
    /// Window title.
    pub title: &'a str,
    /// Row captions for renderer, screen mode and scene detail.
    pub captions: [&'a str; 3],
    /// In order, automatic, GPU, CPU, DirectX 12 and Vulkan.
    pub renderers: [&'a str; 5],
    /// Screen mode labels for fullscreen and windowed.
    pub modes: [&'a str; 2],
    /// Windowed sizes. Fullscreen is always available.
    pub sizes: &'a [(u32, u32)],
    /// Labels paired with scene resolution policies.
    pub details: &'a [(&'a str, Detail)],
    /// Two short lines below the choices.
    pub help: &'a str,
    /// Confirm and cancel button labels.
    pub buttons: [&'a str; 2],
}

impl Default for SettingsDialog<'_> {
    fn default() -> Self {
        Self {
            title: "Display settings",
            captions: ["Renderer", "Screen mode", "Detail"],
            renderers: ["Auto", "GPU", "CPU", "GPU · DirectX 12", "GPU · Vulkan"],
            modes: ["Fullscreen", "Window"],
            sizes: SIZES,
            details: DETAILS,
            help: "If the game fails to start, try CPU.\nLower detail to improve the frame rate.",
            buttons: ["Play", "Exit"],
        }
    }
}

impl SettingsDialog<'_> {
    /// Reserve room for the taskbar and frame. Keep the smallest size as a fallback.
    #[must_use]
    pub fn for_desktop(mut self, desktop: PhysicalSize<u32>) -> Self {
        let count = self
            .sizes
            .iter()
            .take_while(|&&(w, h)| {
                w <= desktop.width.saturating_sub(20) && h <= desktop.height.saturating_sub(90)
            })
            .count();
        self.sizes = &self.sizes[..count.max(1).min(self.sizes.len())];
        self
    }

    /// Convert zero-based selections into the same settings as [`Display::parse`].
    /// Mode zero means borderless fullscreen. Invalid indices return `None`.
    #[must_use]
    pub fn settings(&self, renderer: usize, mode: usize, detail: usize) -> Option<Display> {
        use BackendPreference::{Cpu, PreferGpu, RequireGpu};
        let window_size = match mode {
            0 => None,
            i => Some(Size::Physical((*self.sizes.get(i - 1)?).into())),
        };
        let (backend, api) = [
            (PreferGpu, None),
            (RequireGpu, None),
            (Cpu, None),
            (RequireGpu, Some(GpuBackends::DX12)),
            (RequireGpu, Some(GpuBackends::VULKAN)),
        ]
        .get(renderer)
        .copied()?;
        Some(Display {
            backend,
            api: api.unwrap_or_default(),
            window_size,
            detail: self.details.get(detail)?.1,
            ..Display::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_api_checks_can_be_repeated_from_the_native_dialog() {
        for (i, api) in [(3, GpuBackends::DX12), (4, GpuBackends::VULKAN)] {
            let display = SettingsDialog::default().settings(i, 2, 1).unwrap();
            assert_eq!(display.backend, BackendPreference::RequireGpu);
            assert_eq!(display.api, api);
            assert_eq!(display.grid(PhysicalSize::new(960, 540), false), (288, 162));
        }
        for i in 0..3 {
            assert_eq!(
                SettingsDialog::default().settings(i, 0, 0).unwrap().api,
                GpuBackends::default()
            );
        }
    }

    #[test]
    fn every_entry_keeps_the_selected_window_and_can_reach_native_detail() {
        let last = DETAILS.len() - 1;
        let desktop = PhysicalSize::new(5120, 2160);
        let full = SettingsDialog::default().settings(1, 0, last).unwrap();
        assert!(full.window_size.is_none());
        assert_eq!(full.grid(desktop, false), (5120, 2160));
        assert!(DETAILS[last].0.contains("1:1"));
        for (i, &(w, h)) in SIZES.iter().enumerate() {
            let size = PhysicalSize::new(w, h);
            let d = SettingsDialog::default().settings(2, i + 1, last).unwrap();
            assert_eq!(d.window_size, Some(Size::Physical(size)));
            assert_eq!(d.grid(size, true), (w, h));
        }
        let widths: Vec<_> = (1..last)
            .map(|i| {
                SettingsDialog::default()
                    .settings(0, 0, i)
                    .unwrap()
                    .grid(desktop, false)
                    .0
            })
            .collect();
        assert_eq!(
            widths,
            [288, 480, 768, 960, 1280, 1600, 1920, 2560, 3200, 3840]
        );
        assert!(SettingsDialog::default().settings(0, 0, last + 1).is_none());
        assert!(
            SettingsDialog::default()
                .settings(0, SIZES.len() + 1, 0)
                .is_none()
        );
        assert!(SettingsDialog::default().settings(5, 0, 0).is_none());
    }
}
