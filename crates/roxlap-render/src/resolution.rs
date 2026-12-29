use crate::RenderResolution;
use std::{io, time::Duration};

#[cfg(test)]
mod tests;

/// Adapt internal render height to sustained frame cost. After four warm-up
/// frames, two slow half-second windows lower the resolution. Five affordable
/// windows raise it one step. The window and the HUD keep their native size.
///
/// ```
/// use roxlap_render::{DynamicResolution, RenderResolution};
/// let mut quality = DynamicResolution::new(&[180, 270, 360, 540], 360, 60)?;
/// quality.observe(std::time::Duration::from_millis(16));
/// // Pass this to SceneRenderer::set_render_resolution before drawing.
/// assert_eq!(quality.resolution(720), RenderResolution::Scale(0.5));
/// quality.manual(1);
/// assert_eq!(quality.height(), Some(540));
/// quality.resume();
/// assert_eq!(quality.height(), Some(360));
/// # Ok::<(), std::io::Error>(())
/// ```
pub struct DynamicResolution {
    heights: Box<[u32]>,
    ceiling: usize,
    fps: u32,
    level: usize,
    sampler: Option<Sampler>,
}

impl DynamicResolution {
    /// Start automatic adjustment at the given ceiling. Higher presets and
    /// native resolution remain available manually.
    ///
    /// # Errors
    /// The list must be positive, strictly increasing and include the ceiling.
    /// The target frame rate must be nonzero.
    pub fn new(heights: &[u32], ceiling: u32, target_fps: u32) -> io::Result<Self> {
        if heights.first().copied().unwrap_or(0) == 0
            || !heights.is_sorted_by(|a, b| a < b)
            || target_fps == 0
        {
            return Err(io::Error::other(
                "expected increasing positive heights and a positive frame rate",
            ));
        }
        let ceiling = heights
            .binary_search(&ceiling)
            .map_err(|_| io::Error::other("automatic ceiling must be a preset"))?;
        Ok(Self {
            heights: heights.into(),
            ceiling,
            fps: target_fps,
            level: ceiling,
            sampler: Some(Sampler::new()),
        })
    }

    /// Selected internal height in pixels, or `None` for native.
    #[must_use]
    pub fn height(&self) -> Option<u32> {
        self.heights.get(self.level).copied()
    }

    /// Preserve the window aspect ratio and never exceed its pixel size.
    #[must_use]
    pub fn resolution(&self, window_height: u32) -> RenderResolution {
        match self.height() {
            Some(h) if h < window_height => {
                RenderResolution::Scale(h as f32 / window_height as f32)
            }
            _ => RenderResolution::Native,
        }
    }

    /// Is timing currently driving the preset?
    #[must_use]
    pub fn automatic(&self) -> bool {
        self.sampler.is_some()
    }

    /// Lock at the current preset (zero) or step by a signed number of
    /// levels. The last manual level is native.
    pub fn manual(&mut self, step: isize) {
        self.level = self
            .level
            .saturating_add_signed(step)
            .min(self.heights.len());
        self.sampler = None;
    }

    /// Lock rendering to the window size.
    pub fn use_native(&mut self) {
        self.level = self.heights.len();
        self.sampler = None;
    }

    /// Start sampling at the lowest preset, e.g. on a low-power device.
    pub fn start_low(&mut self) {
        self.level = 0;
        self.resume();
    }

    /// Restart automatic adjustment at or below its ceiling.
    pub fn resume(&mut self) {
        self.level = self.level.min(self.ceiling);
        self.sampler = Some(Sampler::new());
    }

    /// Discard pre-pause samples, keeping the selected level and mode.
    pub fn reset_timing(&mut self) {
        if self.automatic() {
            self.resume();
        }
    }

    /// Feed the elapsed wall time between consecutive presented frames.
    /// A gap of at least one second restarts sampling.
    pub fn observe(&mut self, elapsed: Duration) {
        let Some(sampler) = &mut self.sampler else {
            return;
        };
        let Some((ms, long_frames)) = sampler.frame(elapsed, self.fps) else {
            return;
        };
        let next = sampler.adjust(self.level, ms, long_frames, &self.heights[..=self.ceiling]);
        if next != self.level {
            self.level = next;
            *sampler = Sampler::new();
        }
    }
}

// Mailbox presentation queues frames. Average over real elapsed time,
// including GPU waits, rather than treating a short submit as a fast frame.
struct Sampler {
    warmup: u8,
    elapsed: Duration,
    frames: u32,
    long_frames: u32,
    slow: u8,
    fast: u8,
}

// A mailbox can alternate short submissions with several 40–60 ms waits.
// React to the waits only if throughput also falls below about 55 Hz.
fn slow_window(ms: f64, long_frames: u32) -> bool {
    ms > 21. || (ms > 18. && long_frames >= 3)
}

impl Sampler {
    fn new() -> Self {
        Self {
            warmup: 4,
            elapsed: Duration::ZERO,
            frames: 0,
            long_frames: 0,
            slow: 0,
            fast: 0,
        }
    }

    fn frame(&mut self, dt: Duration, fps: u32) -> Option<(f64, u32)> {
        if dt >= Duration::from_secs(1) {
            *self = Self::new();
            return None;
        }
        if self.warmup > 0 {
            self.warmup -= 1;
            return None;
        }
        self.elapsed += dt;
        self.frames += 1;
        self.long_frames += u32::from(dt.as_nanos() * u128::from(fps) >= 2_400_000_000);
        if self.elapsed < Duration::from_millis(500) || self.frames < 8 {
            return None;
        }
        // Scale the cost to the equivalent at 60 Hz. Keep the sampling
        // windows in real time regardless of the requested frame rate.
        let ms =
            self.elapsed.as_secs_f64() * 1000. / f64::from(self.frames) * (f64::from(fps) / 60.);
        self.frames = 0;
        self.elapsed = Duration::ZERO;
        Some((ms, std::mem::take(&mut self.long_frames)))
    }

    fn adjust(&mut self, level: usize, ms: f64, long_frames: u32, heights: &[u32]) -> usize {
        // Require two slow windows, even for large spikes. Estimate how
        // many pixels can fit in a 60 Hz frame without a series of resizes.
        if slow_window(ms, long_frames) {
            self.fast = 0;
            self.slow = self.slow.saturating_add(1);
            if self.slow < 2 {
                return level;
            }
            let target = f64::from(heights[level]) * (1000. / (60. * ms)).sqrt();
            return heights[..level]
                .iter()
                .rposition(|&h| f64::from(h) <= target)
                .unwrap_or(0);
        }
        self.slow = 0;
        // Only step up after 2.5 seconds with enough spare time for the
        // larger pixel count. Keep headroom for the next preset.
        if level + 1 >= heights.len() {
            return level;
        }
        let ratio = f64::from(heights[level + 1]) / f64::from(heights[level]);
        if ms * ratio * ratio < 18. {
            self.fast += 1;
        } else {
            self.fast = 0;
        }
        if self.fast >= 5 { level + 1 } else { level }
    }
}
