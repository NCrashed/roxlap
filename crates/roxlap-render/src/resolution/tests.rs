use super::*;

#[test]
fn validate_ladder_and_resolve_native_without_upscaling() {
    assert!(DynamicResolution::new(&[], 360, 60).is_err());
    assert!(DynamicResolution::new(&[0, 360], 360, 60).is_err());
    assert!(DynamicResolution::new(&[180, 180], 180, 60).is_err());
    assert!(DynamicResolution::new(&[360, 180], 180, 60).is_err());
    assert!(DynamicResolution::new(&[180, 360], 200, 60).is_err());
    assert!(DynamicResolution::new(&[180, 360], 180, 0).is_err());
    let mut q = DynamicResolution::new(&[180, 360, 540], 360, 60).unwrap();
    assert_eq!(q.resolution(720), RenderResolution::Scale(0.5));
    assert_eq!(q.resolution(0), RenderResolution::Native);
    assert_eq!(q.resolution(240), RenderResolution::Native);
    q.manual(2);
    assert_eq!(q.height(), None);
    assert_eq!(q.resolution(1080), RenderResolution::Native);
    q.resume();
    assert_eq!(q.height(), Some(360));
}

const HEIGHTS: [u32; 6] = [180, 216, 270, 360, 450, 540];
const DEFAULT: usize = 3;

fn preset(low_power: bool, native: bool, fixed: bool) -> DynamicResolution {
    let mut q = DynamicResolution::new(&HEIGHTS, HEIGHTS[DEFAULT], 60).unwrap();
    if native {
        q.use_native();
    } else {
        if low_power {
            q.start_low();
        }
        if fixed {
            q.manual(0);
        }
    }
    q
}

#[test]
fn same_frame_time_has_different_budgets_at_30_and_60_hz() {
    for (fps, expected) in [(30, 600), (60, 300)] {
        let mut q = DynamicResolution::new(&[300, 600, 720], 600, fps).unwrap();
        feed(&mut q, 44, 30);
        assert_eq!(q.height(), Some(expected));
        feed(&mut q, 2000, 3);
        assert_eq!(q.height(), Some(600));
    }
}

fn feed(q: &mut DynamicResolution, frames: usize, ms: u64) {
    for _ in 0..frames {
        q.observe(Duration::from_millis(ms));
    }
}

#[test]
fn slow_discrete_gpu_recovers_detail_only_with_sustained_headroom() {
    let mut q = preset(false, false, false);
    assert_eq!(q.height(), Some(360));
    feed(&mut q, 40, 50);
    assert_eq!(q.height(), Some(180));
    feed(&mut q, 120, 18);
    assert_eq!(q.height(), Some(180));
    feed(&mut q, 100, 8);
    assert_eq!(q.height(), Some(180));
    feed(&mut q, 1200, 8);
    assert_eq!(q.height(), Some(360));
}

#[test]
fn exact_timing_boundaries_keep_detail_until_the_second_slow_window() {
    let mut q = preset(false, false, false);
    feed(&mut q, 4 + 2 * 24, 21);
    assert_eq!(q.height(), Some(360));
    feed(&mut q, 2 * 20 - 1, 25);
    assert_eq!(q.height(), Some(360));
    feed(&mut q, 1, 25);
    assert_eq!(q.height(), Some(270));
}

#[test]
fn low_power_gpu_waits_for_five_affordable_windows_before_climbing() {
    let mut q = preset(true, false, false);
    // 12.5 ms at 180p would cost exactly 18 ms at 216p.
    for _ in 0..4 + 40 * 5 {
        q.observe(Duration::from_micros(12_500));
    }
    assert_eq!(q.height(), Some(180));
    feed(&mut q, 50 * 5 - 1, 10);
    assert_eq!(q.height(), Some(180));
    feed(&mut q, 1, 10);
    assert_eq!(q.height(), Some(216));
}

#[test]
fn slow_windows_need_eight_frames_each_and_restart_after_a_pause() {
    let mut q = preset(false, false, false);
    feed(&mut q, 4 + 8, 80);
    q.observe(Duration::from_secs(1));
    feed(&mut q, 4 + 8 + 7, 80);
    assert_eq!(q.height(), Some(360));
    feed(&mut q, 1, 80);
    assert_eq!(q.height(), Some(180));
}

#[test]
fn a_slow_window_interrupts_recovery_even_at_the_lowest_preset() {
    let mut q = preset(true, false, false);
    feed(&mut q, 4 + 4 * 50, 10);
    assert_eq!(q.height(), Some(180));
    feed(&mut q, 20, 25);
    feed(&mut q, 4 * 50, 10);
    assert_eq!(q.height(), Some(180));
    feed(&mut q, 50, 10);
    assert_eq!(q.height(), Some(216));
}

#[test]
fn a_preset_that_fits_the_pixel_budget_exactly_is_kept() {
    let mut sampler = Sampler::new();
    let ms = 1000. / (60. * 0.75 * 0.75);
    assert_eq!(sampler.adjust(DEFAULT, ms, 0, &HEIGHTS), DEFAULT);
    assert_eq!(HEIGHTS[sampler.adjust(DEFAULT, ms, 0, &HEIGHTS)], 270);
}

#[test]
fn isolated_stalls_and_queued_gpu_frames_do_not_reduce_quality() {
    let mut q = preset(false, false, false);
    feed(&mut q, 40, 16);
    q.observe(Duration::from_secs(3));
    feed(&mut q, 30, 16);
    q.observe(Duration::from_millis(180));
    feed(&mut q, 80, 16);
    for _ in 0..80 {
        feed(&mut q, 2, 1);
        feed(&mut q, 1, 47);
    }
    assert_eq!(q.height(), Some(360));
}

#[test]
fn frequent_long_frames_matter_only_with_sustained_low_throughput() {
    // Each row fills exactly one sampling window. Only the first has
    // both three long waits and an average between 18 and 21 ms.
    for (normal, stalls, wait, height) in [
        (24, 3, 40, 270),
        (24, 3, 39, 360),
        (24, 2, 60, 360),
        (25, 3, 40, 360),
    ] {
        let mut q = preset(false, false, false);
        feed(&mut q, 4, 16);
        for _ in 0..2 {
            assert_eq!(q.height(), Some(360));
            for _ in 0..normal {
                q.observe(Duration::from_micros(384_000 / normal));
            }
            feed(&mut q, stalls, wait);
        }
        assert_eq!(q.height(), Some(height), "{stalls} waits of {wait} ms");
    }
}

#[test]
fn one_blocked_present_and_a_scene_reload_are_not_sustained_load() {
    let mut q = preset(false, false, false);
    feed(&mut q, 11, 16);
    q.observe(Duration::from_millis(450));
    assert_eq!(q.height(), Some(360));
    q.reset_timing();
    feed(&mut q, 25, 24);
    assert_eq!(q.height(), Some(360));
    assert!(q.automatic());
    q.manual(-1);
    q.reset_timing();
    assert!(!q.automatic());
    assert_eq!(q.height(), Some(270));
}

#[test]
fn moderate_overload_drops_one_level_and_does_not_oscillate() {
    let mut q = preset(false, false, false);
    feed(&mut q, 50, 24);
    assert_eq!(q.height(), Some(270));
    feed(&mut q, 360, 16);
    assert_eq!(q.height(), Some(270));
}

#[test]
fn fixed_native_and_manual_settings_survive_overload_until_reset() {
    for (low, native, height) in [
        (true, false, Some(180)),
        (false, false, Some(360)),
        (false, true, None),
    ] {
        let mut q = preset(low, native, true);
        feed(&mut q, 120, 40);
        feed(&mut q, 1000, 6);
        assert_eq!(q.height(), height);
    }
    let mut q = preset(false, false, false);
    q.manual(1);
    feed(&mut q, 120, 50);
    assert_eq!(q.height(), Some(450));
    q.manual(-1);
    assert_eq!(q.height(), Some(360));
    q.manual(-20);
    assert_eq!(q.height(), Some(180));
    q.manual(20);
    assert_eq!(q.height(), None);
    q.resume();
    assert_eq!(q.height(), Some(360));
    feed(&mut q, 50, 50);
    assert_eq!(q.height(), Some(180));
}
