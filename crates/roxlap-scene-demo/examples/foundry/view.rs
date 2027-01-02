//! Sunset panorama, furnace lights and a minimal interaction reticle.
mod ash;
use crate::props::city::eruption::{END, Eruption, VENT};
use crate::{
    architecture::{EMBER, JADE, paint},
    play::Playground,
};
use egui::{Align2, Color32, FontId, Pos2, Rect, Stroke, Vec2};
use roxlap_core::{Camera, opticast::OpticastSettings, sky::Sky};
use roxlap_render::{
    DirectionalLight, FrameParams, LightRig, Material, PointLight, Rgb, SceneRenderer,
};
use std::f64::consts::{PI, TAU};

pub(super) fn mix(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t.clamp(0., 1.))
}
fn skyline(u: f64, v: f64) -> [u8; 3] {
    let sun = (u + 0.514).hypot(v - 0.296);
    let mut sky = mix([255., 183., 104.], [63., 67., 130.], v * 1.25);
    sky = mix(sky, [255., 231., 141.], 0.7 * (-sun * 3.).exp());
    if sun < 0.064 {
        sky = [255., 250., 194.];
    }
    // Quantised rows of cloud and three successive mountain ranges.
    let streak = (u * 9. + v * 29.).sin() + 0.5 * (u * 33. - v * 80.).cos() + (v * 117.).sin();
    if streak > 1.3 && (0.16..0.69).contains(&v) {
        sky = mix(sky, [255., 157., 110.], 0.38);
    }
    for (i, col) in [[191., 114., 107.], [123., 81., 105.], [56., 54., 85.]]
        .into_iter()
        .enumerate()
    {
        let k = i as f64;
        let a = u + k * 1.6;
        let h = 0.105 - k * 0.145
            + 0.11 * (a * 6.).sin()
            + 0.046 * (a * 15.).sin()
            + 0.024 * (a * 39.).cos()
            + 0.009 * (a * 119.).sin();
        if v < h {
            sky = mix(col, [247., 143., 95.], (h - v) * 0.45);
        }
    }
    sky.map(|c| c as u8)
}
use crate::props::city::flood;
#[derive(Clone, Copy)]
pub struct Weather<'a> {
    pub eruption: Option<&'a Eruption>,
    pub flood: Option<&'a std::sync::Arc<flood::Sheet>>,
}

pub struct Atmosphere {
    flood: Option<flood::View>,
    map: Sky,
    skies: Vec<([u8; 3], [u8; 3])>,
    rgba: Vec<u8>,
    shade: u8,
    ash: Option<ash::Clouds>,
    sea: Option<crate::props::city::Sea>,
}

fn shade(tick: usize) -> u8 {
    tick.min(END.saturating_sub(tick)).min(96).div_ceil(4) as u8
}

impl Atmosphere {
    fn update(&mut self, r: &mut SceneRenderer, event: Option<&Eruption>) -> f32 {
        if let Some(e) = event {
            self.ash
                .get_or_insert_with(|| ash::Clouds::new(r))
                .draw(r, e);
        } else if let Some(mut ash) = self.ash.take() {
            ash.clear(r);
        }
        let level = event.map_or(0, |e| shade(e.tick));
        if self.shade != level {
            self.shade = level;
            if let Some(sea) = &self.sea {
                sea.tint(r, f64::from(level) / 24.);
            }
            for ((pixel, rgba), &(day, red)) in self
                .map
                .pixels
                .iter_mut()
                .zip(self.rgba.as_chunks_mut::<4>().0)
                .zip(&self.skies)
            {
                let t = u16::from(level);
                let [r, g, b] = std::array::from_fn(|i| {
                    ((u16::from(day[i]) * (24 - t) + u16::from(red[i]) * t) / 24) as u8
                });
                *pixel = i32::from_be_bytes([0, r, g, b]);
                rgba[..3].copy_from_slice(&[r, g, b]);
            }
            r.set_sky_panorama(&self.rgba, (self.map.xsiz + 1) as u32, self.map.ysiz as u32);
        }
        f32::from(level) / 24.
    }
}

pub fn setup(renderer: &mut SceneRenderer, location: crate::play::Location) -> Atmosphere {
    let mut skies = Vec::new();
    let panorama = if location == crate::play::Location::Dune {
        crate::props::city::desert
    } else if location.urban() {
        crate::props::city::panorama
    } else {
        skyline
    };
    let (w, h) = (512, 1024);
    let mut pixels = Vec::new();
    let mut rgba = Vec::new();
    for y in 0..h {
        let u = TAU * (f64::from(y) / f64::from(h) - 0.5);
        for x in 0..w {
            let v = PI * (0.5 - f64::from(x) / f64::from(w));
            let [r, g, b] = panorama(u, v);
            if location == crate::play::Location::City {
                skies.push(([r, g, b], crate::props::city::ash_sky(u, v, [r, g, b])));
            }
            pixels.push(i32::from_be_bytes([0, r, g, b]));
            rgba.extend([r, g, b, 255]);
        }
    }
    renderer.set_sky_panorama(&rgba, w, h);
    renderer.define_material(1, Material::glow(175));
    renderer.define_material(2, Material::alpha_blend(155));
    renderer.set_terrain_materials(&[(paint(EMBER).rgb_part(), 1), (paint(JADE).rgb_part(), 1)]);
    Atmosphere {
        map: Sky::from_pixels(pixels, w, h),
        skies,
        rgba,
        shade: 0,
        ash: None,
        flood: None,
        sea: matches!(
            location,
            crate::play::Location::City | crate::play::Location::Flood
        )
        .then(|| crate::props::city::Sea::new(renderer)),
    }
}

fn lamp(position: [f32; 3], color: [f32; 3], radius: f32, intensity: f32) -> PointLight {
    PointLight {
        position,
        color,
        radius,
        intensity,
        casts_shadow: false,
    }
}

pub(crate) fn point_lights<'a>(
    scene: &roxlap_scene::Scene,
    temple: bool,
    out: &'a mut [PointLight; 11],
) -> &'a [PointLight] {
    let amber = [1., 0.43, 0.12];
    let aqua = [0.1, 0.95, 0.89];
    if temple {
        let ambient = [
            lamp([-61., -33., 59.], amber, 45., 2.3),
            lamp([-61., 33., 59.], amber, 45., 2.3),
            lamp([-45., 0., 30.], amber, 43., 2.),
            lamp([-46., 0., 109.], aqua, 41., 1.7),
            lamp([-60., 0., 147.], amber, 46., 1.8),
            lamp([6., -53., 101.], aqua, 69., 1.7),
            lamp([6., 53., 101.], aqua, 69., 1.7),
        ];
        let g = scene.grids().next().unwrap().1;
        let mut count = ambient.len();
        out[..count].copy_from_slice(&ambient);
        for bowl in crate::props::cascade::BRAZIERS {
            if g.voxel_solid(bowl) && g.voxel_solid(bowl - glam::IVec3::Z) {
                out[count] = lamp(bowl.as_vec3().to_array(), amber, 46., 2.6);
                count += 1;
            }
        }
        &out[..count]
    } else {
        out[..9].copy_from_slice(&[
            lamp([-61., -22., 114.], amber, 43., 2.),
            lamp([-61., 22., 114.], amber, 43., 2.),
            lamp([50., -22., 114.], amber, 43., 2.),
            lamp([50., 22., 114.], amber, 43., 2.),
            lamp([72., 0., 75.], amber, 75., 2.8),
            lamp([77., 0., 131.], aqua, 47., 1.7),
            lamp([-99., -39., 135.], aqua, 47., 1.8),
            lamp([-105., 39., 126.], amber, 54., 1.14),
            lamp([140., 0., 120.], amber, 54., 1.4),
        ]);
        &out[..9]
    }
}

pub fn render(
    renderer: &mut SceneRenderer,
    sky: &mut Atmosphere,
    scene: &mut roxlap_scene::Scene,
    location: crate::play::Location,
    camera: &Camera,
    shadows: bool,
    weather: Weather<'_>,
) {
    let event = weather.eruption;
    let (w, h) = renderer.logical_dims();
    let mut settings =
        OpticastSettings::for_oracle_framebuffer(w, h).with_fov_y(64_f32.to_radians());
    // The CPU scan must reach the far cliffs from the offshore cameras.
    // Water sprites use a separate depth pass and otherwise show through.
    if location.urban() && renderer.backend() == roxlap_render::Backend::Cpu {
        settings.max_scan_dist = 2304;
    }
    let mut frame = FrameParams::new(&settings);
    let heat = sky.update(renderer, event);
    frame.sky = Some(&sky.map);
    frame.sky_color = Rgb(0xfc_ba_8a);
    frame.treat_z_max_as_air = !location.solidity().bedrock_blocks;
    let temple = location == crate::play::Location::Temple;
    let mut lights = [PointLight::default(); 11];
    frame.lights = Some(if location.urban() {
        LightRig {
            sun: Some(DirectionalLight {
                direction: [0.6, 0.5, 0.9],
                color: [1., 0.9 - 0.46 * heat, 0.73 - 0.53 * heat],
                intensity: 0.78,
                casts_shadow: shadows,
            }),
            ambient: [0.52 - 0.05 * heat, 0.59 - 0.305 * heat, 0.69 - 0.38 * heat],
            points: if let Some(e) = event {
                lights[0] = lamp(
                    VENT.as_vec3().to_array(),
                    [1., 0.19, 0.02],
                    205.,
                    (4.5 + (e.tick as f32 * 0.24).sin()) * heat,
                );
                &lights[..1]
            } else {
                &[]
            },
            shadow_strength: 0.85,
            ..Default::default()
        }
    } else {
        LightRig {
            sun: Some(DirectionalLight {
                direction: if temple {
                    [0.67, 0.84, 0.64]
                } else {
                    [-0.86, 0.8, 0.67]
                },
                color: [1., 0.68, 0.37],
                intensity: if temple { 1.48 } else { 2.03 },
                casts_shadow: shadows,
            }),
            ambient: [0.51, 0.50, 0.64],
            points: point_lights(scene, temple, &mut lights),
            shadow_strength: 0.94,
            ..Default::default()
        }
    });
    if let Some(sheet) = weather.flood
        && let Some(water) = sky
            .flood
            .get_or_insert_with(|| flood::View::new(renderer))
            .project(renderer, sheet, camera.pos)
    {
        water.light(&mut frame);
    }
    renderer.render(scene, camera, &frame);
    if let Some(ash) = &sky.ash {
        ash.draw_surge(renderer, camera);
    }
}

/// World-space UI data from the same step as the rendered poses.
pub struct Hud {
    pub camera: Camera,
    pub eruption: Option<Eruption>,
    location: crate::play::Location,
    editing: bool,
    swimming: bool,
    brush: i32,
    release: bool,
    target: Option<crate::quarry::Selection>,
    held: Option<glam::DVec3>,
    aimed: Option<crate::props::Kind>,
    title: Option<String>,
    pub foundation: Option<(roxlap_scene::GridId, i32)>,
    gauges: Vec<(glam::DVec3, f64, f64)>,
}

impl Hud {
    pub fn read(p: &Playground) -> Self {
        let target = p.editing.then(|| p.selection()).flatten();
        let held = p.drag_point();
        let aimed = (!p.editing && held.is_none()).then(|| p.aimed()).flatten();
        let mut gauges = Vec::new();
        let title = p
            .arcade
            .as_ref()
            .map(|arcade| {
                let posts = arcade.columns().filter(|(at, b)| {
                    b.utilization >= 1. || b.damage() > 0. || (p.colonnade() && at.y > 60.)
                });
                gauges.extend(
                    arcade
                        .piers()
                        .chain(posts)
                        .chain(arcade.gate_piers().filter(|(_, b)| {
                            p.experiment == crate::play::Experiment::Gate
                                || b.utilization >= 1.
                                || b.damage() > 0.
                        }))
                        .map(|(at, b)| (at, b.utilization, b.damage())),
                );
                structure_title(p, arcade)
            })
            .or_else(|| p.city.as_ref().map(crate::props::city::City::title))
            .or_else(|| p.port.as_ref().map(crate::props::city::flood::Port::title));
        Self {
            camera: p.camera(),
            eruption: p.eruption(),
            location: p.location,
            editing: p.editing,
            swimming: p.swimming(),
            brush: p.brush,
            release: p.can_release(),
            target,
            held,
            aimed,
            title,
            foundation: p
                .arcade
                .as_ref()
                .and_then(crate::props::cascade::Arcade::foundation),
            gauges,
        }
    }
}

fn outline(
    renderer: &SceneRenderer,
    p: &Hud,
    target: crate::quarry::Selection,
    pen: &egui::Painter,
    mint: Color32,
) {
    let corners = target.corners().map(|at| {
        renderer
            .project_point(&p.camera, at.as_vec3().to_array())
            .map(|(x, y)| Pos2::new(x, y))
    });
    if let [Some(a), Some(b), Some(c), Some(d)] = corners {
        pen.add(egui::Shape::closed_line(
            vec![a, b, c, d],
            Stroke::new(1.7, mint),
        ));
    }
}

fn drag_line(
    renderer: &SceneRenderer,
    p: &Hud,
    pen: &egui::Painter,
    point: glam::DVec3,
    center: Pos2,
    mint: Color32,
) {
    if let Some((x, y)) = renderer.project_point(&p.camera, point.as_vec3().to_array()) {
        let at = Pos2::new(x, y);
        pen.line_segment([center, at], Stroke::new(1.5, mint));
        pen.circle_filled(at, 3., mint);
    }
}

fn aqueduct_title(count: usize) -> String {
    if count == 0 {
        "Solar Aqueduct     •     All piers broken     R  Reset".into()
    } else {
        let noun = if count == 1 { "pier" } else { "piers" };
        format!("Solar Aqueduct     •     {count} {noun}     •     Peak stress")
    }
}

fn pier_gauges(pen: &egui::Painter, renderer: &SceneRenderer, p: &Hud, mint: Color32) {
    let mut previous: Option<Pos2> = None;
    for &(point, utilization, damage) in &p.gauges {
        let Some((x, y)) = renderer.project_point(&p.camera, point.as_vec3().to_array()) else {
            continue;
        };
        let at = Pos2::new(x, y);
        if previous.is_some_and(|last| last.distance(at) < 60.) {
            continue;
        }
        previous = Some(at);
        let color = if utilization > 1. {
            Color32::from_rgb(255, 118, 78)
        } else {
            mint
        };
        let rect = Rect::from_center_size(at, Vec2::new(54., 27.));
        pen.rect_filled(rect, 4., Color32::from_black_alpha(202));
        pen.text(
            at,
            Align2::CENTER_CENTER,
            format!("{:.0}%", utilization * 100.),
            FontId::monospace(14.),
            color,
        );
        if damage > 0. {
            let from = rect.left_bottom();
            pen.line_segment(
                [from, from + Vec2::new(rect.width() * damage as f32, 0.)],
                Stroke::new(3., color),
            );
        }
    }
}

fn structure_title(p: &Playground, arcade: &crate::props::cascade::Arcade) -> String {
    if let Some(w) = &p.water {
        let s = w.state();
        return format!(
            "Sun Dam    •    {} piers    •    {:.1}% downstream",
            arcade.standing(),
            100. * s.released as f64 / s.total.max(1) as f64
        );
    }
    if let Some(progress) = arcade.collapse_progress() {
        let state = match (progress, arcade.pending()) {
            (100, false) => "Court in ruins    •    R  Reset".to_owned(),
            (100, true) => "Foundation gone    •    Masonry falling".to_owned(),
            _ => format!("Foundation failure    •    {progress}%"),
        };
        format!(
            "{state}    •    {} columns    •    {} fragments",
            arcade.columns().count(),
            p.works.fragments()
        )
    } else if p.location == crate::play::Location::Temple {
        format!(
            "Court of the Sun    •    {}/3 galleries    •    {}/20 columns    •    {:.0} N    •    {} secondary hits",
            arcade.standing(),
            arcade.columns().count(),
            arcade.live_newtons(),
            p.works.secondary_hits()
        )
    } else {
        aqueduct_title(arcade.standing())
    }
}

pub fn overlay(
    ctx: &egui::Context,
    renderer: &mut SceneRenderer,
    p: &Hud,
    notice: Option<&str>,
    mouse: bool,
    size: [u32; 2],
) {
    let area = Rect::from_min_size(Pos2::ZERO, Vec2::new(size[0] as f32, size[1] as f32));
    ctx.begin_pass(egui::RawInput {
        screen_rect: Some(area),
        ..Default::default()
    });
    let pen = ctx.layer_painter(egui::LayerId::background());
    let ivory = Color32::from_rgb(255, 244, 215);
    let mint = Color32::from_rgb(117, 255, 215);
    let center = area.center();
    let target = p.target;
    let held = p.held;
    let aimed = p.aimed;
    let label = |at: Pos2, text: &str, color| {
        let galley = pen.layout_no_wrap(text.to_owned(), FontId::proportional(15.), color);
        let rect = Align2::CENTER_CENTER.anchor_size(at, galley.size());
        pen.rect_filled(
            rect.expand2(Vec2::new(13., 6.)),
            5.,
            Color32::from_black_alpha(182),
        );
        pen.galley(rect.min, galley, color);
    };
    if let Some(title) = &p.title {
        pier_gauges(&pen, renderer, p, mint);
        label(Pos2::new(center.x, area.top() + 30.), title, ivory);
    } else if p.release {
        label(
            Pos2::new(center.x, area.top() + 33.),
            "F    Release counterweight",
            ivory,
        );
    }
    let active = [target.is_some(), held.is_some(), aimed.is_some()].contains(&true);
    pen.circle_filled(center, 2., ivory);
    let rim = if active {
        mint
    } else {
        Color32::from_white_alpha(175)
    };
    pen.circle_stroke(center, 6., Stroke::new(1.6, rim));
    if let Some(target) = target {
        outline(renderer, p, target, &pen, mint);
    } else if let Some(point) = held {
        drag_line(renderer, p, &pen, point, center, mint);
    } else if let Some(kind) = aimed {
        let actions = actions(kind);
        label(
            center + Vec2::new(0., 34.),
            &format!("{}     {actions}", kind.name),
            mint,
        );
    }
    if let Some((y, text, color)) = save_hint(notice, mouse, area, mint, ivory) {
        label(Pos2::new(center.x, y), text, color);
    }
    let bottom = Pos2::new(center.x, area.bottom() - 29.);
    let (text, highlighted) = hint(p, target, mouse, area.width());
    label(bottom, &text, if highlighted { mint } else { ivory });
    let mut full = ctx.end_pass();
    let ppp = ctx.pixels_per_point();
    let jobs = ctx.tessellate(full.shapes, ppp);
    renderer.paint_egui(&jobs, &full.textures_delta, ppp);
    full.textures_delta.clear();
}

fn save_hint(
    notice: Option<&str>,
    mouse: bool,
    area: Rect,
    mint: Color32,
    ivory: Color32,
) -> Option<(f32, &str, Color32)> {
    if let Some(text) = notice {
        return Some((area.top() + 69., text, mint));
    }
    (!mouse).then_some((
        area.bottom() - 68.,
        "F5  Save     F9  Load     F10  Record",
        ivory,
    ))
}

fn actions(kind: crate::props::Kind) -> &'static str {
    if kind == crate::props::Kind::RAM {
        "Q  Pull ram     LMB  Drag     Shift + RMB  Heavy shot"
    } else if kind.fragile() {
        "RMB  Shoot     Shift + RMB  Heavy shot"
    } else {
        "Hold LMB  Drag     E  Push     Q  Pull"
    }
}

fn temple_hint(hanging: bool) -> &'static str {
    if hanging {
        "X  Collapse     B  Brackets     C  Column     G  Gate     F  Release weight     V  Edit     R  Reset     F3  Foundry"
    } else {
        "X  Collapse     B  Brackets     C  Column     G  Gate     V  Edit     R  Reset     F3  Foundry"
    }
}

fn hint(
    p: &Hud,
    target: Option<crate::quarry::Selection>,
    mouse: bool,
    width: f32,
) -> (String, bool) {
    if p.editing {
        let side = p.brush * 2 + 1;
        if p.location == crate::play::Location::Dune
            && matches!(target, Some(crate::quarry::Selection::Ground(..)))
        {
            return (
                "V  Exit edit     LMB  Scoop sand / cut stone     RMB  Pour saved sand".into(),
                true,
            );
        }
        let mode = if matches!(target, Some(crate::quarry::Selection::Ground(..))) {
            "LMB  Cut terrain"
        } else {
            "LMB  Carve     RMB  Build"
        };
        return (
            format!("V  Exit edit     {mode}     Wheel  Brush  {side} × {side}"),
            true,
        );
    }
    if p.held.is_some() {
        return ("Wheel  Distance      Release LMB  Drop".into(), true);
    }
    if p.swimming {
        return (
            "WASD  Swim    Ctrl  Dive    Space  Rise    X  Breach dam    R  Reset".into(),
            false,
        );
    }
    if p.location == crate::play::Location::Dune {
        return (
            "X  Wind on/off    C  Reverse    G  Open gate    B  Undermine    V  Dig    F8  Foundry"
                .into(),
            false,
        );
    }
    if p.location == crate::play::Location::Flood {
        return (
            "X  Breach dam    C / G  Towers    B  Undermine    V  Dig    R  Reset    F7  Foundry"
                .into(),
            false,
        );
    }
    if p.location == crate::play::Location::Breach {
        return (
            "B  Undermine    U  Well    J  Twin wells    V  Cut    R  Reset    F6  Foundry".into(),
            false,
        );
    }
    if p.location == crate::play::Location::Temple {
        return (temple_hint(p.release).into(), false);
    }
    if p.location == crate::play::Location::City {
        return (
            "B  Undermine     X  Erupt volcano     V  Edit     R  Reset     F4  Foundry".into(),
            false,
        );
    }
    (navigation(p, mouse, width).into(), false)
}

fn navigation(p: &Hud, mouse: bool, width: f32) -> &'static str {
    if p.title.is_some() {
        let text = if width <= 700. {
            "B  Notch     V  Cut     RMB  Shoot     R  Reset     F2  Foundry"
        } else {
            "B  Notch centre pier     V  Edit     Shift + RMB  Heavy shot     R  Reset     F2  Foundry     F3  Temple"
        };
        return text;
    }
    if width <= 700. {
        "WASD    LMB  Drag    RMB  Shoot    V  Edit    B  Blast    R    H"
    } else if mouse {
        "WASD  Walk     Space  Jump     LMB  Drag     RMB  Shoot     E / Q  Push / Pull     V  Edit     B  Blast     F3  Temple     F4  City     R  Reset     H  Hide"
    } else {
        "Click to look around       WASD  Walk       Arrows  Look       B  Blast       F2  Aqueduct       F3  Temple       F4  City       R  Reset       H  Hide"
    }
}

#[cfg(test)]
mod tests {
    use super::actions;
    use crate::props::Kind;

    #[test]
    fn city_hud_shows_wave_controls_and_the_seven_cell_brush() {
        use crate::play::{Location, Playground};
        let mut p = Playground::open(Location::City).unwrap();
        let hud = super::Hud::read(&p);
        assert!(
            super::hint(&hud, None, false, 640.)
                .0
                .contains("Erupt volcano")
        );
        assert!(hud.title.unwrap().contains("/23"));
        p.editing = true;
        p.scroll(-1.);
        assert_eq!(p.brush, 2);
        p.scroll(1.);
        let hud = super::Hud::read(&p);
        assert!(super::hint(&hud, None, true, 640.).0.contains("7 × 7"));
    }

    #[test]
    fn court_controls_and_gauges_follow_the_scene() {
        use crate::play::{Location, Playground};
        let p = Playground::open(Location::Temple).unwrap();
        let title = super::structure_title(&p, p.arcade.as_ref().unwrap());
        assert!(
            title.contains("20/20 columns")
                && title.contains("3/3 galleries")
                && title.contains("0 N")
        );
        assert!(
            super::hint(&super::Hud::read(&p), None, false, 1088.)
                .0
                .contains("Release weight")
        );
        assert!(!super::temple_hint(false).contains("Release weight"));
        assert!(super::aqueduct_title(0).contains("Reset"));
        assert!(super::aqueduct_title(1).contains("pier"));
        assert!(super::aqueduct_title(7).contains("piers"));
    }

    #[test]
    fn hints_distinguish_the_ram_the_targets_and_ordinary_props() {
        assert!(actions(Kind::RAM).contains("Pull ram"));
        assert!(actions(Kind::STONE).contains("Heavy shot"));
        assert!(actions(Kind::CARGO).contains("Drag"));
    }
}
