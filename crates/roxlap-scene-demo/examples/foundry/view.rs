//! Sunset panorama, furnace lights and a minimal interaction reticle.
use crate::{
    architecture::{EMBER, JADE, paint},
    play::Playground,
};
use egui::{Align2, Color32, FontId, Pos2, Rect, Stroke, Vec2};
use roxlap_core::{opticast::OpticastSettings, sky::Sky};
use roxlap_render::{
    DirectionalLight, FrameParams, LightRig, Material, PointLight, Rgb, SceneRenderer,
};
use std::f64::consts::{PI, TAU};

fn mix(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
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
pub fn setup(renderer: &mut SceneRenderer) -> Sky {
    let (w, h) = (512, 1024);
    let mut pixels = Vec::new();
    let mut rgba = Vec::new();
    for y in 0..h {
        let u = TAU * (f64::from(y) / f64::from(h) - 0.5);
        for x in 0..w {
            let v = PI * (0.5 - f64::from(x) / f64::from(w));
            let [r, g, b] = skyline(u, v);
            pixels.push(i32::from_be_bytes([0, r, g, b]));
            rgba.extend([r, g, b, 255]);
        }
    }
    renderer.set_sky_panorama(&rgba, w, h);
    renderer.define_material(1, Material::glow(175));
    renderer.define_material(2, Material::alpha_blend(155));
    renderer.set_terrain_materials(&[(paint(EMBER).rgb_part(), 1), (paint(JADE).rgb_part(), 1)]);
    Sky::from_pixels(pixels, w, h)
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

pub fn render(renderer: &mut SceneRenderer, sky: &Sky, p: &mut Playground, shadows: bool) {
    let (w, h) = renderer.logical_dims();
    let settings = OpticastSettings::for_oracle_framebuffer(w, h).with_fov_y(64_f32.to_radians());
    let mut frame = FrameParams::new(&settings);
    frame.sky = Some(sky);
    frame.sky_color = Rgb(0xfc_ba_8a);
    frame.treat_z_max_as_air = true;
    let amber = [1., 0.43, 0.12];
    let aqua = [0.1, 0.95, 0.89];
    let lights = [
        lamp([-61., -22., 114.], amber, 43., 2.),
        lamp([-61., 22., 114.], amber, 43., 2.),
        lamp([50., -22., 114.], amber, 43., 2.),
        lamp([50., 22., 114.], amber, 43., 2.),
        lamp([72., 0., 75.], amber, 75., 2.8),
        lamp([77., 0., 131.], aqua, 47., 1.7),
        lamp([-99., -39., 135.], aqua, 47., 1.8),
        lamp([-105., 39., 126.], amber, 54., 1.14),
        lamp([140., 0., 120.], amber, 54., 1.4),
    ];
    frame.lights = Some(LightRig {
        sun: Some(DirectionalLight {
            direction: [-0.86, 0.8, 0.67],
            color: [1., 0.68, 0.37],
            intensity: 2.03,
            casts_shadow: shadows,
        }),
        ambient: [0.51, 0.50, 0.64],
        points: &lights,
        shadow_strength: 0.94,
        ..Default::default()
    });
    let camera = p.camera();
    renderer.render(&mut p.scene, &camera, &frame);
}

fn outline(
    renderer: &SceneRenderer,
    p: &Playground,
    target: crate::quarry::Selection,
    pen: &egui::Painter,
    mint: Color32,
) {
    let corners = target.corners().map(|at| {
        renderer
            .project_point(&p.camera(), at.as_vec3().to_array())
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
    p: &Playground,
    pen: &egui::Painter,
    point: glam::DVec3,
    center: Pos2,
    mint: Color32,
) {
    if let Some((x, y)) = renderer.project_point(&p.camera(), point.as_vec3().to_array()) {
        let at = Pos2::new(x, y);
        pen.line_segment([center, at], Stroke::new(1.5, mint));
        pen.circle_filled(at, 3., mint);
    }
}

fn aqueduct_title(count: usize) -> String {
    if count == 0 {
        "Solar Aqueduct     •     Collapse complete     R  Reset".into()
    } else {
        let noun = if count == 1 { "pier" } else { "piers" };
        format!("Solar Aqueduct     •     {count} {noun}     •     Load / capacity")
    }
}

fn pier_gauges(
    pen: &egui::Painter,
    renderer: &SceneRenderer,
    p: &Playground,
    arcade: &crate::props::cascade::Arcade,
    mint: Color32,
) {
    let mut previous: Option<Pos2> = None;
    for (point, state) in arcade.piers() {
        let roxlap_physics::MemberState::Carrying {
            utilization,
            damage,
            ..
        } = state
        else {
            continue;
        };
        let Some((x, y)) = renderer.project_point(&p.camera(), point.as_vec3().to_array()) else {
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

pub fn overlay(
    ctx: &egui::Context,
    renderer: &mut SceneRenderer,
    p: &Playground,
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
    let target = p.editing.then(|| p.selection()).flatten();
    let held = p.drag_point();
    let aimed = (!p.editing && held.is_none()).then(|| p.aimed()).flatten();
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
    if let Some(arcade) = &p.arcade {
        pier_gauges(&pen, renderer, p, arcade, mint);
        let title = aqueduct_title(arcade.standing());
        label(Pos2::new(center.x, area.top() + 30.), &title, ivory);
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
    if p.can_release() {
        label(
            Pos2::new(center.x, area.top() + 33.),
            "F    Release counterweight",
            ivory,
        );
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

fn actions(kind: crate::props::Kind) -> &'static str {
    if kind == crate::props::Kind::RAM {
        "Q  Pull ram     LMB  Drag     Shift + RMB  Heavy shot"
    } else if kind.fragile() {
        "RMB  Shoot     Shift + RMB  Heavy shot"
    } else {
        "Hold LMB  Drag     E  Push     Q  Pull"
    }
}

fn hint(
    p: &Playground,
    target: Option<crate::quarry::Selection>,
    mouse: bool,
    width: f32,
) -> (String, bool) {
    if p.editing {
        let side = p.brush * 2 + 1;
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
    if p.drag_point().is_some() {
        return ("Wheel  Distance      Release LMB  Drop".into(), true);
    }
    if p.arcade.is_some() {
        let text = if width <= 700. {
            "B  Notch     V  Cut     RMB  Shoot     R  Reset     F2  Foundry"
        } else {
            "B  Notch centre pier     V  Edit     Shift + RMB  Heavy shot     R  Reset     F2  Foundry     H  Hide"
        };
        return (text.into(), false);
    }
    let text = if width <= 700. {
        "WASD    LMB  Drag    RMB  Shoot    V  Edit    B  Blast    R    H"
    } else if mouse {
        "WASD  Walk     Space  Jump     LMB  Drag     RMB  Shoot     E / Q  Push / Pull     V  Edit     B  Blast     R  Reset     H  Hide"
    } else {
        "Click to look around       WASD  Walk       Arrows  Look       B  Blast       F2  Aqueduct       R  Reset       H  Hide"
    };
    (text.into(), false)
}

#[cfg(test)]
mod tests {
    use super::actions;
    use crate::props::Kind;

    #[test]
    fn hints_distinguish_the_ram_the_targets_and_ordinary_props() {
        assert!(actions(Kind::RAM).contains("Pull ram"));
        assert!(actions(Kind::STONE).contains("Heavy shot"));
        assert!(actions(Kind::CARGO).contains("Drag"));
    }
}
