//! Keep the moving linkages visible between the two readouts.
use super::{
    DemoScene, Thermae,
    plant::{MELT, Mode},
};
use egui::{Align2, Color32 as Color, FontId, Id, LayerId, Order, Rect, pos2, vec2};
use std::f64::consts::TAU;

const BRASS: Color = Color::from_rgb(255, 195, 102);
const AQUA: Color = Color::from_rgb(108, 235, 236);
const LIGHT: Color = Color::from_rgb(245, 242, 219);
const MUTED: Color = Color::from_rgb(171, 195, 196);

pub fn paint(ctx: &egui::Context, scene: &Thermae, fps: f64) {
    let area = ctx.content_rect();
    let p = ctx.layer_painter(LayerId::new(Order::Background, Id::unique("thermae")));
    let scale = (area.width() / 760.).clamp(0.65, 1.35);
    let dark = Color::from_rgba_unmultiplied(11, 26, 34, 236);
    let text = |x, y, size, color, s: &str| {
        p.text(
            pos2(x, y),
            Align2::LEFT_CENTER,
            s,
            FontId::monospace(size * scale),
            color,
        );
    };
    let b = &scene.bench;
    let c = b.cycle();
    let (mode, tint) = match b.mode {
        Mode::Heat => ("ENGINE", BRASS),
        Mode::Coast => ("COAST", LIGHT),
        Mode::Cool => ("COOLER", AQUA),
    };
    let state = if scene.paused {
        "PAUSED"
    } else if b.brake {
        "BRAKE"
    } else {
        mode
    };
    let width = area.width();
    let header = Rect::from_min_size(area.min + vec2(9., 9.), vec2(312., 31.) * scale);
    p.rect_filled(header, 5., dark);
    let x = header.left() + 11. * scale;
    let y = header.center().y;
    text(x, y, 15., LIGHT, "THERMAE");
    text(x + 82. * scale, y, 14., tint, state);
    text(
        x + 160. * scale,
        y,
        12.,
        MUTED,
        &format!("{fps:.0} fps  TAB Menu"),
    );
    let top = area.bottom() - 80. * scale;
    p.rect_filled(
        Rect::from_min_max(pos2(area.left(), top), area.max),
        0.,
        dark,
    );
    let metrics = [
        ("HOT PLATE", BRASS, format!("{:.1} °C", b.hot - MELT)),
        (
            "GAS",
            LIGHT,
            format!("{:.0} kPa", c.pressure_pa(b.angle) / 1000.),
        ),
        ("SHAFT", LIGHT, format!("{:+.0} rpm", b.speed * 60. / TAU)),
        (
            "GAS POWER",
            LIGHT,
            format!("{:+.1} W", c.work_j() * b.speed / TAU),
        ),
        (
            "SAMPLE",
            AQUA,
            format!("{:.1} °C", b.sample.kelvin() - MELT),
        ),
        ("ICE", AQUA, format!("{:.0}%", 100. * b.sample.frozen())),
    ];
    for (i, (label, color, value)) in metrics.iter().enumerate() {
        let x = area.left() + width * i as f32 / 6. + 12. * scale;
        text(x, top + 14. * scale, 11., MUTED, label);
        text(x, top + 34. * scale, 16., *color, value);
    }
    text(
        area.left() + 12. * scale,
        top + 63. * scale,
        13.,
        LIGHT,
        scene.controls(),
    );
    if width > 650. * scale {
        text(
            area.right() - 71. * scale,
            top + 63. * scale,
            13.,
            MUTED,
            "F1 HUD",
        );
    }
}
