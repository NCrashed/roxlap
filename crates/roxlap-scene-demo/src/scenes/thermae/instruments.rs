//! Keep the moving linkages visible between the two readouts.
use super::{
    DemoScene, Phase, Steam, Thermae,
    bath::{Bath, LEFT, RIGHT, cell},
    plant::{Bench, MELT, Mode},
};
use egui::{Align2, Color32 as Color, FontId, Id, LayerId, Order, Rect, pos2, vec2};
use std::f64::consts::TAU;

const BRASS: Color = Color::from_rgb(255, 195, 102);
const AQUA: Color = Color::from_rgb(108, 235, 236);
const LIGHT: Color = Color::from_rgb(245, 242, 219);
const MUTED: Color = Color::from_rgb(171, 195, 196);

type Meters = [(&'static str, Color, String); 6];

fn stirling(b: &Bench) -> Meters {
    let c = b.cycle();
    [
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
    ]
}

fn performance(b: &Bench) -> String {
    let c = b.cycle();
    match b.mode {
        Mode::Cool => b
            .cooling
            .cop()
            .map_or_else(|| "COP --".into(), |v| format!("COP {v:.2}")),
        Mode::Heat if b.speed > 0. && c.work_j() > 0. => {
            format!("Cycle {:.2}%", 100. * c.work_j() / c.hot_j())
        }
        _ => String::new(),
    }
}

fn steam(s: &Steam) -> Meters {
    let p = &s.pump;
    let last = |f: fn(roxlap_fluids::Stroke) -> String| s.last.map_or_else(|| "--".into(), f);
    [
        (
            "BOILER",
            BRASS,
            format!("{:.1} °C", p.boiler_kelvin() - MELT),
        ),
        (
            "CYLINDER",
            LIGHT,
            format!("{:.1} kPa", p.pressure_pa() / 1000.),
        ),
        ("LOAD", AQUA, format!("{} kPa", p.load_pa / 1000)),
        ("LAST HEAT", BRASS, last(|r| format!("{:.0} J", r.heat_j))),
        ("LAST WORK", AQUA, last(|r| format!("{:.1} J", r.useful_j))),
        (
            "LAST EFF.",
            LIGHT,
            last(|r| format!("{:.2}%", 100. * r.efficiency())),
        ),
    ]
}

fn pump_state(s: &Steam) -> (&'static str, Color, String) {
    let p = &s.pump;
    let valve = |on| if on { "on" } else { "off" };
    let status = format!("H {}  I {}", valve(p.firing), valve(p.spraying));
    (if p.held { "LOCKED" } else { phase_name(s) }, AQUA, status)
}

fn phase_name(s: &Steam) -> &'static str {
    match s.pump.phase() {
        Phase::Boiler => "BOILER",
        Phase::Return => "RETURN",
        Phase::Inject => "INJECT",
        Phase::Power if s.stalled => "STALL",
        Phase::Power => "PUMP",
    }
}

fn water(b: &Bath) -> Meters {
    let volumes = |n| n as f64 / f64::from(roxlap_fluids::flow::FULL);
    [
        ("CISTERN", AQUA, format!("{:.2}", b.level(-17))),
        ("LEFT", AQUA, format!("{:.2}", b.level(LEFT))),
        ("RIGHT", AQUA, format!("{:.2}", b.level(RIGHT))),
        (
            "VAPOUR",
            LIGHT,
            format!("{:.2}", volumes(b.inventory.steam)),
        ),
        (
            "H2O TOTAL",
            LIGHT,
            format!("{:.1}", volumes(b.water_total())),
        ),
        ("FACES", BRASS, b.stats.faces.to_string()),
    ]
}

fn water_state(b: &Bath) -> (&'static str, Color, String) {
    let valve = |v| if v { "+" } else { "-" };
    let state = format!(
        "G{} V{} U{} H{} C{} F{}",
        valve(b.gate()),
        valve(b.valve()),
        valve(b.pump),
        valve(b.fire),
        valve(b.cool),
        valve(b.flue())
    );
    let mode = if b.fire && !b.burning() {
        "SPENT"
    } else {
        "WATER"
    };
    (mode, AQUA, state)
}

fn header(scene: &Thermae) -> (&'static str, Color, String) {
    if let Some(b) = scene.bath() {
        return water_state(b);
    }
    if let Some(s) = &scene.steam {
        return pump_state(s);
    }
    let b = &scene.bench;
    let (mode, tint) = match b.mode {
        Mode::Heat => ("ENGINE", BRASS),
        Mode::Coast => ("COAST", LIGHT),
        Mode::Cool => ("COOLER", AQUA),
    };
    (if b.brake { "BRAKE" } else { mode }, tint, performance(b))
}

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
    let (mode, tint, performance) = header(scene);
    let state = if scene.paused { "PAUSED" } else { mode };
    let width = area.width();
    let header = Rect::from_min_size(area.min + vec2(9., 9.), vec2(450., 31.) * scale);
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
    text(x + 290. * scale, y, 13., tint, &performance);
    if let Some(super::Equipment::Water(w)) = &scene.parts {
        let strip = header.translate(vec2(0., 34.) * scale);
        p.rect_filled(strip, 5., dark);
        let b = &w.bath;
        let water = b
            .world
            .temperature_c(cell(-17, 0, 9))
            .map_or_else(|| "dry".into(), |t| format!("{t:.0}°C"));
        let last = w.notice().map_or_else(
            || {
                format!(
                    "Rain {:.1}",
                    b.drops as f64 / f64::from(roxlap_fluids::flow::FULL)
                )
            },
            str::to_owned,
        );
        let y = strip.center().y;
        text(
            x,
            y,
            13.,
            BRASS,
            &format!("Firebox {:.0}°C", b.hot.temperature_c()),
        );
        text(x + 117. * scale, y, 13., LIGHT, &format!("Base {water}"));
        text(
            x + 223. * scale,
            y,
            13.,
            AQUA,
            &format!("Fins {:.0}°C", b.roof.temperature_c()),
        );
        text(x + 330. * scale, y, 13., LIGHT, &last);
    }
    let top = area.bottom() - 80. * scale;
    p.rect_filled(
        Rect::from_min_max(pos2(area.left(), top), area.max),
        0.,
        dark,
    );
    let metrics = match (scene.bath(), &scene.steam) {
        (Some(b), _) => water(b),
        (_, Some(s)) => steam(s),
        _ => stirling(&scene.bench),
    };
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
