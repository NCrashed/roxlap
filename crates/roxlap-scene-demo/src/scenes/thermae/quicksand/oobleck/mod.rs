//! Compact starch bath shared by the impact and crossing trials.
mod bath;
mod show;
#[cfg(test)]
mod tests;

use super::{draw_panel, pit::Controls};
pub(super) use bath::Bath;
use bath::Command;
pub(super) use show::{Apparatus, build};

fn script(b: &mut Bath) -> Command {
    if b.tick == 210 {
        b.drop_pair();
    }
    let y = match b.tick {
        440..545 => -1.,
        590..640 | 885..1075 => 1.,
        _ => 0.,
    };
    Command {
        wish: [0., y],
        run: y != 0.,
        stomp: (640..708).contains(&b.tick),
    }
}

pub(super) fn step(b: &mut Bath, c: Controls, guided: bool) {
    let cmd = if guided {
        script(b)
    } else {
        Command {
            wish: c.wish,
            run: c.spread,
            stomp: c.struggle,
        }
    };
    b.step(cmd);
}

pub(super) fn hud(ctx: &egui::Context, b: &Bath, paused: bool, fps: f64, hint: &str) -> bool {
    let state = if paused {
        "PAUSED"
    } else if b.at(b.person.pos).is_none() {
        "DECK"
    } else if b.locked() > 0.2 {
        "BRACED"
    } else {
        "FLUID"
    };
    let title = format!(
        "OOBLECK   {state}    Lock {:.0}%    {fps:.0} fps",
        100. * b.locked()
    );
    let [gentle, fast] = b.depths().map(|d| d * 100.);
    let depth = format!(
        "cm    You {:.0}    Slow {gentle:.0}    Drop {fast:.0}",
        b.person.depth * 100.
    );
    draw_panel(ctx, &title, &depth, hint)
}
