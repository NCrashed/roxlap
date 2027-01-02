//! Compact starch bath shared by the impact and crossing trials.
mod bath;
mod show;
#[cfg(test)]
mod tests;

use super::{draw_panel, pit::Controls};
use bath::Command;
pub(super) use bath::{Bath, HIGH, LOW};
pub(super) use show::{Apparatus, build};

fn script(b: &mut Bath) -> Command {
    if b.ball.is_some() {
        return Command::default();
    }
    if b.tick == 1140 {
        b.drop_ball(HIGH);
    }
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
    if let Some(ball) = &b.ball {
        let phase = if paused {
            "PAUSED"
        } else if ball.volume() == 0 {
            "PUDDLE"
        } else if ball.at_rest() {
            "SOFTENING"
        } else if ball.velocity_m_s() > 0. {
            "REBOUND"
        } else {
            "FALL"
        };
        let title = format!(
            "OOBLECK   {phase}   Lock {:.0}%   {fps:.0} fps",
            100. * ball.locked()
        );
        let load = format!(
            "Gap {:.2} m    Speed {:+.1} m/s    Liquid {:.0}%",
            ball.clearance_m(),
            ball.velocity_m_s(),
            100. * (1. - b.solid_fraction())
        );
        return draw_panel(ctx, &title, &load, hint);
    }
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
