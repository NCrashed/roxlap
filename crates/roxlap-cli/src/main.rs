//! roxlap-cli — asset tool for the roxlap voxel engine.
//!
//! Subcommands:
//!
//! - `info <file>` — identify + summarise any roxlap-readable asset
//!   (`.vox`, `.kv6`, `.kvx`, `.vxl`, `.kfa`, `.rvc`, `.rkc`, scene
//!   snapshots). Detection is magic-based, except for `.kvx`, which has
//!   no magic and goes by extension.
//! - `vox2kv6 <in.vox> <out.kv6>` — MagicaVoxel → kv6 sprite model(s).
//!   A multi-model file writes `out_0.kv6`, `out_1.kv6`, ….
//! - `vox2rvc <in.vox> <out.rvc> [frame_ms]` — MagicaVoxel models as
//!   the frames of one animated voxel clip (all models must share one
//!   size; default 80 ms per frame, looping).
//! - `kv62vox <in.kv6> <out.vox>` — the reverse trip: a kv6 sprite
//!   back into a MagicaVoxel file (exact for ≤ 255 distinct colours,
//!   palette-quantised beyond; the kv6 pivot is lost — `.vox` has no
//!   pivot).
//! - `gif2rvc <in.gif> <out.rvc> [thickness]` — animated GIF →
//!   billboard voxel clip (Doom-style flat slabs; default thickness 1).
//! - `png2rvc <in.png> <out.rvc> [thickness]` — APNG (or a single
//!   still PNG) → billboard voxel clip. For a numbered frame
//!   sequence, pass the frames then the output:
//!   `png2rvc <f0.png> <f1.png> … <out.rvc>` (100 ms per frame).
//! - `chunks <snapshot> <grid>` — list a snapshot grid's resident
//!   chunks with their edit versions (`grid` = the raw id `info`
//!   prints).
//! - `extract <snapshot> <grid> <chx,chy,chz> <out.(vxl|kv6|vox)>` —
//!   pull one chunk out of a scene snapshot: as a raw `.vxl` world,
//!   a `.kv6` model, or a MagicaVoxel `.vox` (open a player-carved
//!   chunk in the editor). The voxlap bedrock placeholder plane
//!   (chunk-local z = 255) is dropped from `.kv6`/`.vox` — it's
//!   format bookkeeping, not content — and kept in `.vxl`.
//!
//! Exit codes: `0` ok, `1` operation failed, `2` usage error.

mod convert;
#[cfg(test)]
mod fixtures;
mod info;
mod snapshot;

use std::ffi::OsString;
use std::fmt::Display;
use std::io::{ErrorKind, Write as _};
use std::path::Path;
use std::process::ExitCode;

use convert::{gif2rvc, kv62vox, png2rvc_apng, png2rvc_frames, vox2kv6, vox2rvc};
use info::info;
use snapshot::{extract, list_chunks, parse_chunk_idx};

const USAGE: &str = "\
Usage:
  roxlap-cli info <file>
  roxlap-cli vox2kv6 <in.vox> <out.kv6>
  roxlap-cli vox2rvc <in.vox> <out.rvc> [frame_ms]
  roxlap-cli kv62vox <in.kv6> <out.vox>
  roxlap-cli gif2rvc <in.gif> <out.rvc> [thickness]
  roxlap-cli png2rvc <in.(a)png> <out.rvc> [thickness]
  roxlap-cli png2rvc <frame0.png> <frame1.png> … <out.rvc>
  roxlap-cli chunks <snapshot> <grid>
  roxlap-cli extract <snapshot> <grid> <chx,chy,chz> <out.(vxl|kv6|vox)>
";

/// Default `vox2rvc` frame duration, in ms.
const DEFAULT_FRAME_MS: u32 = 80;

enum Error {
    /// The arguments make no sense; the usage text is shown too.
    Usage(String),
    /// The operation itself failed.
    Failed(String),
}

impl From<String> for Error {
    fn from(message: String) -> Self {
        Self::Failed(message)
    }
}

fn main() -> ExitCode {
    // Not `env::args`, which panics on file names that aren't UTF-8.
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let args: Vec<&Path> = args.iter().map(Path::new).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(Error::Failed(e)) => {
            eprintln!("roxlap-cli: {e}");
            ExitCode::FAILURE
        }
        Err(Error::Usage(problem)) => {
            eprint!("roxlap-cli: {problem}\n\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn run(args: &[&Path]) -> Result<(), Error> {
    let Some((command, args)) = args.split_first() else {
        return Err(Error::Usage("expected a subcommand".to_string()));
    };
    let command = command.to_string_lossy();
    match (&*command, args) {
        ("help" | "--help" | "-h", _) => print(USAGE)?,
        ("info", [path]) => info(path)?,
        ("vox2kv6", [input, output]) => {
            check_output(&[input], output)?;
            vox2kv6(input, output)?;
        }
        ("vox2rvc", [input, output, ms @ ..]) if ms.len() < 2 => {
            check_output(&[input], output)?;
            vox2rvc(input, output, positive("frame_ms", ms, DEFAULT_FRAME_MS)?)?;
        }
        ("kv62vox", [input, output]) => {
            check_output(&[input], output)?;
            kv62vox(input, output)?;
        }
        ("gif2rvc", [input, output, thickness @ ..]) if thickness.len() < 2 => {
            check_output(&[input], output)?;
            gif2rvc(input, output, positive("thickness", thickness, 1)?)?;
        }
        // Three arguments are `in out thickness` or `frame frame out`.
        // Only the first form has a number or a stray word after an `.rvc`.
        ("png2rvc", [input, output, thickness @ ..])
            if thickness.is_empty()
                || thickness.len() == 1
                    && (is_integer(thickness[0])
                        || extension(output).as_deref() == Some("rvc")) =>
        {
            check_output(&[input], output)?;
            png2rvc_apng(input, output, positive("thickness", thickness, 1)?)?;
        }
        ("png2rvc", [frames @ .., output]) if frames.len() > 1 => {
            check_output(frames, output)?;
            png2rvc_frames(frames, output)?;
        }
        ("chunks", [snapshot, grid]) => list_chunks(snapshot, grid_id(grid)?)?,
        ("extract", [snapshot, grid, chunk, output]) => {
            let grid = grid_id(grid)?;
            let index = chunk.to_str().and_then(parse_chunk_idx).ok_or_else(|| {
                Error::Usage(format!(
                    "chunk must be three comma-separated integers (chx,chy,chz), got {:?}",
                    chunk.to_string_lossy()
                ))
            })?;
            check_output(&[snapshot], output)?;
            extract(snapshot, grid, index, output)?;
        }
        (
            "info" | "vox2kv6" | "vox2rvc" | "kv62vox" | "gif2rvc" | "png2rvc" | "chunks"
            | "extract",
            _,
        ) => {
            return Err(Error::Usage(format!(
                "wrong number of arguments for {command}"
            )));
        }
        _ => return Err(Error::Usage(format!("unknown subcommand {command:?}"))),
    }
    Ok(())
}

fn is_integer(arg: &Path) -> bool {
    arg.to_str().is_some_and(|s| s.parse::<i64>().is_ok())
}

/// An optional trailing argument that must be a positive integer.
fn positive(name: &str, arg: &[&Path], default: u32) -> Result<u32, Error> {
    let Some(arg) = arg.first() else {
        return Ok(default);
    };
    arg.to_str()
        .and_then(|s| s.parse().ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            Error::Usage(format!(
                "{name} must be a positive integer, got {:?}",
                arg.to_string_lossy()
            ))
        })
}

fn grid_id(arg: &Path) -> Result<u32, Error> {
    arg.to_str().and_then(|s| s.parse().ok()).ok_or_else(|| {
        Error::Usage(format!(
            "grid must be the raw integer id, got {:?}",
            arg.to_string_lossy()
        ))
    })
}

/// Refuse an output that is an input or has the same format. `png2rvc *.png`
/// without an output name would otherwise overwrite the last frame.
fn check_output(inputs: &[&Path], output: &Path) -> Result<(), Error> {
    let format = |path| match extension(path) {
        Some(ext) if ext == "apng" => Some("png".to_string()),
        ext => ext,
    };
    let output_format = format(output);
    let problem = if inputs.iter().any(|input| is_same_file(input, output)) {
        "is also an input"
    } else if output_format.is_some() && inputs.iter().any(|i| format(i) == output_format) {
        "has the same format as the input"
    } else {
        return Ok(());
    };
    Err(Error::Usage(format!(
        "the output {} {problem}",
        output.display()
    )))
}

/// Whether both names lead to one file, also through links. Not the case for
/// an output that doesn't exist yet.
fn is_same_file(a: &Path, b: &Path) -> bool {
    same_file::is_same_file(a, b).unwrap_or(false)
}

/// The lowercase file extension.
fn extension(path: &Path) -> Option<String> {
    Some(path.extension()?.to_str()?.to_ascii_lowercase())
}

/// Print to stdout. A reader that stops early (`| head`) is not an error.
fn print(text: &str) -> Result<(), String> {
    match std::io::stdout().write_all(text.as_bytes()) {
        Err(e) if e.kind() != ErrorKind::BrokenPipe => Err(format!("writing to stdout: {e}")),
        _ => Ok(()),
    }
}

/// Put the file name in front of an error.
fn in_file<E: Display>(path: &Path) -> impl Fn(E) -> String {
    move |e| format!("{}: {e}", path.display())
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    std::fs::write(path, bytes).map_err(|e| format!("writing {}: {e}", path.display()))?;
    print(&format!(
        "wrote {} ({} bytes)\n",
        path.display(),
        bytes.len()
    ))
}
