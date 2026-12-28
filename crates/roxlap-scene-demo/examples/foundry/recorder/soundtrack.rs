//! The master tap is independent of the microphone and the desktop mixer.
//! Stream it to a temporary file at device rate. FFmpeg resamples on mux.
use std::{
    fs::File,
    io::{self, BufWriter, Write},
    path::Path,
};

#[cfg(feature = "foundry-audio")]
pub type Input = Option<roxlap_audio::MixCapture>;
#[cfg(not(feature = "foundry-audio"))]
pub type Input = Option<std::convert::Infallible>;

pub(super) struct Track {
    #[cfg(feature = "foundry-audio")]
    input: Input,
    out: Option<BufWriter<File>>,
    rate: Option<u32>,
    #[cfg(feature = "foundry-audio")]
    at: u64,
}

impl Track {
    pub fn new(path: &Path, input: Input) -> io::Result<Self> {
        let out = input
            .as_ref()
            .map(|_| File::create(path).map(BufWriter::new))
            .transpose()?;
        Ok(Self {
            #[cfg(feature = "foundry-audio")]
            input,
            out,
            rate: None,
            #[cfg(feature = "foundry-audio")]
            at: 0,
        })
    }

    pub fn drain(&mut self) -> io::Result<()> {
        let Some(out) = &mut self.out else {
            return Ok(());
        };
        #[cfg(feature = "foundry-audio")]
        if let Some(input) = &mut self.input {
            while let Some(block) = input.pop() {
                if *self.rate.get_or_insert(block.sample_rate()) != block.sample_rate() {
                    return Err(io::Error::other("Audio output rate changed"));
                }
                self.at = write_block(out, self.at, block.position(), block.stereo())?;
            }
        }
        // Keep the sidecar current even if the next video write stalls.
        out.flush()
    }

    pub fn finish(mut self) -> io::Result<Option<u32>> {
        self.drain()?;
        Ok(self.rate)
    }
}

// A stalled encoder must not move later sounds forward.
#[cfg(feature = "foundry-audio")]
fn write_block(
    out: &mut impl Write,
    at: u64,
    position: u64,
    stereo: &[[f32; 2]],
) -> io::Result<u64> {
    if position > at {
        io::copy(
            &mut std::io::Read::take(io::repeat(0), (position - at) * 8),
            out,
        )?;
    }
    for sample in stereo.as_flattened() {
        out.write_all(&sample.to_le_bytes())?;
    }
    Ok(position + stereo.len() as u64)
}

#[cfg(all(test, feature = "foundry-audio"))]
#[test]
fn a_gap_preserves_the_following_stereo_samples() {
    let mut output = vec![];
    let at = write_block(&mut output, 0, 0, &[[1., -1.]]).unwrap();
    let end = write_block(&mut output, at, 3, &[[0.25, 0.75]]).unwrap();
    assert_eq!(end, 4);
    let expected: Vec<_> = [1_f32, -1., 0., 0., 0., 0., 0.25, 0.75]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert_eq!(output, expected);
}
