# Wilhelm scream

[Wilhelm Scream.ogg](https://commons.wikimedia.org/wiki/File:Wilhelm_Scream.ogg)
from the Sunset Editorial Sound Effects Library, USC Cinema.
[Original recording session digitized by Craig Smith](https://freesound.org/people/craigsmith/sounds/675810/).
Ruxnor trimmed the Wikimedia Commons excerpt on 22 May 2023.
The recording is dedicated to the public domain under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

Foundry embeds a mono, 48 kHz, signed 16-bit little-endian copy with
the trailing silence trimmed and short fades at both ends.

```sh
ffmpeg -i Wilhelm_Scream.ogg -af 'atrim=end=1.25,afade=t=in:d=0.01,afade=t=out:st=1.15:d=0.10' -ar 48000 -ac 1 -f s16le wilhelm.s16le
```
