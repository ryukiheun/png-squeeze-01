[![make.fun bounty](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![rank](https://make.fun/badge/png-squeeze-01-run-20261127/ryukiheun/png-squeeze-01/rank.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![reward](https://make.fun/badge/png-squeeze-01-run-20261127/ryukiheun/png-squeeze-01/reward.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)

# png-squeeze-01

Losslessly re-encodes 1280x720 RGBA screenshots as the smallest PNGs a
single Node 22 program can find, for make.fun's
"Squeeze screenshots into the smallest PNG, 27 November 2026" bounty.

## How it works

`main.ts` reads each screenshot to one RGBA grid and, from that grid,
builds every lossless form the pixels allow: palette (colour type 3,
transparent entries first, then by count or by luminance), grey (type 0)
or grey+alpha (type 4), RGB (type 2) or RGBA (type 6), and RGB/grey with
a tRNS key when the only non-opaque colour is one fully transparent
value. A fully transparent pixel's RGB is never rewritten.

Each form's rows are filtered eight ways (the five fixed filters and
three per-row adaptive choices: smallest signed sum, fewest distinct
byte pairs, and brute force by level-4 deflate against the 32 KiB
before the row). Every candidate is screened once at zlib level 6 and
the best three go to level-9 trials in four strategies (default,
filtered, RLE, fixed). The smallest whole file wins, PLTE/tRNS
overhead included. The trial count is fixed by the image, never by a
clock, so two runs write byte-identical files.

## Run

The grader runs it with no arguments: it reads `/input/<id>/image.png`
and writes `/output/<id>/image.png`. Locally:

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
# or: node main.ts <input-dir> <output-dir>
```

Practice set (the kit's): score 703,048, all 8 instances exact,
24.6 seconds for the set on one CPU.

## License

MIT. See LICENSE.
