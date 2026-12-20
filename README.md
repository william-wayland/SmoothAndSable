> [!IMPORTANT]
> This was entirely written by AI. I've looked over the code, but it's slop through-and-through. 

# Sable – Smooth Character Animations

Sable's characters animate in a stop-motion style: many clips hold each bone pose
for 2–4 samples, so bodies update at ~8–15 fps regardless of the game's framerate.
The holds are baked into the animation data, not enforced by code.

This tool re-interpolates the held frames (monotone cubic through the original key
poses) and patches the game's Addressables bundles in place, keeping backups.
Patched files: the Addressables bundles under `StreamingAssets/aa/` and
`Sable_Data/data.unity3d`, whose built-in resources hold separate copies of many
clips (e.g. the gestures in the clothing-menu preview).
Both Unity clip storage formats are handled: dense samples and per-frame
keyframed (streamed) curves, which is how e.g. the climbing clips are stored.

**This repository contains no game assets.** The tool reads and modifies your own
local copy of the game.

## Setup

Place this folder inside the Sable install directory (next to `Sable_Data/`), then:

```sh
pip install --target lib -r requirements.txt
```

## Usage

```sh
python3 smooth_anims.py report    # preview, writes nothing
python3 smooth_anims.py patch     # back up originals and patch
python3 smooth_anims.py status
python3 smooth_anims.py restore   # put the originals back
```

Options: `--max-hold N` (longest hold treated as stop-motion, default 4),
`--include REGEX` (only clips whose name matches), `--exclude REGEX`
(skip matching clips), `--game PATH`.

A game update or Steam "Verify integrity of game files" reverts the patch; run
`patch` again afterwards.
