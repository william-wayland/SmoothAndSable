#!/usr/bin/env python3
"""
Sable - Smooth Character Animations
===================================

Sable's characters animate in a stop-motion style: in many clips (running,
jogging, walking, jumping, landing, NPC locomotion, ...) the bone poses are
*baked* holding the same pose for 2-4 samples ("on twos/threes"), so bodies
update at ~8-15 fps no matter how fast the game renders. There is no code-side
limit to switch off - the holds are in the animation data itself.

This tool rebuilds those held frames by interpolating between the original key
poses with a monotone cubic (PCHIP) curve, and writes the result back into the
game's Addressables asset bundles. Original key poses are preserved exactly;
only the in-between (held) samples change.

What is touched:
  * The dense sample block of AnimationClips, and streamed (keyframed) curves
    that are keyed on every frame (e.g. the climbing clips) - including curves
    with stepped tangents that snap between keys (e.g. the sprint).
  * Only pose curves: humanoid muscle/body curves and Transform
    position/rotation/scale/euler curves.
  * Only runs of identical samples no longer than --max-hold frames
    (longer runs are treated as deliberate stillness and kept still).

What is never touched:
  * Animator parameter curves (gameplay logic, e.g. the foot-phase curve that
    drives footsteps), material/visibility/blendshape/script curves, and
    sparsely keyed streamed curves.

Usage:
  python3 smooth_anims.py report      # show what would change, write nothing
  python3 smooth_anims.py patch       # back up originals and patch
  python3 smooth_anims.py restore     # put the original bundles back
  python3 smooth_anims.py status

Addressables CRC checking is disabled in Sable's catalog, so patched bundles
load normally. Steam "Verify integrity of game files" or a game update will
revert the patch; just run `patch` again afterwards.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))

try:
    import UnityPy  # noqa: E402
except ImportError:
    sys.exit("UnityPy is missing. Run:  pip install --target \"%s\" UnityPy" % os.path.join(HERE, "lib"))

DEFAULT_GAME = os.path.dirname(HERE)
BUNDLE_SUBDIR = os.path.join("Sable_Data", "StreamingAssets", "aa", "StandaloneWindows64")
BACKUP_DIR = os.path.join(HERE, "backup")
MANIFEST = os.path.join(BACKUP_DIR, "manifest.json")

# Bundles that can contain character AnimationClips (terrain bundles never do).
BUNDLE_PATTERN = re.compile(r"^(duplicateassetisolation|defaultlocalgroup_scenes|locationscenes|runtimesos)_.*\.bundle$")

TYPE_TRANSFORM, TYPE_ANIMATOR = 4, 95
CUSTOM_HUMANOID = 8
HOLD_FRACTION = 0.02    # a step < 2% of a curve's largest step counts as "held" (baking noise)
MIN_STEP = 1e-5         # absolute floor for a real change
KEY_MAJORITY = 0.5      # a frame is a key pose if >50% of moving pose curves change there
MIN_HELD_SHARE = 0.20   # clip must have >=20% held frames to count as stop-motion


# --------------------------------------------------------------------------- #
# Curve bookkeeping
# --------------------------------------------------------------------------- #
def binding_dim(b):
    if b["typeID"] == TYPE_TRANSFORM:
        return {1: 3, 2: 4, 3: 3, 4: 3}.get(b["attribute"], 1)
    return 1


def is_pose_binding(b):
    if b["typeID"] == TYPE_TRANSFORM and b["attribute"] in (1, 2, 3, 4):
        return True
    return b["typeID"] == TYPE_ANIMATOR and b["customType"] == CUSTOM_HUMANOID


def curve_layout(tt, clip):
    """Map dense curve index -> (pose?, quaternion group start or None)."""
    bindings = tt["m_ClipBindingConstant"]["genericBindings"]
    n_streamed = clip["m_StreamedClip"]["curveCount"]
    n_dense = clip["m_DenseClip"]["m_CurveCount"]
    pose = [False] * n_dense
    quats = []  # list of dense indices (4) for Transform rotations fully in dense block
    g = 0
    for b in bindings:
        d = binding_dim(b)
        idxs = [g + k - n_streamed for k in range(d)]
        dense_idxs = [i for i in idxs if 0 <= i < n_dense]
        if is_pose_binding(b):
            for i in dense_idxs:
                pose[i] = True
            if b["typeID"] == TYPE_TRANSFORM and b["attribute"] == 2 and len(dense_idxs) == 4:
                quats.append(dense_idxs)
        g += d
    return pose, quats


# --------------------------------------------------------------------------- #
# Interpolation
# --------------------------------------------------------------------------- #
def pchip_slopes(xs, ys):
    n = len(xs)
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    dl = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    m = [0.0] * n
    for i in range(1, n - 1):
        if dl[i - 1] * dl[i] <= 0:
            m[i] = 0.0
        else:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / dl[i - 1] + w2 / dl[i])

    def end(h0, h1, d0, d1):
        s = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if s * d0 <= 0:
            return 0.0
        if d0 * d1 <= 0 and abs(s) > abs(3 * d0):
            return 3 * d0
        return s

    if n == 2:
        m[0] = m[1] = dl[0]
    elif n > 2:
        m[0] = end(h[0], h[1], dl[0], dl[1])
        m[-1] = end(h[-1], h[-2], dl[-1], dl[-2])
    return m


def hermite(x0, x1, y0, y1, m0, m1, x):
    h = x1 - x0
    t = (x - x0) / h
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * h * m0
            + (-2 * t3 + 3 * t2) * y1 + (t3 - t2) * h * m1)


def find_keys(curves, end, max_hold):
    """Detect the clip's shared key poses.

    curves: list of per-curve sample lists (pose curves only).
    Returns (keys, spans) where keys are frame indices of key poses within
    [0, end] and spans are (k0, k1) pairs to interpolate (2 <= k1-k0 <= max_hold),
    or None if the clip has no stop-motion holds.
    """
    moving = []
    for v in curves:
        steps = [abs(v[f] - v[f - 1]) for f in range(1, end + 1)]
        biggest = max(steps) if steps else 0.0
        if biggest > MIN_STEP * 10:
            moving.append((steps, max(biggest * HOLD_FRACTION, MIN_STEP)))
    if not moving:
        return None
    keys = [0]
    for f in range(1, end + 1):
        votes = sum(1 for steps, thr in moving if steps[f - 1] > thr)
        if votes > KEY_MAJORITY * len(moving):
            keys.append(f)
    if keys[-1] != end:
        keys.append(end)
    spans = [(a, b) for a, b in zip(keys, keys[1:]) if 2 <= b - a <= max_hold]
    if not spans:
        return None
    return keys, spans


def curve_keys(v, end, max_hold):
    """Per-curve key poses: frames where this curve actually steps.

    Body parts can be keyed on different beats, so each curve gets its own keys.
    Curves that move every frame (e.g. root motion) yield no spans and are left alone.
    """
    steps = [abs(v[f] - v[f - 1]) for f in range(1, end + 1)]
    biggest = max(steps) if steps else 0.0
    if biggest <= MIN_STEP * 10:
        return None  # static curve
    thr = max(biggest * HOLD_FRACTION, MIN_STEP)
    keys = [0] + [f for f in range(1, end + 1) if steps[f - 1] > thr]
    if keys[-1] != end:
        keys.append(end)
    spans = [(a, b) for a, b in zip(keys, keys[1:]) if 2 <= b - a <= max_hold]
    return (keys, spans) if spans else None


def smooth_curve(v, keys, spans, loop):
    """Re-interpolate the held frames of one curve through its values at the key poses."""
    end = keys[-1]
    xs = [float(k) for k in keys]
    ys = [v[k] for k in keys]
    periodic = loop and len(keys) >= 3 and abs(v[end] - v[0]) < 1e-3 * (1 + abs(v[0]))
    if periodic:
        p = float(end)
        ext_x = [xs[-2] - p] + xs + [xs[1] + p]
        ext_y = [ys[-2]] + ys + [ys[1]]
        m = pchip_slopes(ext_x, ext_y)[1:-1]
    else:
        m = pchip_slopes(xs, ys)
    index = {k: i for i, k in enumerate(keys)}
    out = list(v)
    for a, b in spans:  # only held spans; long gaps (deliberate stillness) are kept as-is
        i = index[a]
        for f in range(a + 1, b):
            out[f] = hermite(xs[i], xs[i + 1], ys[i], ys[i + 1], m[i], m[i + 1], float(f))
    return out


def clip_parts(tt):
    mc = tt["m_MuscleClip"]
    clip = mc["m_Clip"]
    return mc, clip.get("data", clip)


def is_stop_motion(curves, end, max_hold):
    """Clip-level gate: enough frames sit inside short shared holds."""
    found = find_keys(curves, end, max_hold)
    if found is None:
        return False
    held = sum(b - a - 1 for a, b in found[1])
    return held >= MIN_HELD_SHARE * end


def process_dense(tt, max_hold):
    mc, clip = clip_parts(tt)
    dense = clip["m_DenseClip"]
    fc, cc = dense["m_FrameCount"], dense["m_CurveCount"]
    if cc == 0 or fc < 3:
        return 0
    arr = dense["m_SampleArray"]
    rate = dense["m_SampleRate"] or tt.get("m_SampleRate") or 30.0
    stop = mc.get("m_StopTime", 0.0) - dense.get("m_BeginTime", 0.0)
    end = min(fc - 1, max(1, int(round(stop * rate))))
    loop = bool(mc.get("m_LoopTime"))

    pose, quats = curve_layout(tt, clip)
    pose_idx = [c for c in range(cc) if pose[c]]
    if not pose_idx:
        return 0
    curves = {c: [arr[f * cc + c] for f in range(fc)] for c in pose_idx}
    if not is_stop_motion(list(curves.values()), end, max_hold):
        return 0  # not a stop-motion clip (or only incidental pauses): leave it alone

    changed = set()
    for c in pose_idx:
        v = curves[c]
        ck = curve_keys(v, end, max_hold)
        if ck is None:
            continue
        nv = smooth_curve(v, ck[0], ck[1], loop)
        for f in range(fc):
            arr[f * cc + c] = nv[f]
        changed.add(c)

    for q in quats:  # keep interpolated rotations unit length
        if not changed.intersection(q):
            continue
        for f in range(fc):
            comps = [arr[f * cc + i] for i in q]
            n = math.sqrt(sum(x * x for x in comps))
            if n > 1e-8:
                for i, x in zip(q, comps):
                    arr[f * cc + i] = x / n
    return len(changed)


# --- streamed (keyframed) block ------------------------------------------- #
def _u2f(u):
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _f2u(f):
    return struct.unpack("<I", struct.pack("<f", f))[0]


def decode_streamed(words):
    """Return {curve: [(time, word_offset_of_coeffs)]} in time order.

    Layout: repeated [time:f32, count:u32, count x (curveIndex:u32, a, b, c, d:f32)],
    where a..d are the cubic coefficients of the segment starting at that key:
    value(t) = ((a*x + b)*x + c)*x + d,  x = t - keyTime.
    """
    per = {}
    i = 0
    while i + 1 < len(words):
        t = _u2f(words[i])
        n = words[i + 1]
        i += 2
        for _ in range(n):
            per.setdefault(words[i], []).append((t, i + 1))
            i += 5
    return per


def frame_slopes(nv, loop):
    """Monotone (PCHIP) slope per frame for a per-frame sample sequence, in units/frame."""
    end = len(nv) - 1
    xs = [float(f) for f in range(end + 1)]
    if loop and end >= 2 and abs(nv[end] - nv[0]) < 1e-3 * (1 + abs(nv[0])):
        return pchip_slopes([-1.0] + xs + [end + 1.0], [nv[end - 1]] + list(nv) + [nv[1]])[1:-1]
    return pchip_slopes(xs, list(nv))


def process_streamed(tt, max_hold):
    mc, clip = clip_parts(tt)
    sc = clip["m_StreamedClip"]
    words = sc["data"]
    ns = sc["curveCount"]
    if ns == 0 or len(words) <= 2:
        return 0
    rate = tt.get("m_SampleRate") or 30.0
    t0 = mc.get("m_StartTime", 0.0)
    end = int(round((mc.get("m_StopTime", 0.0) - t0) * rate))
    if end < 3:
        return 0
    loop = bool(mc.get("m_LoopTime"))

    pose = []
    for b in tt["m_ClipBindingConstant"]["genericBindings"]:
        pose += [is_pose_binding(b)] * binding_dim(b)

    # Only curves keyed on exactly every frame 0..end can be rewritten safely.
    per = decode_streamed(words)
    eligible = {}
    for idx, keys in per.items():
        if idx >= ns or idx >= len(pose) or not pose[idx]:
            continue
        real = [(t, off) for t, off in keys if abs(t) < 1e30]
        frames = [(t - t0) * rate for t, _ in real]
        if len(real) < end + 1 or any(abs(fr - k) > 1e-3 for k, fr in enumerate(frames[:end + 1])):
            continue
        eligible[idx] = [off for _, off in real]
    if not eligible:
        return 0

    values = {idx: [_u2f(words[offs[f] + 3]) for f in range(end + 1)] for idx, offs in eligible.items()}

    # Stepped tangents: every segment flat (a=b=c=0), so Unity snaps from key to key
    # instead of blending - the pose only updates at the clip's sample rate.
    stepped = set()
    for idx, offs in eligible.items():
        v = values[idx]
        jumps = flat_jumps = 0
        for f in range(end):
            if abs(v[f + 1] - v[f]) > MIN_STEP:
                jumps += 1
                if all(abs(_u2f(x)) < 1e-12 for x in words[offs[f]:offs[f] + 3]):
                    flat_jumps += 1
        if jumps and flat_jumps >= 0.5 * jumps:
            stepped.add(idx)

    held_clip = is_stop_motion(list(values.values()), end, max_hold)
    if not held_clip and not stepped:
        return 0

    changed = 0
    for idx, offs in eligible.items():
        v = values[idx]
        ck = curve_keys(v, end, max_hold) if held_clip else None
        if ck is None and idx not in stepped:
            continue
        nv = smooth_curve(v, ck[0], ck[1], loop) if ck else list(v)
        m = frame_slopes(nv, loop)
        h = 1.0 / rate
        for f in range(end):  # segment f -> f+1; the last key's segment is left as-is
            y0, y1 = nv[f], nv[f + 1]
            m0, m1 = m[f] * rate, m[f + 1] * rate  # per-second slopes
            delta = (y1 - y0) / h
            a = (m0 + m1 - 2 * delta) / (h * h)
            b = (3 * delta - 2 * m0 - m1) / h
            o = offs[f]
            words[o:o + 4] = [_f2u(a), _f2u(b), _f2u(m0), _f2u(y0)]
        changed += 1
    return changed


def process_clip(tt, max_hold):
    """Smooth one AnimationClip typetree in place. Returns number of curves changed."""
    return process_dense(tt, max_hold) + process_streamed(tt, max_hold)


# --------------------------------------------------------------------------- #
# Bundle handling
# --------------------------------------------------------------------------- #
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest():
    if os.path.exists(MANIFEST):
        with open(MANIFEST) as fh:
            return json.load(fh)
    return {}


def save_manifest(m):
    os.makedirs(BACKUP_DIR, exist_ok=True)
    tmp = MANIFEST + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(m, fh, indent=2)
    os.replace(tmp, MANIFEST)


def find_targets(game):
    """{key: live path} for every file that can hold character AnimationClips.

    Keys are the file names (also used for backups and the manifest).
    data.unity3d is the player's core data: its resources.assets holds separate
    copies of many clips (e.g. the gestures shown in the clothing-menu preview).
    """
    bundle_dir = os.path.join(game, BUNDLE_SUBDIR)
    targets = {f: os.path.join(bundle_dir, f) for f in sorted(os.listdir(bundle_dir)) if BUNDLE_PATTERN.match(f)}
    core = os.path.join(game, "Sable_Data", "data.unity3d")
    if os.path.exists(core):
        targets["data.unity3d"] = core
    return targets


def patch_bundle(src_path, max_hold, include, verbose, exclude=None):
    """Load bundle at src_path, smooth clips. Returns (env or None, [(clip, curves)])."""
    env = UnityPy.load(src_path)
    hits = []
    for obj in env.objects:
        if obj.type.name != "AnimationClip":
            continue
        tt = obj.read_typetree()
        name = tt.get("m_Name", "?")
        if include and not include.search(name):
            continue
        if exclude and exclude.search(name):
            continue
        n = process_clip(tt, max_hold)
        if n:
            obj.save_typetree(tt)
            hits.append((name, n))
            if verbose:
                print(f"    {name}  ({n} curves)")
    return (env if hits else None), hits


def cmd_report(args, targets):
    total = 0
    for f, live in targets.items():
        src = os.path.join(BACKUP_DIR, f) if os.path.exists(os.path.join(BACKUP_DIR, f)) else live
        _, hits = patch_bundle(src, args.max_hold, args.include, verbose=False, exclude=args.exclude)
        if hits:
            print(f"{f}: {len(hits)} clip(s)")
            for name, n in hits:
                print(f"    {name}  ({n} curves)")
            total += len(hits)
    print(f"\n{total} clip(s) would be smoothed. Nothing was written.")


def cmd_patch(args, targets):
    manifest = load_manifest()
    os.makedirs(BACKUP_DIR, exist_ok=True)
    total = 0
    for f, live in targets.items():
        backup = os.path.join(BACKUP_DIR, f)
        entry = manifest.get(f)
        live_hash = sha256(live)

        if entry and live_hash == entry.get("patched") and os.path.exists(backup):
            source = backup  # already patched: re-patch from the pristine original
        elif entry and live_hash == entry.get("original") and os.path.exists(backup):
            source = backup
        else:
            source = live  # fresh install or game update: current file is the original
            entry = None

        env, hits = patch_bundle(source, args.max_hold, args.include, verbose=False, exclude=args.exclude)
        if not hits:
            if entry is not None and source == backup:
                # patched earlier, but nothing to change with the current options: revert it
                shutil.copy2(backup, live + ".tmp")
                os.replace(live + ".tmp", live)
                os.remove(backup)
                del manifest[f]
                save_manifest(manifest)
                print(f"{f}: no longer needs patching, restored original")
            continue
        print(f"{f}: smoothing {len(hits)} clip(s)")
        for name, n in hits:
            print(f"    {name}  ({n} curves)")

        if entry is None:
            shutil.copy2(live, backup + ".tmp")
            os.replace(backup + ".tmp", backup)
            entry = {"original": live_hash}

        data = env.file.save(packer="original")
        tmp = live + ".smoothtmp"
        with open(tmp, "wb") as fh:
            fh.write(data)
        UnityPy.load(tmp)  # sanity check: must parse before we swap it in
        os.replace(tmp, live)
        entry["patched"] = sha256(live)
        entry["max_hold"] = args.max_hold
        manifest[f] = entry
        save_manifest(manifest)
        total += len(hits)
    print(f"\nDone. {total} clip(s) smoothed. Originals are in {BACKUP_DIR}")


def cmd_restore(args, targets):
    manifest = load_manifest()
    if not manifest:
        print("Nothing to restore.")
        return
    for f, entry in list(manifest.items()):
        live = targets.get(f)
        if live is None:
            print(f"{f}: no longer present in the game folder, skipped")
            continue
        backup = os.path.join(BACKUP_DIR, f)
        if not os.path.exists(backup):
            print(f"{f}: backup missing, skipped")
            continue
        if os.path.exists(live) and sha256(live) not in (entry.get("patched"), entry.get("original")):
            print(f"{f}: live file changed since patching (game update?) - leaving it alone")
        else:
            shutil.copy2(backup, live + ".tmp")
            os.replace(live + ".tmp", live)
            print(f"{f}: restored")
        os.remove(backup)
        del manifest[f]
        save_manifest(manifest)
    print("Restore complete.")


def cmd_status(args, targets):
    manifest = load_manifest()
    if not manifest:
        print("Not patched.")
        return
    for f, entry in manifest.items():
        live = targets.get(f)
        h = sha256(live) if live and os.path.exists(live) else None
        state = {entry.get("patched"): "patched", entry.get("original"): "ORIGINAL (re-run patch)"}.get(h, "unknown (game updated? re-run patch)")
        print(f"{state:40} {f}")


def main():
    ap = argparse.ArgumentParser(description="Smooth Sable's stop-motion character animations.")
    ap.add_argument("command", choices=["report", "patch", "restore", "status"])
    ap.add_argument("--game", default=DEFAULT_GAME, help="Sable install folder (default: parent of this folder)")
    ap.add_argument("--max-hold", type=int, default=4,
                    help="longest run of identical samples treated as a stop-motion hold (default 4)")
    ap.add_argument("--include", type=re.compile, default=None,
                    help="only smooth clips whose name matches this regex (e.g. 'sable_rig|Sable')")
    ap.add_argument("--exclude", type=re.compile, default=None,
                    help="skip clips whose name matches this regex (e.g. 'beetle|fish|swim|bird')")
    args = ap.parse_args()

    bundle_dir = os.path.join(args.game, BUNDLE_SUBDIR)
    if not os.path.isdir(bundle_dir):
        sys.exit(f"Bundle folder not found: {bundle_dir}")
    targets = find_targets(args.game)
    {"report": cmd_report, "patch": cmd_patch, "restore": cmd_restore, "status": cmd_status}[args.command](args, targets)


if __name__ == "__main__":
    main()
