#!/usr/bin/env python3
"""
restore_vhs.py - Driver for a VHS restoration pipeline.

Stages (run in order, each resumable; existing outputs are skipped):
  audio   : extract audio, remove mains hum, neural denoise, loudness normalize
  split   : detect scenes, cut into lossless per-scene files
  restore : run each scene through a ComfyUI API-format workflow (N passes)
  join    : concat restored scenes and mux with the cleaned audio

Requires: ffmpeg + ffprobe on PATH, Python 3.9+, `requests` (restore),
`scenedetect[opencv]` (split), and optionally `deepfilternet` or
`resemble-enhance` (audio denoiser).

Example:
  python restore_vhs.py tape.avi --mains 60 \
      --workflow seedvr2_api.json --input-node 10.video \
      --set 22.resolution={res} --passes 720 1080

Use --list-nodes workflow.json to find node ids and input names.
"""

import argparse
import copy
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

# Extensions treated as video when picking a ComfyUI output file.
VIDEO_EXTS = (".mp4", ".webm", ".mkv", ".mov", ".gif")

# Common ffmpeg prefixes: quiet, overwrite, never read stdin.
FF = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin"]
# Same but with info-level logging (loudnorm prints its stats at info level).
FF_INFO = ["ffmpeg", "-y", "-hide_banner", "-nostats", "-nostdin"]


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def log(msg):
    """
    Print a prefixed progress line and flush immediately.

    Args:
        msg: text to print.
    """
    print("[restore_vhs] " + msg, flush=True)


def run(cmd, capture=False):
    """
    Run an external command, raising RuntimeError on a non-zero exit.

    Args:
        cmd: list of arguments (converted to str).
        capture: if True, capture stdout/stderr as text and return them
                 in the CompletedProcess.

    Returns:
        subprocess.CompletedProcess
    """
    cmd = [str(c) for c in cmd]
    log("run: " + " ".join(cmd))
    res = subprocess.run(cmd, capture_output=capture, text=capture)
    if res.returncode != 0:
        if capture and res.stderr:
            sys.stderr.write(res.stderr)
        raise RuntimeError("command failed (%d): %s" % (res.returncode, cmd[0]))
    return res


def count_frames(path):
    """
    Count decoded video frames in a file using ffprobe.

    Slow-ish (decodes the file) but exact; fine at 240p. Used to verify
    that restoration passes did not add or drop frames, since the audio
    is muxed from one continuous file and drift would break sync.

    Args:
        path: video file.

    Returns:
        int frame count, or -1 if it could not be determined.
    """
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-count_frames", "-select_streams",
             "v:0", "-show_entries", "stream=nb_read_frames", "-of",
             "csv=p=0", path], capture_output=True, text=True)
        return int(res.stdout.strip().split(",")[0])
    except FileNotFoundError:
        pass                      # ffprobe missing; fall back to ffmpeg
    except (ValueError, IndexError):
        return -1

    # Fallback: decode to null and read the final "frame=N" progress line.
    try:
        res = subprocess.run(
            ["ffmpeg", "-hide_banner", "-nostdin", "-i", path, "-map", "0:v:0",
             "-f", "null", "-"], capture_output=True, text=True)
    except FileNotFoundError:
        return -1
    found = re.findall(r"frame=\s*(\d+)", res.stderr)
    return int(found[-1]) if found else -1


# ---------------------------------------------------------------------------
# Audio stage
# ---------------------------------------------------------------------------

def hum_filter(mains, top=600, freqs=None, width=6.0):
    """
    Build an ffmpeg -af chain that removes hum and its harmonics.

    A gentle high-pass handles rumble, then narrow band-reject notches are
    placed either at explicit frequencies (from --hum-freqs, typically
    found with --analyze-hum) or at the mains frequency and each harmonic
    up to `top` Hz. Real tape hum often sits slightly off mains (e.g.
    59.94 Hz) and wanders with tape speed, hence the notch width.

    Args:
        mains: mains frequency in Hz (50 or 60).
        top: highest harmonic frequency to notch, in Hz.
        freqs: optional list of explicit notch frequencies in Hz.
        width: notch width in Hz.

    Returns:
        filter chain string.
    """
    if not freqs:
        freqs = list(range(mains, top + 1, mains))
    parts = ["highpass=f=70"]
    for f in freqs:
        # width_type=h means the width w is given in Hz.
        parts.append("bandreject=f=%g:width_type=h:w=%g" % (f, width))
    return ",".join(parts)


def analyze_hum(path, fmax=1000.0, count=15):
    """
    Print the strongest narrow spectral peaks below `fmax` Hz so the real
    hum frequencies can be found and passed to --hum-freqs.

    Method: long-window averaged power spectrum (about 0.12 Hz bins), then
    each local maximum is compared with the median level of the 20 Hz
    either side of it; peaks standing well above that local floor are
    reported. Broad speech energy does not stand out; hum lines do.

    Args:
        path: any media file ffmpeg can read.
        fmax: highest frequency to examine, in Hz.
        count: maximum number of peaks to list.
    """
    import numpy as np
    sr = 8000
    res = subprocess.run(
        FF + ["-i", path, "-vn", "-ac", "1", "-ar", str(sr),
              "-f", "f32le", "-"], capture_output=True)
    x = np.frombuffer(res.stdout, dtype=np.float32)
    n = 1 << 16                      # 65536 samples -> 0.122 Hz per bin
    if len(x) < n:
        sys.exit("analyze: need more than %.1f s of audio" % (n / sr))
    win = np.hanning(n)
    acc = np.zeros(n // 2 + 1)
    cnt = 0
    for i in range(0, len(x) - n + 1, n // 2):   # 50 percent overlap
        acc += np.abs(np.fft.rfft(x[i:i + n] * win)) ** 2
        cnt += 1
    db = 10.0 * np.log10(acc / cnt + 1e-20)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)

    half = int(20.0 * n / sr)        # bins in 20 Hz
    lo, hi = int(20.0 * n / sr), int(fmax * n / sr)
    peaks = []
    for i in range(max(lo, half), min(hi, len(db) - half - 1)):
        if db[i] > db[i - 1] and db[i] >= db[i + 1]:
            prom = db[i] - np.median(db[i - half:i + half])
            if prom > 8.0:
                peaks.append((prom, freqs[i]))
    peaks.sort(reverse=True)
    peaks = peaks[:count]
    if not peaks:
        log("analyze: no narrow peaks above the local floor; the noise is "
            "broadband, not hum")
        return
    log("analyze: strongest narrow peaks (Hz, dB above local floor):")
    for prom, f in peaks:
        print("  %8.2f Hz  +%.1f dB" % (f, prom))
    strong = sorted(round(f, 2) for p, f in peaks if p > 12.0)
    if strong:
        print("suggested: --hum-freqs " + ",".join("%g" % f for f in strong))


def denoise(inp, out, method, wd, resemble_full, df_atten=None,
            df_exe="deepFilter"):
    """
    Neural speech denoise of a wav file.

    Args:
        inp: input wav path.
        out: output wav path.
        method: 'deepfilter', 'resemble' or 'none'.
        wd: work directory (temp subfolders are created inside it).
        resemble_full: for 'resemble', use full enhance instead of
                       denoise-only (can rebuild lost speech detail,
                       but may change the voice character).
        df_atten: for 'deepfilter', maximum attenuation in dB. DeepFilterNet
                  is a speech model and removes music as "noise"; limiting
                  the attenuation (e.g. 12) lets some music survive at the
                  cost of leaving some noise. None = no limit.
        df_exe: command or full path of the deepFilter executable. It may
                live in a different Python install from this script.
    """
    if method == "none":
        shutil.copyfile(inp, out)
        return

    tmp_in = os.path.join(wd, "_dn_in")
    tmp_out = os.path.join(wd, "_dn_out")
    for d in (tmp_in, tmp_out):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    shutil.copyfile(inp, os.path.join(tmp_in, "audio.wav"))

    if method == "deepfilter":
        # CLI from the `deepfilternet` package; writes <name>_DeepFilterNet*.wav
        cmd = [df_exe, os.path.join(tmp_in, "audio.wav"), "-o", tmp_out]
        if df_atten is not None:
            cmd += ["-a", "%g" % df_atten]    # attenuation limit in dB
        try:
            run(cmd)
        except FileNotFoundError:
            sys.exit("cannot run '%s'. Install deepfilternet in a Python "
                     "3.10/3.11 environment and pass the full path of its "
                     "deepFilter.exe with --deepfilter-exe, or use "
                     "--denoiser none." % df_exe)
    elif method == "resemble":
        cmd = ["resemble-enhance", tmp_in, tmp_out]
        if not resemble_full:
            cmd.append("--denoise_only")
        run(cmd)
    else:
        raise ValueError("unknown denoiser: " + method)

    found = glob.glob(os.path.join(tmp_out, "*.wav"))
    if not found:
        raise RuntimeError("denoiser produced no wav in " + tmp_out)
    shutil.copyfile(found[0], out)


def normalize(inp, out, lufs, codec="pcm_s16le"):
    """
    Two-pass EBU R128 loudness normalization (linear mode).

    Pass 1 measures the file; pass 2 applies the measured values so the
    gain is a single linear change (no dynamic pumping of residual noise).
    Output is resampled to 48 kHz because loudnorm upsamples internally.

    Args:
        inp: input wav.
        out: output wav (48 kHz).
        lufs: integrated loudness target, e.g. -16.
        codec: wav sample format; use pcm_f32le for intermediate files.
    """
    base = "loudnorm=I=%s:TP=-1.5:LRA=11" % lufs
    res = subprocess.run(
        FF_INFO + ["-i", inp, "-af", base + ":print_format=json",
                   "-f", "null", "-"],
        capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stderr)
        raise RuntimeError("loudnorm measure pass failed")
    # The JSON stats block is the last {...} in stderr.
    blocks = re.findall(r"\{[^{}]*\}", res.stderr)
    st = json.loads(blocks[-1])
    af = (base + ":measured_I=%s:measured_TP=%s:measured_LRA=%s"
          ":measured_thresh=%s:offset=%s:linear=true" %
          (st["input_i"], st["input_tp"], st["input_lra"],
           st["input_thresh"], st["target_offset"]))
    run(FF + ["-i", inp, "-af", af, "-ar", "48000", "-c:a", codec, out])


def pitch_shift(inp, out, ratio, formant="shifted"):
    """
    Change pitch by a frequency ratio without changing duration.

    Uses Rubber Band (R3 'finer' engine when available), which keeps
    speech much cleaner than simple phase-vocoder shifting. Tries the
    ffmpeg 'rubberband' filter first, then the standalone 'rubberband'
    command-line tool.

    Args:
        inp: input wav.
        out: output wav (float32).
        ratio: frequency multiplier. 1.108 raises pitch by about 1.8
               semitones; below 1.0 lowers it.
        formant: 'shifted' moves vocal formants along with the pitch
                 (right for undoing a resample-style error); 'preserved'
                 keeps the original formants (try it if voices sound
                 chipmunk-like or boomy after the fix).
    """
    # ffmpeg filter: first with the R3 engine, then without it, because
    # older builds of ffmpeg/librubberband do not know 'engine'.
    for opts in ("pitch=%g:formant=%s:engine=finer" % (ratio, formant),
                 "pitch=%g:formant=%s" % (ratio, formant)):
        cmd = FF + ["-i", inp, "-af", "rubberband=" + opts,
                    "-c:a", "pcm_f32le", out]
        log("run: " + " ".join(str(c) for c in cmd))
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            return
    # Standalone tool: -3 = R3 engine, -f = frequency ratio,
    # --formant = preserve formants.
    cli = ["rubberband", "-3", "-f", "%g" % ratio]
    if formant == "preserved":
        cli.append("--formant")
    cli += [inp, out]
    try:
        run(cli)
    except FileNotFoundError:
        sys.exit("pitch shift needs Rubber Band: use an ffmpeg build with the "
                 "'rubberband' filter (check: ffmpeg -filters), or install "
                 "the 'rubberband' command-line tool and put it on PATH.")


def step_audio(args, paths):
    """
    Audio stage: extract -> hum removal -> denoise -> (pitch) -> normalize.

    Intermediate files are kept in the work dir so any step can be
    inspected. Float32 wav is used until the final normalize so very
    quiet audio is not quantized away.

    Args:
        args: parsed CLI args.
        paths: dict of work paths from make_paths().
    """
    if os.path.exists(paths["audio_final"]) and not args.force:
        log("audio: final exists, skipping")
        return
    wd = paths["wd"]
    raw = os.path.join(wd, "audio_1_raw.wav")
    hum = os.path.join(wd, "audio_2_nohum.wav")
    dn = os.path.join(wd, "audio_3_denoised.wav")

    if args.reuse_denoised and os.path.exists(dn):
        # Skip extract/hum/denoise: only the later steps are redone.
        log("audio: reusing existing audio_3_denoised.wav")
    else:
        run(FF + ["-i", args.input, "-vn", "-ar", "48000", "-c:a", "pcm_f32le",
                  raw])
        freqs = ([float(f) for f in args.hum_freqs.split(",")]
                 if args.hum_freqs else None)
        run(FF + ["-i", raw, "-af",
                  hum_filter(args.mains, freqs=freqs, width=args.hum_width),
                  "-c:a", "pcm_f32le", hum])
        dn_in = hum
        if args.pre_lufs is not None:
            # Very quiet sources: neural denoisers work poorly at extreme low
            # levels, so raise the level to a normal speech loudness first.
            dn_in = os.path.join(wd, "audio_2b_pregain.wav")
            normalize(hum, dn_in, args.pre_lufs, codec="pcm_f32le")
        denoise(dn_in, dn, args.denoiser, wd, args.resemble_enhance,
                args.df_atten, args.deepfilter_exe)
    final_in = dn
    if args.pitch is not None and abs(args.pitch - 1.0) > 1e-6:
        # Done after denoising so the denoiser sees the original signal.
        final_in = os.path.join(wd, "audio_3b_pitch.wav")
        pitch_shift(dn, final_in, args.pitch, args.pitch_formant)
    normalize(final_in, paths["audio_final"], args.lufs)


# ---------------------------------------------------------------------------
# Split stage
# ---------------------------------------------------------------------------

def detect_scenes(src, threshold, min_len):
    """
    Detect scene cuts with PySceneDetect's ContentDetector.

    Args:
        src: source video.
        threshold: ContentDetector threshold (higher = fewer cuts).
        min_len: minimum scene length in frames; suppresses false cuts
                 from tape glitches and tracking noise.

    Returns:
        list of (start_frame, end_frame_exclusive) tuples covering the
        whole video, or an empty list if no cuts were found.
    """
    from scenedetect import detect, ContentDetector
    scenes = detect(src, ContentDetector(threshold=threshold,
                                         min_scene_len=min_len))
    # frame_num is the current API; get_frames() is deprecated in 0.7+.
    def fn(tc):
        return tc.frame_num if hasattr(tc, "frame_num") else tc.get_frames()
    return [(fn(s), fn(e)) for s, e in scenes]


def subdivide(scenes, max_frames):
    """
    Cut any scene longer than `max_frames` into equal-sized pieces.

    SeedVR2 holds a whole scene's frames in memory at once, so long scenes
    overflow VRAM and spill into (much slower) shared memory. Splitting at
    arbitrary frames adds a small temporal seam, so keep max_frames as high
    as VRAM allows.

    Args:
        scenes: list of (start, end_exclusive) frame tuples.
        max_frames: maximum frames per piece; 0 disables splitting.

    Returns:
        new list of (start, end_exclusive) tuples.
    """
    if max_frames <= 0:
        return scenes
    out = []
    for s, e in scenes:
        n = -(-(e - s) // max_frames)          # ceiling division
        for k in range(n):
            out.append((s + (e - s) * k // n, s + (e - s) * (k + 1) // n))
    return out


def step_split(args, paths):
    """
    Split stage: cut the source into lossless per-scene mkv files.

    Uses FFV1 (all-intra) so cuts land exactly on the requested frames
    with the segment muxer. Optionally deinterlaces first (bwdif mode 0
    keeps the frame count unchanged).

    Args:
        args: parsed CLI args.
        paths: dict of work paths from make_paths().
    """
    sd = paths["scenes"]
    if glob.glob(os.path.join(sd, "scene_*.mkv")) and not args.force:
        log("split: scenes exist, skipping")
        return
    os.makedirs(sd, exist_ok=True)
    for old in glob.glob(os.path.join(sd, "scene_*.mkv")):
        os.remove(old)

    # Restoration passes are named after scene files, so stale pass folders
    # would be mistaken for finished work after a re-split. Remove them.
    for old in glob.glob(os.path.join(paths["wd"], "pass*_*")):
        if os.path.isdir(old):
            log("split: removing stale " + old)
            shutil.rmtree(old)

    scenes = detect_scenes(args.input, args.scene_threshold,
                           args.min_scene_frames)
    log("split: %d scene(s) detected" % max(len(scenes), 1))
    scenes = subdivide(scenes, args.max_scene_frames)
    log("split: %d piece(s) after %d-frame limit" %
        (max(len(scenes), 1), args.max_scene_frames))
    with open(os.path.join(paths["wd"], "scenes.json"), "w") as fh:
        json.dump(scenes, fh)

    vf = ["-vf", "bwdif=mode=0"] if args.deinterlace else []
    pattern = os.path.join(sd, "scene_%04d.mkv")

    if len(scenes) <= 1:
        # The segment muxer defaults to 2 s chunks with no frame list, so
        # the single-scene case is a plain transcode instead.
        run(FF + ["-i", args.input, "-an"] + vf +
            ["-c:v", "ffv1", "-g", "1", pattern % 1])
        return

    cuts = ",".join(str(s) for s, _ in scenes[1:])
    run(FF + ["-i", args.input, "-an"] + vf +
        ["-c:v", "ffv1", "-g", "1", "-f", "segment",
         "-segment_frames", cuts, "-segment_start_number", "1",
         "-reset_timestamps", "1", pattern])

    made = sorted(glob.glob(os.path.join(sd, "scene_*.mkv")))
    if len(made) != len(scenes):
        log("WARNING: expected %d scene files, got %d" % (len(scenes), len(made)))


# ---------------------------------------------------------------------------
# Restore stage (ComfyUI HTTP API)
# ---------------------------------------------------------------------------

def load_workflow(path):
    """
    Load a ComfyUI workflow and make sure it is in API format.

    Args:
        path: workflow json file.

    Returns:
        dict mapping node id (str) -> node dict.

    Raises:
        SystemExit if the file is in UI (graph) format.
    """
    with open(path) as fh:
        wf = json.load(fh)
    if "nodes" in wf and "links" in wf:
        sys.exit("workflow is UI format; in ComfyUI use "
                 "Workflow > Export (API) and pass that file")
    return wf


def list_nodes(path):
    """
    Print node ids, class types and scalar inputs of an API workflow so
    the --input-node / --set arguments can be written.

    Args:
        path: workflow json file.
    """
    wf = load_workflow(path)
    for nid in sorted(wf, key=lambda k: (len(k), k)):
        node = wf[nid]
        ins = {k: v for k, v in node.get("inputs", {}).items()
               if not isinstance(v, list)}   # lists are links to other nodes
        print("%s  %s  %s" % (nid, node.get("class_type"), json.dumps(ins)[:160]))


def parse_target(spec):
    """
    Parse 'NODE.field' into (node_id, field).

    Args:
        spec: string such as '10.video'.

    Returns:
        (node_id, field) tuple.
    """
    node, _, field = spec.partition(".")
    if not node or not field:
        sys.exit("bad node spec (want ID.field): " + spec)
    return node, field


def parse_set(spec):
    """
    Parse an override 'NODE.field=value'. The value is JSON-decoded when
    possible (so 3 becomes an int, true a bool), else kept as a string.

    Args:
        spec: string such as '22.resolution={res}'.

    Returns:
        (node_id, field, value) tuple.
    """
    lhs, _, rhs = spec.partition("=")
    node, field = parse_target(lhs)
    try:
        val = json.loads(rhs)
    except ValueError:
        val = rhs
    return node, field, val


def build_prompt(wf, in_target, fname, sets, res):
    """
    Make a copy of the workflow with the input file and overrides applied.

    The literal text {res} inside an override value is replaced with the
    current pass's resolution; a value of exactly {res} becomes an int.

    Args:
        wf: API-format workflow dict.
        in_target: (node_id, field) that receives the uploaded filename.
        fname: filename as stored in the ComfyUI input folder.
        sets: list of (node_id, field, value) overrides.
        res: resolution string for this pass.

    Returns:
        new prompt dict ready to POST.
    """
    p = copy.deepcopy(wf)
    todo = [(in_target[0], in_target[1], fname)] + list(sets)
    for node, field, val in todo:
        if node not in p:
            sys.exit("node id %s not in workflow" % node)
        if isinstance(val, str) and "{res}" in val:
            if val == "{res}":
                # Exact placeholder: pass a real number (int, else float).
                try:
                    val = int(res)
                except ValueError:
                    val = float(res)
            else:
                val = val.replace("{res}", res)
        p[node]["inputs"][field] = val
    return p


def comfy_upload(base, path, name):
    """
    Upload a file into ComfyUI's input folder via /upload/image (works
    for any file type, including video).

    Args:
        base: server base url.
        path: local file.
        name: filename to store it under.

    Returns:
        stored filename (may differ if the server renamed it).
    """
    import requests
    with open(path, "rb") as fh:
        r = requests.post(base + "/upload/image",
                          files={"image": (name, fh, "application/octet-stream")},
                          data={"overwrite": "true", "type": "input"},
                          timeout=600)
    r.raise_for_status()
    return r.json()["name"]


def comfy_submit(base, prompt):
    """
    Queue a prompt.

    Args:
        base: server base url.
        prompt: API-format prompt dict.

    Returns:
        prompt_id string.
    """
    import requests
    r = requests.post(base + "/prompt", json={"prompt": prompt}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError("comfy rejected prompt: " + r.text[:2000])
    return r.json()["prompt_id"]


def comfy_wait(base, pid, timeout):
    """
    Poll /history until the prompt finishes.

    Args:
        base: server base url.
        pid: prompt id.
        timeout: seconds before giving up.

    Returns:
        the history entry dict for this prompt.

    Raises:
        RuntimeError on a ComfyUI execution error, TimeoutError on timeout.
    """
    import requests
    t0 = time.time()
    warned = False
    while True:
        try:
            r = requests.get(base + "/history/" + pid, timeout=30)
            r.raise_for_status()
            hist = r.json()
        except requests.RequestException as exc:
            # ComfyUI can stop answering while it loads a model or runs a
            # heavy step; that is not a failure, so keep polling.
            if not warned:
                log("comfy not responding (%s); still waiting" %
                    type(exc).__name__)
                warned = True
            if time.time() - t0 > timeout:
                raise TimeoutError("comfy job %s timed out" % pid)
            time.sleep(5)
            continue
        if pid in hist:
            entry = hist[pid]
            st = entry.get("status", {})
            if st.get("status_str") == "error":
                raise RuntimeError("comfy error: " +
                                   json.dumps(st.get("messages", []))[:2000])
            if entry.get("outputs") or st.get("completed"):
                return entry
        if time.time() - t0 > timeout:
            raise TimeoutError("comfy job %s timed out" % pid)
        time.sleep(2)


def pick_output(entry, output_node):
    """
    Find the video file produced by a finished job.

    VHS Video Combine reports files under 'gifs'; core SaveVideo under
    'images'; this scans every list of file dicts, so either works.

    Args:
        entry: history entry from comfy_wait().
        output_node: restrict to this node id, or None for any node.

    Returns:
        dict with filename/subfolder/type.

    Raises:
        RuntimeError if no video file is found.
    """
    for nid, out in entry.get("outputs", {}).items():
        if output_node and nid != output_node:
            continue
        for val in out.values():
            if not isinstance(val, list):
                continue
            for item in val:
                if (isinstance(item, dict) and "filename" in item and
                        item["filename"].lower().endswith(VIDEO_EXTS)):
                    return item
    raise RuntimeError("no video in outputs (is save_output enabled on the "
                       "output node?): " + json.dumps(entry.get("outputs"))[:800])


def comfy_download(base, item, dest_dir, stem):
    """
    Download an output file via /view.

    Args:
        base: server base url.
        item: dict from pick_output().
        dest_dir: local folder.
        stem: filename stem to use locally (extension kept from server).

    Returns:
        local path.
    """
    import requests
    ext = os.path.splitext(item["filename"])[1]
    dest = os.path.join(dest_dir, stem + ext)
    params = {"filename": item["filename"],
              "subfolder": item.get("subfolder", ""),
              "type": item.get("type", "output")}
    with requests.get(base + "/view", params=params, stream=True,
                      timeout=600) as r:
        r.raise_for_status()
        with open(dest + ".part", "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    os.replace(dest + ".part", dest)   # atomic: no half-written files on resume
    return dest


def comfy_free(base):
    """
    Ask ComfyUI to release cached memory between scenes. Helpful on a
    GPU shared with the desktop. Failures are ignored.

    Args:
        base: server base url.
    """
    import requests
    try:
        requests.post(base + "/free",
                      json={"unload_models": False, "free_memory": True},
                      timeout=30)
    except Exception:
        pass


def safe_remove(root, sub, name, expect_size=None):
    """
    Delete root/sub/name, but only if it resolves to a regular file inside
    `root` (guards against '..' tricks) and, when given, has the expected
    size (so a file is never removed unless the local copy is complete).

    Args:
        root: ComfyUI folder (e.g. <comfy>/output).
        sub: subfolder reported by ComfyUI (may be empty).
        name: filename.
        expect_size: required size in bytes, or None to skip the check.
    """
    root_r = os.path.realpath(root)
    path = os.path.realpath(os.path.join(root, sub or "", name))
    try:
        inside = os.path.commonpath([path, root_r]) == root_r
    except ValueError:               # different drives on Windows
        inside = False
    if not inside:
        log("cleanup: refusing path outside %s: %s" % (root, path))
        return
    if not os.path.isfile(path):
        return
    if expect_size is not None and os.path.getsize(path) != expect_size:
        log("cleanup: size mismatch, keeping " + path)
        return
    os.remove(path)


def step_restore(args, paths):
    """
    Restore stage: run every scene through the workflow, once per pass.

    Pass N reads pass N-1's outputs (pass 1 reads the split scenes).
    Existing outputs are skipped so a crashed run can be resumed.

    Args:
        args: parsed CLI args.
        paths: dict of work paths from make_paths().
    """
    if not args.workflow:
        log("restore: no --workflow, skipping")
        return
    if not args.input_node:
        sys.exit("--input-node ID.field is required with --workflow")
    wf = load_workflow(args.workflow)
    in_target = parse_target(args.input_node)
    sets = [parse_set(s) for s in args.set]
    base = args.server.rstrip("/")
    tag = os.path.splitext(os.path.basename(args.input))[0]
    if args.comfy_dir and not os.path.isdir(os.path.join(args.comfy_dir, "output")):
        sys.exit("--comfy-dir must contain an 'output' folder: " + args.comfy_dir)

    cur = sorted(glob.glob(os.path.join(paths["scenes"], "scene_*.mkv")))
    if not cur:
        sys.exit("no scenes found; run the split stage first")

    for pidx, res in enumerate(args.passes, 1):
        out_dir = os.path.join(paths["wd"], "pass%d_%s" % (pidx, res))
        os.makedirs(out_dir, exist_ok=True)
        nxt = []
        for src in cur:
            stem = os.path.splitext(os.path.basename(src))[0]
            done = glob.glob(os.path.join(out_dir, stem + ".*"))
            done = [d for d in done if not d.endswith(".part")]
            if done and not args.force:
                nxt.append(done[0])
                continue
            log("pass %d/%d (%sp): %s" % (pidx, len(args.passes), res, stem))
            up_name = "vhsr_%s_p%d_%s%s" % (tag, pidx, stem,
                                            os.path.splitext(src)[1])
            fname = comfy_upload(base, src, up_name)
            prompt = build_prompt(wf, in_target, fname, sets, res)
            pid = comfy_submit(base, prompt)
            entry = comfy_wait(base, pid, args.timeout)
            item = pick_output(entry, args.output_node)
            out = comfy_download(base, item, out_dir, stem)
            comfy_free(base)

            # Frame count must survive each pass or audio sync will drift.
            a, b = count_frames(src), count_frames(out)
            if a < 0 or b < 0:
                log("note: could not count frames for %s; check skipped" % stem)
            elif a != b:
                log("WARNING: %s frames %d -> %d (sync risk)" % (stem, a, b))

            if args.comfy_dir:
                # Our copy is complete and checked: remove ComfyUI's output
                # file (only if the sizes match) and the uploaded input copy.
                kind = item.get("type", "output")
                if kind in ("output", "temp"):
                    safe_remove(os.path.join(args.comfy_dir, kind),
                                item.get("subfolder", ""), item["filename"],
                                expect_size=os.path.getsize(out))
                safe_remove(os.path.join(args.comfy_dir, "input"), "", fname)
            nxt.append(out)
        cur = nxt


# ---------------------------------------------------------------------------
# Join stage
# ---------------------------------------------------------------------------

def last_video_dir(paths):
    """
    Pick the folder holding the newest restoration pass, falling back to
    the raw split scenes when no pass ran.

    Args:
        paths: dict of work paths.

    Returns:
        directory path.
    """
    passes = sorted(glob.glob(os.path.join(paths["wd"], "pass*_*")),
                    key=lambda p: int(re.search(r"pass(\d+)_",
                                                os.path.basename(p)).group(1)))
    return passes[-1] if passes else paths["scenes"]


def step_join(args, paths):
    """
    Join stage: concat scene files in order and mux the cleaned audio.

    Re-encodes to H.264 (concat demuxer cannot copy streams that differ
    between scenes). Audio comes from the single continuous cleaned wav,
    so scene boundaries cannot cause audio glitches.

    Args:
        args: parsed CLI args.
        paths: dict of work paths from make_paths().
    """
    vdir = last_video_dir(paths)
    files = sorted(f for f in glob.glob(os.path.join(vdir, "scene_*.*"))
                   if not f.endswith(".part"))
    if not files:
        sys.exit("join: no scene files in " + vdir)
    log("join: %d file(s) from %s" % (len(files), vdir))

    lst = os.path.join(paths["wd"], "concat.txt")
    with open(lst, "w") as fh:
        for f in files:
            p = os.path.abspath(f).replace("\\", "/").replace("'", "'\\''")
            fh.write("file '%s'\n" % p)

    cmd = FF + ["-f", "concat", "-safe", "0", "-i", lst]
    have_audio = os.path.exists(paths["audio_final"])
    if have_audio:
        cmd += ["-i", paths["audio_final"], "-map", "0:v:0", "-map", "1:a:0",
                "-c:a", "aac", "-b:a", "256k"]
    if args.grade:
        # Optional ffmpeg video filter chain for colour fixes, applied once
        # to the joined video (cheap; no need to redo the AI passes).
        cmd += ["-vf", args.grade]
    cmd += ["-c:v", "libx264", "-crf", str(args.crf), "-preset", "slow",
            "-pix_fmt", "yuv420p", args.output]
    run(cmd)
    log("wrote " + args.output)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def make_paths(args):
    """
    Compute and create the work directory layout.

    Args:
        args: parsed CLI args.

    Returns:
        dict with keys wd, scenes, audio_final.
    """
    stem = os.path.splitext(os.path.basename(args.input))[0]
    wd = args.workdir or (stem + "_work")
    os.makedirs(wd, exist_ok=True)
    return {"wd": wd,
            "scenes": os.path.join(wd, "scenes"),
            "audio_final": os.path.join(wd, "audio_4_final.wav")}


def record_command(wd):
    """
    Save the command line used for this run in the work folder, so each
    episode keeps a record of its settings (e.g. the --grade hue value).

    Writes two files:
      last_command.txt     - overwritten each run (the most recent command)
      command_history.txt  - appended each run, newest last

    Note: a later partial re-run (e.g. --steps join --grade ...) becomes the
    new last_command.txt; the history keeps the earlier full commands.

    Args:
        wd: work directory.
    """
    cmd = "python " + subprocess.list2cmdline(sys.argv)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(wd, "last_command.txt"), "w") as fh:
        fh.write("# %s\n%s\n" % (stamp, cmd))
    with open(os.path.join(wd, "command_history.txt"), "a") as fh:
        fh.write("# %s\n%s\n\n" % (stamp, cmd))


def main():
    """
    Parse arguments and run the selected stages in order.
    """
    ap = argparse.ArgumentParser(description="VHS restoration pipeline")
    ap.add_argument("input", nargs="?", help="captured video file")
    ap.add_argument("--list-nodes", metavar="WORKFLOW",
                    help="print node ids of an API workflow and exit")
    ap.add_argument("--steps", default="audio,split,restore,join",
                    help="comma list of stages to run")
    ap.add_argument("-w", "--workdir", help="work dir (default <name>_work)")
    ap.add_argument("-o", "--output", help="final file (default <name>_restored.mp4)")
    ap.add_argument("--force", action="store_true", help="redo existing outputs")
    # audio
    ap.add_argument("--mains", type=int, default=60, choices=(50, 60))
    ap.add_argument("--denoiser", default="deepfilter",
                    choices=("deepfilter", "resemble", "none"))
    ap.add_argument("--deepfilter-exe", default="deepFilter",
                    help="command or full path of deepFilter(.exe)")
    ap.add_argument("--resemble-enhance", action="store_true",
                    help="resemble: full enhance instead of denoise-only")
    ap.add_argument("--lufs", type=float, default=-16.0)
    ap.add_argument("--pre-lufs", type=float, default=None,
                    help="raise level to this LUFS before denoising (e.g. -24); "
                         "helps very quiet sources")
    ap.add_argument("--analyze-hum", action="store_true",
                    help="print spectral peaks of INPUT (video or wav) and exit")
    ap.add_argument("--hum-freqs",
                    help="comma list of notch frequencies in Hz (overrides mains)")
    ap.add_argument("--hum-width", type=float, default=6.0,
                    help="notch width in Hz (default 6)")
    ap.add_argument("--df-atten", type=float,
                    help="deepfilter max attenuation in dB (e.g. 12 keeps more music)")
    ap.add_argument("--pitch", type=float, default=None,
                    help="correct audio pitch by this frequency ratio without "
                         "changing speed (e.g. 1.108 = up ~1.8 semitones); "
                         "needs Rubber Band")
    ap.add_argument("--pitch-formant", choices=["shifted", "preserved"],
                    default="shifted",
                    help="with --pitch: 'shifted' (default) moves voice formants "
                         "too; 'preserved' keeps them")
    ap.add_argument("--reuse-denoised", action="store_true",
                    help="with --force: keep audio_3_denoised.wav and redo only "
                         "pitch/normalize (skips the slow denoise)")
    # split
    ap.add_argument("--deinterlace", action="store_true")
    ap.add_argument("--scene-threshold", type=float, default=27.0)
    ap.add_argument("--min-scene-frames", type=int, default=60)
    ap.add_argument("--max-scene-frames", type=int, default=240,
                    help="cut scenes longer than this (0 = never); keeps "
                         "each piece within VRAM")
    # restore
    ap.add_argument("--workflow", help="ComfyUI workflow, API format")
    ap.add_argument("--server", default="http://127.0.0.1:8188")
    ap.add_argument("--input-node", help="ID.field that takes the video name")
    ap.add_argument("--output-node", help="only accept output from this node id")
    ap.add_argument("--set", action="append", default=[],
                    help="override ID.field=value; {res} = pass resolution")
    ap.add_argument("--passes", nargs="+", default=["720", "1080"],
                    help="resolution value per pass (substituted for {res})")
    ap.add_argument("--comfy-dir",
                    help="ComfyUI folder containing output\\ and input\\; if "
                         "given, each result and uploaded scene is deleted "
                         "from ComfyUI after it has been copied here")
    ap.add_argument("--timeout", type=int, default=3600,
                    help="seconds per scene per pass")
    # join
    ap.add_argument("--crf", type=int, default=14)
    ap.add_argument("--grade",
                    help='ffmpeg -vf chain for colour fixes, e.g. "hue=h=25:s=0.9"')
    args = ap.parse_args()

    if args.list_nodes:
        list_nodes(args.list_nodes)
        return
    if not args.input:
        ap.error("input file required")
    # LUFS targets are always negative; a positive value is a typo (or a
    # shell that dropped the minus sign), so flip it instead of failing.
    for opt in ("pre_lufs", "lufs"):
        val = getattr(args, opt)
        if val is not None and val > 0:
            log("note: --%s must be negative; using %g" %
                (opt.replace("_", "-"), -val))
            setattr(args, opt, -val)
    if args.analyze_hum:
        analyze_hum(args.input)
        return
    if not args.output:
        args.output = os.path.splitext(os.path.basename(args.input))[0] + \
            "_restored.mp4"

    paths = make_paths(args)
    record_command(paths["wd"])
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    table = {"audio": step_audio, "split": step_split,
             "restore": step_restore, "join": step_join}
    for s in steps:
        if s not in table:
            ap.error("unknown step: " + s)
    for s in steps:
        log("== stage: " + s)
        table[s](args, paths)


if __name__ == "__main__":
    main()