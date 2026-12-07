restore_vhs.py - VHS restoration notes
======================================

Per-episode command (ComfyUI must be running first):

  python restore_vhs.py Episode.mp4 --mains 60 --df-atten 18
      --workflow seedvr2_lab_api.json --input-node 73.file --output-node 76
      --set "66_57.resize_type.multiplier={res}" --passes 3

Stages run in order: audio, split, restore, join. Each skips work whose output
already exists; --force redoes it; --steps picks stages (e.g. --steps join).
Work files live in <name>_work\. Final file: <name>_restored.mp4.
Re-running the same command after an interruption resumes where it stopped.

PER-EPISODE CHECKLIST
---------------------
1. Check colour (see COLOUR below) on one source frame before the long run.
2. Run the command above. Speed is a rough guess of 0.8 s per frame at 720p
   (about 25 minutes of processing per minute of video), but it was measured
   with other things using the GPU and varies with memory spill. Time the
   first few pieces of a new episode instead of trusting this figure.
3. Listen to <name>_work\audio_4_final.wav. If changing audio settings:
   python restore_vhs.py Episode.mp4 --steps audio --force --df-atten 18
   then rebuild the video with: --steps join
4. Check the final file in motion (top of frame flicker, character edges).

ARGUMENTS
---------
--mains 60
    Mains frequency for default hum notches (60, 120, 180 Hz...). This tape's
    real hum is the NTSC field rate (59.94 / 119.87 Hz) and is weak, so the
    defaults are adequate.

--workflow seedvr2_lab_api.json
    ComfyUI workflow exported with Workflow > Export (API). Uses SeedVR2 3B
    int8. In SeedVR2PostProcessing, color_correction_method = lab. Tested:
    none = worst colour halos, lab = best, wavelet = about the same as lab
    but slightly worse (and faster). adain not tried.

--input-node 73.file / --output-node 76
    LoadVideo "file" field / SaveVideo node. Node ids can change when the
    workflow is re-exported (the subgraph ids went from 66:57 to 66_57).
    ALWAYS run after re-exporting:
      python restore_vhs.py --list-nodes seedvr2_lab_api.json

--set "66_57.resize_type.multiplier={res}"
    Overrides a workflow value; {res} becomes the current pass value.
    66_57 = the scale-by-multiplier node.

--passes 3
    One value per pass, here a scale multiplier. 3 = 240p to 720p. A second
    pass of 1.5 (1080p) took about 6x longer, spilled into shared memory,
    and made flicker/ghosting more visible, so it is not used.

--df-atten 18
    (audio) DeepFilterNet attenuation limit in dB. Higher = cleaner but removes
    music (20 glitched on this tape). Lower = keeps music and noise.

--pre-lufs -24
    (audio, optional) Raises level before denoising. Made no audible
    difference on this tape. Positive values are auto-corrected to negative.

--hum-freqs / --hum-width / --analyze-hum
    Explicit hum notches. Find candidates on a music-free clip with
    --analyze-hum clip.wav. Music notes also appear as peaks - do not notch
    those.

--max-scene-frames 240   (default)
    Cuts long scenes into pieces so each fits VRAM. Lower (120) if Task Manager
    "Shared GPU memory" keeps climbing. Re-split: --steps split --force
    (also removes old pass folders).

--scene-threshold 27 / --min-scene-frames 60
    Scene detection. Raise threshold if tape glitches cause false cuts.

--grade "hue=h=25"
    (join) ffmpeg colour filter applied to the final video. No need to redo the
    AI passes: --steps join --grade "..." (add :s=0.9 to lower saturation).

--comfy-dir "D:\path\to\ComfyUI"
    Folder that contains ComfyUI's output\ and input\. After each piece is
    downloaded and checked, the script deletes ComfyUI's result file (only if
    its size matches our copy) and the uploaded input copy. Only works when
    ComfyUI runs on the same machine. Leave it out to keep ComfyUI's files.

--pitch 1.108 / --pitch-formant shifted|preserved / --reuse-denoised
    (audio) Fix a pitch error without changing speed or sync, using Rubber Band
    (ffmpeg "rubberband" filter or the rubberband command-line tool). The value
    is the frequency ratio: measure the same music in a good and a bad episode,
    ratio = good / bad. Applied after denoising, before loudness normalize.
    If voices sound chipmunk-like or boomy, try --pitch-formant preserved.
    To redo only this on an episode already converted:
      --steps audio join --force --reuse-denoised --pitch 1.108
    (keeps audio_3_denoised.wav, so the denoise is not repeated.)

--timeout 3600 / --crf 14
    Seconds per piece per pass / final H.264 quality.

RECORD OF SETTINGS
------------------
Each run writes <name>_work\last_command.txt (most recent command) and appends
to <name>_work\command_history.txt (every run, newest last). A later
"--steps join --grade ..." run becomes the last command, so look in the history
for the original full command. The --grade value in the last join is the
final colour correction used for that episode.

COLOUR
------
Hue error varies by recording, so check every episode. Method (does not depend
on seeing colour): measure the average hue of the orange fish ("Angel") in a
restored frame. Target is about 27 degrees (creator's reference video, Charity
Play: Angel 27.7, Dodger 12, water about 190; an earlier target of 23 was ~4
low). Hue shift needed = 27 - reading. In ffmpeg, positive h moves the water
toward blue and oranges toward yellow. Send a frame to Claude to have it
measured. The grade is absolute (not stacked): --steps join --grade "hue=h=N".
Angel alone is only a rough guide (lighting and backgrounds vary by scene).
Better: check Angel, Dodger and the water together; keep the water from going
green. Accuracy is about +-5 degrees, which is hard to see anyway.

Final grades used (total, applied at join):
  tape.mp4 first clip +25 (raw reading 359)   Birthday          +6
  Charity Play        +5                      Tuff Shark        +4
  Tucker Meets Pearl  -4                      Brave            -21
  Treasure Hunt      -19                      People           -10
  Eloise             -12                      Candy Theft       -6
  Toothache          -12
(Tuff, Tucker and Candy were tuned by eye against the reference; the rest by
Angel reading.)

Known limitation: SeedVR2 hallucinates illegible text (e.g. the "WATERVILLE
PERCH PATROL" sign). Workaround: plain ffmpeg lanczos upscale of the affected
pieces, then re-join.

AUDIO
-----
Chain: extract, notch hum, DeepFilterNet, loudness normalize (-16 LUFS).
audio_4_final.wav can sound noisier than audio_3_denoised.wav only because the
final step adds gain (about 14 dB here), which also raises leftover noise.
Compare files at equal loudness. Check loudness with:
  ffmpeg -i file.wav -af loudnorm=print_format=summary -f null -

TROUBLESHOOTING
---------------
- "comfy not responding": ComfyUI is busy loading/processing; the script waits.
- Workflow changed: rename or delete <name>_work\pass* folders, or old results
  are reused. Folders not starting with "pass" (e.g. old_pass1_3) are ignored.
- Join uses the newest pass folder; do not join while a pass is half done.
- Slow first piece with VRAM full: restart ComfyUI to clear cached models.
- DeepFilterNet import error: needs Python 3.10/3.11 (separate from ComfyUI's):
    python -m pip install "torch==2.0.1" "torchaudio==2.0.2" "numpy<2"
    python -m pip install deepfilternet soundfile requests "scenedetect[opencv]"
  (if opencv fails: "opencv-python<4.12").
- "deepFilter not found": the package went into a different Python. Use
  --deepfilter-exe "full\path\to\deepFilter.exe".
- ffprobe is not required (frame check falls back to ffmpeg).
- Quote --set values on Windows so the shell keeps them intact.