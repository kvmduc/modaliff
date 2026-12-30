#!/usr/bin/env python3
"""Extract the audio track and one video frame of every VGGSound clip listed in a split csv.

Inputs : --csv       VGGSound split csv, no header: "<youtube_id>_<start>.mp4,<label>"
         --archives  .tar.gz archives containing the VGGSound .mp4 clips (any member path)
Outputs: <audio-out>/<stem>.wav  mono, 16 kHz
         <frame-out>/<stem>.jpg  one 256x256 frame at t = 5 s (first frame if the seek fails)
         stem = mp4 file name without extension

Clips not listed in the csv are ignored; clips whose wav and jpg already exist are skipped.
Requires ffmpeg on PATH (or --ffmpeg).

    python -m data_pipeline.prepare_vggsound --csv <vggsound>/train.csv --archives <vggsound>/vggsound_*.tar.gz \
        --audio-out <vggsound>/train_audio --frame-out <vggsound>/train_frames
"""
import argparse
import csv
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path


def load_clip_names(csv_path):
    with open(csv_path, encoding="utf-8", newline="") as f:
        return {Path(row[0].strip()).name for row in csv.reader(f)
                if row and row[0].strip().lower().endswith(".mp4")}


def ffmpeg_extract(ffmpeg, video, audio_out, frame_out):
    """mono 16 kHz wav + one 256x256 jpg (t = 5 s, else first frame). Returns True on success."""
    audio_tmp = audio_out.with_name(audio_out.stem + ".tmp.wav")
    frame_tmp = frame_out.with_name(frame_out.stem + ".tmp.jpg")
    run = lambda cmd: subprocess.run(cmd, capture_output=True, text=True)  # noqa: E731

    ok = run([ffmpeg, "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(audio_tmp)]).returncode == 0
    if not ok or not audio_tmp.exists() or audio_tmp.stat().st_size == 0:
        audio_tmp.unlink(missing_ok=True)
        return False
    frame_cmd = ["-frames:v", "1", "-vf", "scale=256:256", "-q:v", "2", str(frame_tmp)]
    for seek in (["-ss", "5"], []):
        if run([ffmpeg, "-y", *seek, "-i", str(video), *frame_cmd]).returncode == 0 \
                and frame_tmp.exists() and frame_tmp.stat().st_size > 0:
            break
    else:
        audio_tmp.unlink(missing_ok=True)
        frame_tmp.unlink(missing_ok=True)
        return False
    audio_tmp.replace(audio_out)
    frame_tmp.replace(frame_out)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True, help="VGGSound split csv (train.csv / test.csv).")
    p.add_argument("--archives", required=True, nargs="+", help="VGGSound .tar.gz archives.")
    p.add_argument("--audio-out", required=True)
    p.add_argument("--frame-out", required=True)
    p.add_argument("--ffmpeg", default="ffmpeg")
    args = p.parse_args()

    wanted = load_clip_names(args.csv)
    audio_dir, frame_dir = Path(args.audio_out), Path(args.frame_out)
    audio_dir.mkdir(parents=True, exist_ok=True)
    frame_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(wanted)} clips listed in {args.csv}")

    for archive in args.archives:
        n_ok = n_fail = 0
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar:
                name = Path(member.name).name
                if not member.isfile() or name not in wanted:
                    continue
                stem = Path(name).stem
                audio_out, frame_out = audio_dir / f"{stem}.wav", frame_dir / f"{stem}.jpg"
                if audio_out.exists() and audio_out.stat().st_size > 0 \
                        and frame_out.exists() and frame_out.stat().st_size > 0:
                    continue
                src = tar.extractfile(member)
                if src is None:
                    n_fail += 1
                    continue
                with tempfile.TemporaryDirectory() as td:
                    video = Path(td) / name
                    with src, open(video, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    if ffmpeg_extract(args.ffmpeg, video, audio_out, frame_out):
                        n_ok += 1
                    else:
                        n_fail += 1
                        print(f"  [fail] {name}")
        print(f"{archive}: extracted {n_ok}, failed {n_fail}")


if __name__ == "__main__":
    main()
