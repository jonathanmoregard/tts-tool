"""Concatenate MP3 chunks via the ffmpeg concat demuxer (-c copy, no re-encode).

Silence between chunks is inserted as silent MP3s: Fish s2-pro ignores a pause
tag at the end of a text, so a pause at a chunk edge would otherwise be lost.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path


class StitchError(RuntimeError):
    pass


_SILENCE_BITRATE = "128k"
_SILENCE_SAMPLE_RATE = "22050"


def _generate_silence(tmpdir: Path, seconds: float) -> Path:
    """Render `seconds` of silent MP3 at the same bitrate / sample rate
    Fish s2-pro emits, so the concat demuxer doesn't have to re-encode."""
    out = tmpdir / f"silence-{seconds:.3f}s.mp3"
    if out.exists():
        return out
    result = subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi",
            "-i", f"anullsrc=r={_SILENCE_SAMPLE_RATE}:cl=mono",
            "-t", f"{seconds}",
            "-b:a", _SILENCE_BITRATE,
            str(out),
        ],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise StitchError(
            f"ffmpeg silence generation failed: {result.stderr.strip()}"
        )
    return out


def stitch_mp3s(
    parts: list[Path] | list[tuple[Path, float]],
    output: Path,
) -> None:
    """Concatenate `parts` into `output`. A part is a `Path` or a
    `(Path, silence_after_seconds)` tuple; the tuple adds that much silence
    after the part, except after the last one."""
    if not parts:
        raise StitchError("no inputs to stitch")
    if shutil.which("ffmpeg") is None:
        raise StitchError("ffmpeg not on PATH")

    normalized: list[tuple[Path, float]] = []
    for entry in parts:
        if isinstance(entry, tuple):
            normalized.append((entry[0], float(entry[1])))
        else:
            normalized.append((entry, 0.0))

    with tempfile.TemporaryDirectory(prefix="tts-tool-stitch-") as td:
        td_path = Path(td)
        silences: dict[float, Path] = {}

        def silence_for(secs: float) -> Path:
            if secs not in silences:
                silences[secs] = _generate_silence(td_path, secs)
            return silences[secs]

        list_path = td_path / "concat.txt"
        with list_path.open("w", encoding="utf-8") as f:
            for i, (p, sil_after) in enumerate(normalized):
                abs_p = str(p.resolve()).replace("'", r"'\''")
                f.write(f"file '{abs_p}'\n")
                is_last = i == len(normalized) - 1
                if sil_after > 0 and not is_last:
                    abs_sil = str(silence_for(sil_after).resolve()).replace("'", r"'\''")
                    f.write(f"file '{abs_sil}'\n")

        result = subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0",
                "-i", str(list_path),
                "-c", "copy",
                str(output),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise StitchError(f"ffmpeg failed: {result.stderr.strip() or 'unknown'}")
