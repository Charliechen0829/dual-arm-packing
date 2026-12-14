"""Render the GitHub preview from a real SFT recording and matching sensor log."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from imageio_ffmpeg import get_ffmpeg_exe

NAMES = [
    "Enable cell",
    "Move empty basket",
    "Load red",
    "Load blue",
    "Load green",
    "Deliver full basket",
    "Release and confirm",
]
HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 960
PlayResY: 480
ScaledBorderAndShadow: yes
[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Body,DejaVu Sans,22,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
"""


def stamp(sec):
    return f"0:{int(sec // 60):02d}:{sec % 60:05.2f}"


def captions(rows):
    events = [0] + [next(r["sim_time"] for r in rows if r["stage"] == n) for n in range(1, 8)]
    end = events[-1] + 2
    drop = next(r["sim_time"] for r in rows if r["drops"])
    grasp = next(r["sim_time"] for r in rows if r["regained_grip"])
    lines = [HEADER]

    def label(t0, t1, x, y, txt, color="FFFFFF", size=22, bold=0):
        style = f"{{\\pos({x},{y})\\1c&H{color}&\\fs{size}\\b{bold}}}"
        lines.append(f"Dialogue: 0,{stamp(t0)},{stamp(t1)},Body,,0,0,0,,{style}{txt}\n")

    mint, muted = "B3E968", "BFAF9F"
    label(0, end, 705, 24, "DUAL UR5e    /    4×", mint, 18, 1)
    label(0, end, 705, 52, "Neso-4B + LoRA", size=29, bold=1)
    for i, name in enumerate(NAMES):
        y = 114 + i * 39
        for a, b, c, bold in (
            (0, events[i], muted, 0),
            (events[i], events[i + 1], "FFFFFF", 1),
            (events[i + 1], end, mint, 0),
        ):
            if b <= a:
                continue
            label(a, b, 705, y, f"{i + 1:02d}", c, 19, bold)
            label(a, b, 740, y, name, c, 20, bold)
    label(0, drop, 705, 410, "Bimanual packing", size=21, bold=1)
    label(drop, grasp, 705, 410, "Grasp lost", "6FA4FF", 23, 1)
    label(grasp, events[3] + 1, 705, 410, "Regrasp confirmed", mint, 21, 1)
    label(events[3] + 1, events[-1], 705, 410, "Packing resumed", size=21, bold=1)
    label(events[-1], end, 705, 410, "All 7 complete", mint, 23, 1)
    label(0, end, 705, 445, "TEST SEED    5058102", muted, 16, 1)
    return "".join(lines)


def main(folder, dest):
    rows = list(map(json.loads, (folder / "steps.jsonl").read_text().splitlines()))
    assert len(rows) == 1224 and all(r["actor"] == "sft" for r in rows) and rows[-1]["success"]
    with TemporaryDirectory() as d:
        file = Path(d) / "events.ass"
        file.write_text(captions(rows))
        fx = (
            f"[0:v]select='not(mod(n,8))',crop=524:370:138:48,scale=680:480:flags=lanczos,"
            f"setsar=1,pad=960:480:0:0:color=0x101e29,ass={file},setpts=N/(10*TB),fps=10,"
            "tpad=stop_mode=clone:stop_duration=1.5,split[a][b];[a]palettegen=stats_mode=full[p];"
            "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
        )
        subprocess.run(
            [
                get_ffmpeg_exe(),
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(folder / "episode.mp4"),
                "-filter_complex",
                fx,
                "-loop",
                "0",
                str(dest),
            ],
            check=True,
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
