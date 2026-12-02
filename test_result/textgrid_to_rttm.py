
"""Convert Praat long-format TextGrid annotations into RTTM reference files.

Each tier is treated as one speaker. Every interval with a non-empty transcript
becomes a SPEAKER segment; intervals whose whole text is an annotation marker
such as "<%>", "<$>" or "<#>" are skipped (they were excluded from the
AISHELL-4 references shipped in data/AISHELL-4/test/TextGrid as well).

Usage:
    uv run test_result/textgrid_to_rttm.py --textgrid-dir data/AliMeeting/Test_Ali/Test_Ali_far/textgrid_dir
"""

import argparse
import re
from pathlib import Path

MARKUP_RE = re.compile(r"^<[^<>]+>$")


def parse_textgrid(path):
    """Return [(start, end, speaker), ...] for every speech interval."""
    segments = []
    tier_class = None
    tier_name = None
    in_intervals = False
    start = end = None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()

        if line.startswith("class = "):
            tier_class = parse_string(line)
            tier_name = None
            in_intervals = False
        elif line.startswith("name = "):
            tier_name = parse_string(line)
        elif line.startswith("intervals:"):
            in_intervals = True
        elif in_intervals and line.startswith("xmin = "):
            start = float(line[len("xmin = "):])
        elif in_intervals and line.startswith("xmax = "):
            end = float(line[len("xmax = "):])
        elif in_intervals and line.startswith("text = "):
            text = parse_string(line)
            if (
                tier_class == "IntervalTier"
                and tier_name
                and start is not None
                and end is not None
                and end > start
            ):
                stripped = text.strip()
                if stripped and not MARKUP_RE.fullmatch(stripped):
                    segments.append((start, end, tier_name))
            start = end = None

    return segments


def parse_string(line):
    """Extract the quoted value from a Praat attribute line."""
    match = re.match(r'\w+ = "(.*)"\s*$', line)
    return match.group(1).replace('""', '"') if match else ""


def write_rttm(path, uri, segments):
    lines = [
        f"SPEAKER {uri} 1 {start:.4f} {end - start:.4f} <NA> <NA> {speaker} <NA> <NA>"
        for start, end, speaker in segments
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--textgrid-dir", required=True, help="directory containing *.TextGrid files")
    parser.add_argument("--output-dir", default=None, help="RTTM output directory (default: --textgrid-dir)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    textgrid_dir = Path(args.textgrid_dir)
    output_dir = Path(args.output_dir) if args.output_dir else textgrid_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(textgrid_dir.glob("*.TextGrid"))
    if not paths:
        raise SystemExit(f"no .TextGrid files found in {textgrid_dir}")

    for path in paths:
        out_path = output_dir / f"{path.stem}.rttm"
        if out_path.exists() and not args.overwrite:
            print(f"skip (exists): {out_path.name}")
            continue

        segments = parse_textgrid(path)
        write_rttm(out_path, path.stem, segments)
        speakers = len({speaker for _, _, speaker in segments})
        speech = sum(end - start for start, end, _ in segments)
        print(f"{path.name}: {len(segments)} segments, {speakers} speakers, {speech:.1f}s speech")

    print(f"reference RTTMs -> {output_dir}")


if __name__ == "__main__":
    main()
