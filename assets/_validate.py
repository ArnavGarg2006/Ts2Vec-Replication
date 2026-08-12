"""Validate the README animation assets.

Checks each SVG parses as XML, declares a viewBox, and avoids constructs that
do not render when GitHub serves the file through an <img> tag.
"""

import glob
import os
import re
import sys
import xml.etree.ElementTree as ET

# Things that silently break inside <img>-rendered SVG.
UNSAFE = [
    (r"<script", "scripts are stripped by GitHub and never execute"),
    (r'xlink:href\s*=\s*"https?:', "external references are blocked"),
    (r'href\s*=\s*"https?://[^"]+\.(png|jpg|svg)', "external images are blocked"),
    (r"@import", "external stylesheet imports are blocked"),
    (r"animation:[^;}]*\br\s*:", "CSS cannot animate the r attribute in Safari"),
]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    files = sorted(glob.glob(os.path.join(here, "*.svg")))
    if not files:
        print("no SVGs found")
        return 1

    bad = 0
    for path in files:
        name = os.path.basename(path)
        raw = open(path, encoding="utf-8").read()
        problems = []
        try:
            root = ET.parse(path).getroot()
            nodes = sum(1 for _ in root.iter())
            if not root.get("viewBox"):
                problems.append("missing viewBox (will not scale)")
            if not root.get("role") and not root.get("aria-label"):
                problems.append("no aria-label (inaccessible)")
        except ET.ParseError as e:
            print(f"{name:<24} XML PARSE ERROR: {e}")
            bad += 1
            continue

        # CSS animating a geometry presentation attribute (r/cx/cy/width/...)
        # is unsupported in Safari. Matches single-line keyframes too, which an
        # earlier version of this check missed.
        for block in re.findall(r"@keyframes[^{]*\{(.*?)\}\s*(?:\n|$)", raw, re.S):
            for attr in ("r", "cx", "cy", "width", "height", "x", "y"):
                if re.search(r"[{;]\s*" + attr + r"\s*:", block):
                    problems.append(
                        f"keyframe animates the `{attr}` attribute via CSS "
                        "(no effect in Safari; use SMIL <animate> instead)"
                    )
        for pattern, why in UNSAFE:
            if re.search(pattern, raw, re.I):
                problems.append(why)

        anims = len(re.findall(r"@keyframes", raw)) + len(re.findall(r"<animate", raw))
        status = "OK " if not problems else "WARN"
        print(f"{name:<24} {status} {nodes:>4} nodes  {os.path.getsize(path) / 1024:5.1f} KB  "
              f"{anims:>2} animations")
        for p in problems:
            print(f"{'':<24}      ! {p}")
            bad += 1

    print(f"\n{len(files)} assets checked, {bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
