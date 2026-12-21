"""Check the paper's release layout, local links and frozen inputs."""

import re
import subprocess
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
INDEX = False
FROZEN = {
    "data/bet_scores.csv": "7c7b8322f1f4247d5778315d5155db583924082343102b6c32b382d6dc7022cb",
    "data/bets.csv": "b4de1c0e1aefc995574b8f56c25ae731c6a36b91e97d2e45e275ae7b9bdb0fff",
    "data/clues.csv": "7252a3727f7764c52bb3dc54d019d4935a53ce2450ae839fc1f1888529b20315",
    "data/controls.csv": "c64f1ff0b77ada131b5455751fdf681cdca94fd238f9b7ccbfec1071137007a2",
    "data/controls_16way.csv": "02d5a1e71cee46ec8ec7f5201fc73a6eee2e2b41ae3cec66b478f745810f1e32",
    "data/design.json": "85ffb0a860129124fcccb7a6da5caca14763878227f03a67d6cc2facf1625776",
    "data/head_anatomy.csv": "8860d9cee16771494cd43208189abdf0e2b380f5c4f26e5dcff8ce56082146c7",
    "data/letters.csv": "05c49344e824b69ce586aad4c4a07d24236655835e4cea52ee922b057e8a5cd8",
    "data/mechanisms_scores.csv": "2f0993556fd5f912c3c232837612c72a4afa335bd7ad726ab6c0e50d810c77d4",
    "data/multiboard_bets.csv": "45ce45ba0fb688203a28e33fe96d2a7fa6e4efa6accdccca59297dc46b7c47a7",
    "data/ood_clues.csv": "5801b6d41b50f6599958b128e0e34e59498e6d1a516dad1200413522458a6e2e",
    "data/ood_scores_17b.csv": "c7bb73f25b6263526d0136b82e9ae5b2f76d5ef9481547e525328e5f2327c126",
    "data/ood_scores_4b.csv": "cd9e0891629b445b207a7bab641bfdcb0257d936e7884a20083c1aa86c832727",
    "data/qwen17b_discovery.csv": "c11d9d25e8c8afdb3c576c528c9dbdac8521105042a37f499d9fa4ab2b291a8f",
    "data/readouts.csv": "009daddce8bbe9add6089711e775236fbec89403e1e4d3e2c423461a90ad92fa",
    "data/scores.csv": "00e779118f222cc1ef89ea0ee43cf984b036ec57f432d59057575850230827e9",
    "data/screen.csv": "4beadf59f6fcccbc5dcf34dd340ba58cb7fb4cf8d4e779ac414527062ea723ba",
    "data/speaker.csv": "7bb8b66a975c0ee22ee297b07b31c297baf9028515b98b2593c1316e3303536b",
    "paper/assignments.svg": "ae8835a08bad0b72394471f8448e3c0a6735dcebff9ef782c5e0ac47bc33e332",
    "paper/betting.svg": "349fa0b4cd6a1c35474071cd40c1306532697d82c46b9119a6ebaea061af8825",
    "paper/boards.svg": "fd17a7e7db335d9e3913677acba2c2df1ed7cacfef6595f20878a95b472ff3ec",
    "paper/bounds.svg": "02fdb7fa1f4fe3c62b9909f562335abd3597e5a29a5dda07d6fc6f78b2c3a961",
    "paper/calibration.svg": "8a24b45de2ed171e9734b4830878f7c4bfb993214f272f4ac2f5e69d7f169fa7",
    "paper/controls_ood.svg": "58457ca6f4a63fbe626b3141786846a8dbfe71e352d395014b766369e2b791e6",
    "paper/distractors.svg": "fa578fae9a55a31885fa121e25d91afc3acf7192d3b808f4d097d42fa417578c",
    "paper/gain.svg": "b2c568256330818b5f0d39e5e2fb51f7f79135bd63d4757c4db7774c920a1db3",
    "paper/interaction.svg": "ce640c7b258433e3cc0d15edbfb7679ac26fa057e57c93c04861b2942baabcaa",
    "paper/mechanisms.svg": "cc4107ab826482c78acb791726fb6b33d6c0ac15e232321ef3c2410cbff1d13e",
    "paper/movies.svg": "7e8a365a5a63e5f0d3d2716f398a57b834b89cf340bb4daf35069fd90fb471b4",
    "paper/report.pdf": "2fadd7a184b4a2f994162cb9ee04a46ae2d46ca66ceec56739a7c1b506daea04",
    "paper/report.tex": "1e65dbe18baf62abc6e9b0dced250e15de93a21acf6dc16bd4680d8742b497b6",
    "paper/runner-up.svg": "9cc0ba5f606d7a053cdf2723b50475a4c7bde3cad43d5d9c6b4046a5bfdcde09",
    "paper/supplement.pdf": "68b37db7e905037a25df5ce1fa658314dc5e4d7efb3815b027abd898cfd6edf0",
    "paper/supplement.tex": "0f786e151d2acab401ef8d92365e44b5702d2f518b645c6b5f3a4d857257c3b3",
}
REQUIRED = set(FROZEN) | {
    ".github/dependabot.yml",
    ".github/workflows/ci.yml",
    ".gitignore",
    "README.md",
    "LICENSE",
    "NOTICE",
    "SECURITY.md",
    "CITATION.cff",
    "reproduce.py",
    "data/README.md",
    "paper/evidence.tex",
    "tests/test_layout.py",
    "tests/test_paper.py",
    "analysis/__init__.py",
    "analysis/audit.py",
    "analysis/clues.py",
    "analysis/bets.py",
    "analysis/extensions.py",
    "analysis/figures.py",
    "analysis/export.py",
}


def candidate_paths(index: bool = False) -> set[str]:
    options = ["--cached"]
    if not index:
        options.extend(["--others", "--exclude-standard"])
    output = subprocess.check_output(["git", "ls-files", "-z", *options], cwd=ROOT)
    paths = {name.decode() for name in output.split(b"\0") if name}
    if index:
        return paths
    return {name for name in paths if (ROOT / name).exists() or (ROOT / name).is_symlink()}


def nonregular_paths(paths: set[str], *, index: bool) -> set[str]:
    if not index:
        regular = set()
        for name in paths:
            file = ROOT / name
            if file.is_file() and file.resolve() == file:
                regular.add(name)
        return paths - regular

    output = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=ROOT)
    regular = set()
    for record in output.split(b"\0"):
        if record:
            metadata, name = record.split(b"\t", 1)
            mode, _, stage = metadata.split()
            if mode in {b"100644", b"100755"} and stage == b"0":
                regular.add(name.decode())
    return paths - regular


class Layout(unittest.TestCase):
    def test_release_tree(self):
        if (ROOT / ".git").exists():
            paths = candidate_paths(INDEX)
            self.assertFalse(nonregular_paths(paths, index=INDEX))
            self.assertEqual(paths, REQUIRED)
        else:
            self.assertFalse(INDEX, "The index check requires a Git checkout")
            self.assertTrue(all((ROOT / p).is_file() for p in REQUIRED))

    def contents(self, name):
        if INDEX:
            return subprocess.check_output(["git", "show", f":{name}"], cwd=ROOT)
        return (ROOT / name).read_bytes()

    def test_archive_identity(self):
        for name, expected in FROZEN.items():
            with self.subTest(name=name):
                self.assertEqual(sha256(self.contents(name)).hexdigest(), expected)

    def test_local_links(self):
        for name in ("README.md", "data/README.md", "SECURITY.md"):
            text = self.contents(name).decode()
            for link in re.findall(r"\]\(([^)]+)\)", text):
                url = urlsplit(link)
                if url.scheme or not url.path:
                    continue
                path = (ROOT / name).parent.joinpath(url.path).resolve().relative_to(ROOT)
                self.assertTrue(
                    str(path) in REQUIRED or any(path in Path(p).parents for p in REQUIRED), link
                )


if __name__ == "__main__":
    if "--index" in sys.argv:
        INDEX = True
        sys.argv.remove("--index")
    unittest.main()
