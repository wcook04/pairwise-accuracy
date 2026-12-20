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
    "data/bets.csv": "b4de1c0e1aefc995574b8f56c25ae731c6a36b91e97d2e45e275ae7b9bdb0fff",
    "data/clues.csv": "7252a3727f7764c52bb3dc54d019d4935a53ce2450ae839fc1f1888529b20315",
    "data/controls.csv": "c64f1ff0b77ada131b5455751fdf681cdca94fd238f9b7ccbfec1071137007a2",
    "data/letters.csv": "05c49344e824b69ce586aad4c4a07d24236655835e4cea52ee922b057e8a5cd8",
    "data/readouts.csv": "009daddce8bbe9add6089711e775236fbec89403e1e4d3e2c423461a90ad92fa",
    "data/scores.csv": "00e779118f222cc1ef89ea0ee43cf984b036ec57f432d59057575850230827e9",
    "data/screen.csv": "4beadf59f6fcccbc5dcf34dd340ba58cb7fb4cf8d4e779ac414527062ea723ba",
    "data/speaker.csv": "7bb8b66a975c0ee22ee297b07b31c297baf9028515b98b2593c1316e3303536b",
    "paper/gain.svg": "b2c568256330818b5f0d39e5e2fb51f7f79135bd63d4757c4db7774c920a1db3",
    "paper/report.pdf": "c75d73f625ae81d4d1df0a9643d3bc78660cad9026b19cc01c6272419927739d",
    "paper/report.tex": "1d9c5f35cbfbc97db7ee96670e6f12835378b917493d96306d3d7b62d7dbffa1",
    "paper/runner-up.svg": "9cc0ba5f606d7a053cdf2723b50475a4c7bde3cad43d5d9c6b4046a5bfdcde09",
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
    "analysis/clues.py",
    "analysis/bets.py",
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
