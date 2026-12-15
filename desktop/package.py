"""Stage a clean disk image without Finder metadata from the project folder."""
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

with TemporaryDirectory(prefix="elg-fer-") as staging:
    app = Path(staging) / "ELG-FER.app"
    run(["ditto", "--noextattr", "--norsrc", "dist/ELG-FER.app", app], check=True)
    run(["codesign", "--force", "--deep", "--sign", "-", app], check=True)
    run(["codesign", "--verify", "--deep", "--strict", app], check=True)
    (Path(staging) / "Applications").symlink_to("/Applications")
    run(["hdiutil", "create", "-ov", "-format", "UDZO", "-volname", "ELG-FER",
         "-srcfolder", staging, "dist/ELG-FER.dmg"], check=True)
