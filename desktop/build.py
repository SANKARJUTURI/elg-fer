"""Build on the target OS from the repository root."""
import platform
from pathlib import Path
import shutil
import subprocess
import sys

name = "ELG-FER"
system = platform.system()
output = Path("dist") / "portable"
folder = output / name
args = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--windowed",
        "--name", name, "--paths", ".", "--distpath", str(output),
        "--workpath", "dist/portable-work", "--specpath", "dist",
        "--exclude-module", "torch", "--exclude-module", "torchvision",
        "--exclude-module", "timm", "--exclude-module", "elg_fer.data",
        "--exclude-module", "elg_fer.model"]
for asset in ("elg-fer.onnx", "elg-fer.policy.json", "face-detection-yunet.onnx",
              "face-detection-yunet.LICENSE"):
    args.extend(["--add-data", f"{Path('web', asset).resolve()}:web"])
subprocess.run([*args, str(Path("desktop/portable.py").resolve())], check=True)
archive = str(output / f"{name}-{system}-{platform.machine()}")
if system == "Darwin":
    folder = output / "ELG-FER.app"
    subprocess.run(["plutil", "-replace", "NSCameraUsageDescription", "-string",
                    "Process webcam frames locally for expression prediction.",
                    folder / "Contents/Info.plist"], check=True)
    subprocess.run(["codesign", "--force", "--deep", "--sign", "-", folder], check=True)
    executable = folder / "Contents/MacOS" / name
else:
    executable = folder / (name + ".exe" if system == "Windows" else name)
subprocess.run([executable.resolve(), "--self-test"], check=True, timeout=120)
if system == "Darwin":
    subprocess.run(["ditto", "-c", "-k", "--keepParent", folder, archive + ".zip"], check=True)
else:
    shutil.make_archive(archive, "zip" if system == "Windows" else "gztar", output, folder.name)
