from PyInstaller.utils.hooks import collect_dynamic_libs
a = Analysis(["launch.py"], pathex=["."], binaries=collect_dynamic_libs("torchvision", search_patterns=["*.so"]),
    datas=[("../runs/class-balance/elg.pt", "."), ("../web/face-detection-yunet.*", "web")],
    excludes=["matplotlib", "pandas", "scipy", "IPython", "pytest", "tensorboard"])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ELG-FER", console=False)
coll = COLLECT(exe, a.binaries, a.datas, name="ELG-FER")
app = BUNDLE(coll, name="ELG-FER.app", bundle_identifier="com.sankarjuturi.elgfer",
    version="1.2.1", info_plist={"NSCameraUsageDescription": "Show expression predictions on live webcam frames processed locally."})
