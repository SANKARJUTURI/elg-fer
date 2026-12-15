"""Build a portable offline HTML app and ZIP with Python 3.9+."""
import base64
import hashlib
import io
import tarfile
import urllib.request
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parent.parent
web = root / "web"
out = root / "dist"
out.mkdir(exist_ok=True)
cache = out / "runtime"
cache.mkdir(exist_ok=True)


def download(name, url):
    path = cache / name
    if not path.exists():
        with urllib.request.urlopen(url, timeout=90) as response:
            path.write_bytes(response.read())
    return path.read_bytes()


def encoded(data):
    return base64.b64encode(data).decode("ascii")


archive = download("ort.tgz", "https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.20.1.tgz")
if hashlib.sha256(archive).hexdigest() != "0a38facf0672dfaaeaf352e8a9f44533732b60b4af93b9dd507fe7c2d2be437b":
    raise ValueError("Unexpected ONNX Runtime archive")
with tarfile.open(fileobj=io.BytesIO(archive)) as package:
    def runtime(name):
        return package.extractfile("package/dist/" + name).read()
    js = runtime("ort.wasm.min.js").decode()
    loader = encoded(runtime("ort-wasm-simd-threaded.mjs"))
    wasm = encoded(runtime("ort-wasm-simd-threaded.wasm"))

inference = (web / "inference.js").read_text()
ui = (web / "predict.js").read_text()
# Inline both modules into one scope for the file:// build.
predict = (web / "resize.js").read_text() + inference + "\n" + ui.replace("const size = 128;", "")
predict = "\n".join(line for line in predict.splitlines()
                    if not line.startswith(("import ", "ort.env.wasm.wasmPaths")))
for name in ("face-detection-yunet.onnx", "elg-fer.onnx"):
    source = f'new URL("./{name}", import.meta.url).href'
    assert source in predict
    predict = predict.replace(source, f'bytes("{encoded((web / name).read_bytes())}")')
policy = (web / "elg-fer.policy.json").read_text()
predict = (predict[:predict.index("async function loadPolicy")] +
           "function loadPolicy() { return " + policy.strip() + "; }\n" +
           predict[predict.index("async function classify"):])
detector = (web / "face-detector.js").read_text()
scripts = f"""<script>{js}
</script><script type="module">
function bytes(data) {{
  const raw = atob(data);
  const result = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; ++i) result[i] = raw.charCodeAt(i);
  return result;
}}
const binary = new Blob([bytes("{wasm}")], {{type:"application/wasm"}});
ort.env.wasm.wasmPaths = {{wasm: URL.createObjectURL(binary), mjs: URL.createObjectURL(new Blob([bytes("{loader}")], {{type:"text/javascript"}}))}};
{detector}
{predict}
</script>"""
html = (root / "index.html").read_text().replace('<script type="module" src="./web/predict.js?v=4"></script>', scripts)
start = html.index('<a href="./metrics.html">')
html = html[:start] + "Offline edition" + html[html.index("</header>", start):]
app = out / "ELG-FER.html"
app.write_text(html, encoding="utf-8")
with ZipFile(out / "ELG-FER.zip", "w", ZIP_DEFLATED) as bundle:
    bundle.write(app, app.name)
    bundle.write(web / "face-detection-yunet.LICENSE", "YuNet-LICENSE.txt")
    for name in ("LICENSE", "ThirdPartyNotices.txt"):
        bundle.writestr("ONNX-" + name, download(name,
            "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.20.1/" + name))
    bundle.writestr("Read me.txt", "Extract the ZIP and open ELG-FER.html in current Chrome or Edge. "
                    "Allow camera access for webcam mode. Photos and video stay local. "
                    "Scores describe predicted expressions and cannot establish how someone feels.")
print(out / "ELG-FER.zip")
