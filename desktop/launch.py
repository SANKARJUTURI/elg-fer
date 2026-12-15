import sys
from pathlib import Path
from elg_fer.app import main

sys.argv = [sys.argv[0], str(Path(sys._MEIPASS) / "elg.pt")]
main()
