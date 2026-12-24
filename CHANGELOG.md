# ELG-FER v1.2.1

- Keep Stop Webcam and Quit responsive during camera startup and prediction. Clear the preview on Stop.
- Quit with the desktop button, Ctrl+Q or Command+Q on macOS.
- Cancel webcam startup in the browser and offline edition, including while waiting for permission.

# ELG-FER v1.2.0

- Fill the webcam preview on desktop, web and offline editions. Exit full screen with the on-screen control or Escape.
- Mirror front cameras while keeping rear cameras and photos in their original orientation.

# Epoch 4 research evaluation

- Added three-dataset test results, six transfer directions, pooled metrics and per-class confusion matrices.
- Added optional numbered training checkpoints. The deployed model is unchanged.

# ELG-FER v1.1.0

- Review current FER2013 and CK+48 results, per-expression metrics, confusion matrices and fine-tuning history.

# ELG-FER v1.0.0

- Run photo and webcam predictions locally in the browser.
- Explore the implemented architecture in SVG and PNG, and generate plots from the included aggregate FER2013 reports.
- Check the Python version of ELG-FER with `python -m elg_fer --version`.

Tested in Chrome on macOS with a sample photo and simulated webcam. Windows and Linux remain unverified. The macOS Tkinter launcher requires a local Python environment and checkpoint.
