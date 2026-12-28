# Test groups linked to R2R seeds

232 unique advisory groups.

| Model | Mean macro-F1 | Mean balanced accuracy | Exact match |
|---|---:|---:|---:|
| majority | 0.317 | 0.396 | 0.004 |
| logistic | 0.582 | 0.591 | 0.147 |
| neural | 0.578 | 0.585 | 0.203 |

## Differences by metric

| Metric | Majority F1 | Logistic F1 | Neural F1 | Neural only correct vs logistic | Logistic only correct vs neural |
|---|---:|---:|---:|---:|---:|
| AV | 0.291 | 0.554 | 0.550 | 8 | 11 |
| AC | 0.420 | 0.666 | 0.591 | 17 | 22 |
| PR | 0.275 | 0.515 | 0.514 | 8 | 11 |
| UI | 0.431 | 0.632 | 0.694 | 13 | 6 |
| S | 0.484 | 0.570 | 0.541 | 10 | 12 |
| C | 0.208 | 0.576 | 0.592 | 20 | 13 |
| I | 0.210 | 0.648 | 0.616 | 14 | 16 |
| A | 0.220 | 0.497 | 0.527 | 14 | 10 |

## Error review

The first group by ID illustrates each observed disagreement pattern. Excerpts may omit context. Counts cover the full slice.

### AV

Most frequent neural error: N → L+P (25 groups).

- BIT-pillow-2026-112395 — Both learned models missed. Reference N, neural L+P, logistic L+P, majority N.

  > Pillow tiled-TIFF decoder reads past tile buffer in copy4 (Unpack.c:1290) ### Summary Pillow's libImaging `_decodeTile` decoder, used to decode tiled TIFF images, allocates a per-tile buffer using `realloc(state->buffer, TIFFTileSize(tiff))`. After each `TIFFReadTile` it then iterates `tile_y` from 0 up to `current_tile_length` and calls the config

- BIT-pillow-2026-112398 — Only neural matched among the two learned models. Reference N, neural N, logistic L+P, majority N.

  > Pillow is a Python imaging library. Prior to 13.0.0, Pillow's FlashPix JPEG-tile decoder can write decoded scanlines beyond the allocated tile buffer. FlashPix (FPX) JPEG decoding selects raw mode LA with two bytes per pixel, while an unrecognized JPEG mode can be decoded as JCS_UNKNOWN with four components, causing ImagingJpegDecode to write four-

- BIT-virtualenv-2026-113717 — Only logistic matched among the two learned models. Reference N, neural L+P, logistic N, majority N.

  > virtualenv is a tool for creating isolated virtual python environments. Prior to 21.14.9, PipInvoke.get_pip_install_cmd() handles --seeder pip --download by calling get_wheel(download=False) and then allowing pip to consult the configured index, bypassing virtualenv's download_wheel() and verify_wheel_digest() path. When virtualenv's default-index

### AC

Most frequent neural error: H → L (45 groups).

- BIT-jupyterlab-2026-102904 — Only neural matched among the two learned models. Reference L, neural L, logistic H, majority L.

  > JupyterLab: Argument injection in JupyterLab extension uninstall exposes server-readable files and internal URLs JupyterLab's PyPI extension manager runs `python -m pip uninstall` with the extension name taken from the request body. `ExtensionHandler.post` validates the name for `cmd=install` but not for `cmd=uninstall`, so a name that begins with

- BIT-jupyterlab-2026-73626 — Both learned models missed. Reference L, neural H, logistic H, majority L.

  > JupyterLab: Allowlist/blocklist check in `PyPIExtensionManager.install()` not enforced for direct callers (missing `await`) The extension allowlist/blocklist check inside `PyPIExtensionManager.install()` was not enforced due to a missing await. For purposes of JupyterLab this was a secondary defense-in-depth check: `install()` was intended to enfor

- BIT-virtualenv-2026-113714 — Only logistic matched among the two learned models. Reference H, neural L, logistic H, majority L.

  > virtualenv is a tool for creating isolated virtual python environments. Prior to 21.14.9, download_wheel() writes package-index downloads directly into the reusable wheel/house cache before selecting a verification target from pip's textual Saved output. With default-index digest comparison enabled, a controlled package index can inject a misleadin

### PR

Most frequent neural error: L → N (26 groups).

- BIT-mlflow-2026-116691 — Only neural matched among the two learned models. Reference L, neural L, logistic N, majority N.

  > MLflow CrewAI autologging records LLM provider API keys in logged trace spans ### Summary `mlflow.crewai.autolog()` leaks CrewAI LLM provider API keys into MLflow trace telemetry. When a CrewAI `Agent` is instrumented with MLflow autologging, MLflow serializes the agent's `__dict__` and converts its fields to strings. The `llm` field contains the C

- BIT-pillow-2026-112896 — Both learned models missed. Reference L, neural N, logistic N, majority N.

  > Pillow is a Python imaging library. Prior to 13.0.0, Pillow's TIFF encoder can read beyond a ColorMap buffer when retained TIFF metadata has a plane size inconsistent with BitsPerSample. A small TIFF can be opened normally and then retain a crafted ColorMap that is reused when the image is saved. An application that re-encodes the attacker's TIFF w

- BIT-virtualenv-2026-102925 — Only logistic matched among the two learned models. Reference N, neural L, logistic N, majority N.

  > virtualenv bash and fish activation scripts execute commands embedded in paths ### Impact The generated `activate` (bash/zsh) and `activate.fish` scripts interpolate a `shlex.quote`-ed value into a position that quotes it a second time. The extra quotes terminate the quoted run early and leave part of the value parsed as shell code, so a path conta

### UI

Most frequent neural error: R → N (29 groups).

- BIT-pillow-2026-112396 — Only neural matched among the two learned models. Reference N, neural N, logistic R, majority N.

  > Pillow: Heap use-after-free when encoding TIFF to an in-memory buffer ### Summary Saving an image as TIFF to an in-memory buffer can trigger a heap use-after-free if libtiff rejects a tag at encode time. When `TIFFWriteScanline` fails, the encoder frees its output buffer but leaves the libtiff handle open. Later, when the encoder object is torn dow

- BIT-pillow-2026-112398 — Both learned models missed. Reference N, neural R, logistic R, majority N.

  > Pillow is a Python imaging library. Prior to 13.0.0, Pillow's FlashPix JPEG-tile decoder can write decoded scanlines beyond the allocated tile buffer. FlashPix (FPX) JPEG decoding selects raw mode LA with two bytes per pixel, while an unrecognized JPEG mode can be decoded as JCS_UNKNOWN with four components, causing ImagingJpegDecode to write four-

- BIT-pillow-2026-96639 — Only logistic matched among the two learned models. Reference N, neural R, logistic N, majority N.

  > Pillow multi-frame loaders can reuse stale native image storage after mode transitions ### Summary Pillow multi-frame image loaders can retain native `ImagingCore` storage allocated for one frame while changing the Python-side image `mode` and decoder tiles for a later frame. If frame 0 allocates storage for a narrow mode such as `L`, and a later f

### S

Most frequent neural error: U → C (21 groups).

- BIT-mlflow-2026-115886 — Both learned models missed. Reference U, neural C, logistic C, majority U.

  > MLflow: SSRF on unauthenticated MLflow servers via third-party scorer kwargs in the scorer invoke, register, and GenAI evaluate endpoints ### Summary MLflow's tracking server exposes `POST /ajax-api/3.0/mlflow/scorer/invoke` with **no authentication**, and the handler reflectively instantiates an attacker-named class from attacker-supplied JSON wit

- BIT-mlflow-2026-116690 — Only neural matched among the two learned models. Reference U, neural U, logistic C, majority U.

  > MLflow vulnerable to arbitrary file read on unauthenticated servers via prompt model version source ### Summary On MLflow tracking servers running without authentication, which is the default for mlflow server, a remote attacker can read arbitrary files from the server’s filesystem by creating a model version tagged as a prompt whose source is a sc

- BIT-virtualenv-2026-113721 — Only logistic matched among the two learned models. Reference U, neural C, logistic U, majority U.

  > virtualenv: Generated files can follow existing destination links ## Summary Generated activation files and pyvenv.cfg can follow existing links and write outside the requested environment. The template writer tests exists() before unlinking, which misses dangling symlinks; the configuration writer opens the existing path directly. Anthropic's OSS

### C

Most frequent neural error: L → H (20 groups).

- BIT-jupyterlab-2026-102904 — Only logistic matched among the two learned models. Reference L, neural H, logistic L, majority H.

  > JupyterLab: Argument injection in JupyterLab extension uninstall exposes server-readable files and internal URLs JupyterLab's PyPI extension manager runs `python -m pip uninstall` with the extension name taken from the request body. `ExtensionHandler.post` validates the name for `cmd=install` but not for `cmd=uninstall`, so a name that begins with

- BIT-jupyterlab-2026-73626 — Both learned models missed. Reference N, neural H, logistic H, majority H.

  > JupyterLab: Allowlist/blocklist check in `PyPIExtensionManager.install()` not enforced for direct callers (missing `await`) The extension allowlist/blocklist check inside `PyPIExtensionManager.install()` was not enforced due to a missing await. For purposes of JupyterLab this was a secondary defense-in-depth check: `install()` was intended to enfor

- BIT-virtualenv-2026-113714 — Only neural matched among the two learned models. Reference H, neural H, logistic N, majority H.

  > virtualenv is a tool for creating isolated virtual python environments. Prior to 21.14.9, download_wheel() writes package-index downloads directly into the reusable wheel/house cache before selecting a verification target from pip's textual Saved output. With default-index digest comparison enabled, a controlled package index can inject a misleadin

### I

Most frequent neural error: H → L (16 groups).

- BIT-jupyterlab-2026-102904 — Both learned models missed. Reference L, neural N, logistic H, majority N.

  > JupyterLab: Argument injection in JupyterLab extension uninstall exposes server-readable files and internal URLs JupyterLab's PyPI extension manager runs `python -m pip uninstall` with the extension name taken from the request body. `ExtensionHandler.post` validates the name for `cmd=install` but not for `cmd=uninstall`, so a name that begins with

- BIT-mlflow-2026-116690 — Only neural matched among the two learned models. Reference N, neural N, logistic H, majority N.

  > MLflow vulnerable to arbitrary file read on unauthenticated servers via prompt model version source ### Summary On MLflow tracking servers running without authentication, which is the default for mlflow server, a remote attacker can read arbitrary files from the server’s filesystem by creating a model version tagged as a prompt whose source is a sc

- BIT-virtualenv-2026-113715 — Only logistic matched among the two learned models. Reference H, neural L, logistic H, majority N.

  > virtualenv is a tool for creating isolated virtual python environments. Prior to 21.14.9, the stdlib venv creator reads generated pyvenv.cfg with str.splitlines() and merges parsed keys over virtualenv's selected configuration. An untrusted caller who influences the destination pathname can include a line-boundary character such as U+2028 to inject

### A

Most frequent neural error: L → H (22 groups).

- BIT-django-2026-15307 — Both learned models missed. Reference H, neural N, logistic N, majority H.

  > Django GeoDjango spatial lookups allow file writes and outbound requests through GDAL raster parsing An issue was discovered in Django 5.2 before 5.2.17 and 6.0 before 6.0.8. GeoDjango spatial lookups optimistically parse the right-hand-side value as a raster by passing it to the `django.contrib.gis.gdal.GDALRaster` constructor. Any value used in a

- BIT-pillow-2026-96642 — Only neural matched among the two learned models. Reference H, neural H, logistic N, majority H.

  > Pillow is a Python imaging library. Prior to 13.0.0, the TarIO initializer in src/PIL/TarIO.py accepts a negative octal member size and computes a backward seek that returns to the same 512-byte header. When the requested member name does not match, the parser repeatedly reads that header, consumes a full CPU core, and never returns. TarIO is reach

- BIT-pillow-2026-96643 — Only logistic matched among the two learned models. Reference H, neural L, logistic H, majority H.

  > Pillow is a Python imaging library. From 11.0.0 until 13.0.0, Exif.load() in src/PIL/Image.py repeatedly slices the remaining EXIF data while it begins with the six-byte Exif header. src/PIL/PngImagePlugin.py accepts an uncapped PNG eXIf chunk, so a file filled with repeated headers causes a new shrinking copy on every iteration and quadratic CPU w

## Interpretation limits

Text can omit deployment assumptions, privilege requirements or the affected security boundary. Sparse classes make individual errors influential. An advisory may describe several versions, and assessors can disagree. Exact match here compares all eight mapped labels. Merging labels can hide original differences. The R2R subset overlaps the full set and reflects package selection bias.
