# All test groups

924 unique advisory groups.

| Model | Mean macro-F1 | Mean balanced accuracy | Exact match |
|---|---:|---:|---:|
| majority | 0.310 | 0.396 | 0.001 |
| logistic | 0.636 | 0.636 | 0.147 |
| neural | 0.619 | 0.617 | 0.174 |

## Differences by metric

| Metric | Majority F1 | Logistic F1 | Neural F1 | Neural only correct vs logistic | Logistic only correct vs neural |
|---|---:|---:|---:|---:|---:|
| AV | 0.298 | 0.632 | 0.580 | 28 | 29 |
| AC | 0.438 | 0.643 | 0.611 | 58 | 51 |
| PR | 0.248 | 0.564 | 0.558 | 50 | 44 |
| UI | 0.436 | 0.701 | 0.717 | 34 | 37 |
| S | 0.457 | 0.721 | 0.672 | 44 | 64 |
| C | 0.206 | 0.637 | 0.624 | 53 | 64 |
| I | 0.208 | 0.636 | 0.622 | 67 | 74 |
| A | 0.186 | 0.553 | 0.570 | 47 | 40 |

## Error review

The first group by ID illustrates each observed disagreement pattern. Excerpts may omit context. Counts cover the full slice.

### AV

Most frequent neural error: N → L+P (64 groups).

- BIT-pillow-2026-112395 — Both learned models missed. Reference N, neural L+P, logistic L+P, majority N.

  > Pillow tiled-TIFF decoder reads past tile buffer in copy4 (Unpack.c:1290) ### Summary Pillow's libImaging `_decodeTile` decoder, used to decode tiled TIFF images, allocates a per-tile buffer using `realloc(state->buffer, TIFFTileSize(tiff))`. After each `TIFFReadTile` it then iterates `tile_y` from 0 up to `current_tile_length` and calls the config

- BIT-pillow-2026-112398 — Only neural matched among the two learned models. Reference N, neural N, logistic L+P, majority N.

  > Pillow is a Python imaging library. Prior to 13.0.0, Pillow's FlashPix JPEG-tile decoder can write decoded scanlines beyond the allocated tile buffer. FlashPix (FPX) JPEG decoding selects raw mode LA with two bytes per pixel, while an unrecognized JPEG mode can be decoded as JCS_UNKNOWN with four components, causing ImagingJpegDecode to write four-

- BIT-virtualenv-2026-113717 — Only logistic matched among the two learned models. Reference N, neural L+P, logistic N, majority N.

  > virtualenv is a tool for creating isolated virtual python environments. Prior to 21.14.9, PipInvoke.get_pip_install_cmd() handles --seeder pip --download by calling get_wheel(download=False) and then allowing pip to consult the configured index, bypassing virtualenv's download_wheel() and verify_wheel_digest() path. When virtualenv's default-index

### AC

Most frequent neural error: H → L (148 groups).

- BIT-airflow-2026-82355 — Both learned models missed. Reference H, neural L, logistic L, majority L.

  > When a request to the Airflow core API carries both a session cookie and an explicit `Authorization: Bearer` token, Airflow resolves the caller from the cookie and ignores the bearer token, inverting the intended precedence of bearer over cookie. The request then executes -- and is recorded in the audit log -- as the cookie's principal rather than

- BIT-django-2026-15337 — Only logistic matched among the two learned models. Reference L, neural H, logistic L, majority L.

  > Django: Potential denial of service in check_for_language() An issue was discovered in Django 5.2 before 5.2.17, 6.0 before 6.0.8 and 6.1a1 through 6.1rc1 before stable 6.1 `django.utils.translation.check_for_language()` is subject to a potential denial-of-service attack when given many distinct, very long language codes, which are retained as keys

- BIT-jupyterlab-2026-102904 — Only neural matched among the two learned models. Reference L, neural L, logistic H, majority L.

  > JupyterLab: Argument injection in JupyterLab extension uninstall exposes server-readable files and internal URLs JupyterLab's PyPI extension manager runs `python -m pip uninstall` with the extension name taken from the request body. `ExtensionHandler.post` validates the name for `cmd=install` but not for `cmd=uninstall`, so a name that begins with

### PR

Most frequent neural error: L → N (91 groups).

- BIT-airflow-2026-67260 — Both learned models missed. Reference N, neural L, logistic L, majority N.

  > Apache Airflow scheduler unsafely deserializes human-in-the-loop task next_kwargs Apache Airflow 3.3.0 moved human-in-the-loop tasks from the triggerer to a new `awaiting_input` task state swept by the scheduler. That sweep deserializes the task instance's `next_kwargs` without an allow-list, so a Dag author — who controls that value through the ta

- BIT-mlflow-2026-116691 — Only neural matched among the two learned models. Reference L, neural L, logistic N, majority N.

  > MLflow CrewAI autologging records LLM provider API keys in logged trace spans ### Summary `mlflow.crewai.autolog()` leaks CrewAI LLM provider API keys into MLflow trace telemetry. When a CrewAI `Agent` is instrumented with MLflow autologging, MLflow serializes the agent's `__dict__` and converts its fields to strings. The `llm` field contains the C

- BIT-virtualenv-2026-102925 — Only logistic matched among the two learned models. Reference N, neural L, logistic N, majority N.

  > virtualenv bash and fish activation scripts execute commands embedded in paths ### Impact The generated `activate` (bash/zsh) and `activate.fish` scripts interpolate a `shlex.quote`-ed value into a position that quotes it a second time. The extra quotes terminate the quoted run early and leave part of the value parsed as shell code, so a path conta

### UI

Most frequent neural error: R → N (102 groups).

- BIT-brotli-2026-111497 — Only logistic matched among the two learned models. Reference N, neural R, logistic N, majority N.

  > Brotli: Out-of-bounds write in the Brotli decoder ("Node2Shell") also affects the PyPI Brotli package A buffer overflow vulnerability in the Brotli decoder (c/dec/decode.c) in Google Brotli versions 1.0.3 through 1.2.0 on all platforms allows a remote unauthenticated attacker to corrupt adjacent decoder state memory, disclose sensitive memory conte

- BIT-pillow-2026-112396 — Only neural matched among the two learned models. Reference N, neural N, logistic R, majority N.

  > Pillow: Heap use-after-free when encoding TIFF to an in-memory buffer ### Summary Saving an image as TIFF to an in-memory buffer can trigger a heap use-after-free if libtiff rejects a tag at encode time. When `TIFFWriteScanline` fails, the encoder frees its output buffer but leaves the libtiff handle open. Later, when the encoder object is torn dow

- BIT-pillow-2026-112398 — Both learned models missed. Reference N, neural R, logistic R, majority N.

  > Pillow is a Python imaging library. Prior to 13.0.0, Pillow's FlashPix JPEG-tile decoder can write decoded scanlines beyond the allocated tile buffer. FlashPix (FPX) JPEG decoding selects raw mode LA with two bytes per pixel, while an unrecognized JPEG mode can be decoded as JCS_UNKNOWN with four components, causing ImagingJpegDecode to write four-

### S

Most frequent neural error: U → C (101 groups).

- BIT-airflow-2026-82355 — Only logistic matched among the two learned models. Reference U, neural C, logistic U, majority U.

  > When a request to the Airflow core API carries both a session cookie and an explicit `Authorization: Bearer` token, Airflow resolves the caller from the cookie and ignores the bearer token, inverting the intended precedence of bearer over cookie. The request then executes -- and is recorded in the audit log -- as the cookie's principal rather than

- BIT-mlflow-2026-115886 — Both learned models missed. Reference U, neural C, logistic C, majority U.

  > MLflow: SSRF on unauthenticated MLflow servers via third-party scorer kwargs in the scorer invoke, register, and GenAI evaluate endpoints ### Summary MLflow's tracking server exposes `POST /ajax-api/3.0/mlflow/scorer/invoke` with **no authentication**, and the handler reflectively instantiates an attacker-named class from attacker-supplied JSON wit

- BIT-mlflow-2026-116690 — Only neural matched among the two learned models. Reference U, neural U, logistic C, majority U.

  > MLflow vulnerable to arbitrary file read on unauthenticated servers via prompt model version source ### Summary On MLflow tracking servers running without authentication, which is the default for mlflow server, a remote attacker can read arbitrary files from the server’s filesystem by creating a model version tagged as a prompt whose source is a sc

### C

Most frequent neural error: L → H (80 groups).

- BIT-airflow-2026-59242 — Both learned models missed. Reference L, neural H, logistic H, majority H.

  > Apache Airflow XCom API permits unsafe deserialization through JSON string literals Apache Airflow's XCom `GET /api/v2/{...}/xcomEntries/{key}?deserialize=true` endpoint passed a string-literal payload through `BaseXCom.deserialize_value` without the `_check_forbidden_xcom_keys` guard, allowing an authenticated API user with XCom write-and-read acc

- BIT-airflow-2026-67260 — Only neural matched among the two learned models. Reference L, neural L, logistic H, majority H.

  > Apache Airflow scheduler unsafely deserializes human-in-the-loop task next_kwargs Apache Airflow 3.3.0 moved human-in-the-loop tasks from the triggerer to a new `awaiting_input` task state swept by the scheduler. That sweep deserializes the task instance's `next_kwargs` without an allow-list, so a Dag author — who controls that value through the ta

- BIT-brotli-2026-111497 — Only logistic matched among the two learned models. Reference H, neural N, logistic H, majority H.

  > Brotli: Out-of-bounds write in the Brotli decoder ("Node2Shell") also affects the PyPI Brotli package A buffer overflow vulnerability in the Brotli decoder (c/dec/decode.c) in Google Brotli versions 1.0.3 through 1.2.0 on all platforms allows a remote unauthenticated attacker to corrupt adjacent decoder state memory, disclose sensitive memory conte

### I

Most frequent neural error: L → N (66 groups).

- BIT-airflow-2026-59242 — Both learned models missed. Reference L, neural H, logistic H, majority N.

  > Apache Airflow XCom API permits unsafe deserialization through JSON string literals Apache Airflow's XCom `GET /api/v2/{...}/xcomEntries/{key}?deserialize=true` endpoint passed a string-literal payload through `BaseXCom.deserialize_value` without the `_check_forbidden_xcom_keys` guard, allowing an authenticated API user with XCom write-and-read acc

- BIT-airflow-2026-67260 — Only neural matched among the two learned models. Reference L, neural L, logistic H, majority N.

  > Apache Airflow scheduler unsafely deserializes human-in-the-loop task next_kwargs Apache Airflow 3.3.0 moved human-in-the-loop tasks from the triggerer to a new `awaiting_input` task state swept by the scheduler. That sweep deserializes the task instance's `next_kwargs` without an allow-list, so a Dag author — who controls that value through the ta

- BIT-virtualenv-2026-113715 — Only logistic matched among the two learned models. Reference H, neural L, logistic H, majority N.

  > virtualenv is a tool for creating isolated virtual python environments. Prior to 21.14.9, the stdlib venv creator reads generated pyvenv.cfg with str.splitlines() and merges parsed keys over virtualenv's selected configuration. An untrusted caller who influences the destination pathname can include a line-boundary character such as U+2028 to inject

### A

Most frequent neural error: H → N (73 groups).

- BIT-airflow-2026-58076 — Both learned models missed. Reference H, neural N, logistic N, majority H.

  > Apache Airflow exception-node deserialization permits arbitrary callable execution Apache Airflow's serialization layer reconstructed exception nodes by calling `import_string()` on a class name taken from the serialized blob and instantiating it with arguments from the same blob, with no restriction on what could be imported. An operator's `execut

- BIT-django-2026-15337 — Only neural matched among the two learned models. Reference L, neural L, logistic H, majority H.

  > Django: Potential denial of service in check_for_language() An issue was discovered in Django 5.2 before 5.2.17, 6.0 before 6.0.8 and 6.1a1 through 6.1rc1 before stable 6.1 `django.utils.translation.check_for_language()` is subject to a potential denial-of-service attack when given many distinct, very long language codes, which are retained as keys

- BIT-pillow-2026-96643 — Only logistic matched among the two learned models. Reference H, neural L, logistic H, majority H.

  > Pillow is a Python imaging library. From 11.0.0 until 13.0.0, Exif.load() in src/PIL/Image.py repeatedly slices the remaining EXIF data while it begins with the six-byte Exif header. src/PIL/PngImagePlugin.py accepts an uncapped PNG eXIf chunk, so a file filled with repeated headers causes a new shrinking copy on every iteration and quadratic CPU w

## Interpretation limits

Text can omit deployment assumptions, privilege requirements or the affected security boundary. Sparse classes make individual errors influential. An advisory may describe several versions, and assessors can disagree. Exact match here compares all eight mapped labels. Merging labels can hide original differences. The R2R subset overlaps the full set and reflects package selection bias.
