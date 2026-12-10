"""Get the raw minute bars and build the processed folder: the data steps both notebooks share.

- ``download_release``: download the raw ``data_5y`` bars (one ``<TICKER>.parquet`` per ticker, as Massive
  returned them) from a release of a **private** GitHub repo, through the GitHub API with a token. The release's
  assets can be the ticker files themselves or ``.zip`` / ``.tar.gz`` archives of them (GitHub caps one asset at
  2 GB and ``data_5y`` is ~2.5 GB, so a single archive won't do).
- ``download_raw``: the same from plain links (comma-separated archive URLs, e.g. ``file://`` or a public host).
- ``build_processed``: run ``process_minutes.py`` on the raw folder with the stored scaler, unless the output
  folder was already built from the same tickers with the same scaler.
- ``run_script``: run one of the scripts in this folder and stream its output into the notebook.

The raw bars are Massive data: **no redistribution**. Massive allows sharing them with the grader through private
storage only, so the data repo stays private and each reader uses their own token.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PLACEHOLDER = "YOUR_"            # the dummy link / repo in the notebook's form contains this
MIN_RAW_FILES = 150              # the 150-ticker universe (129 stocks + 20 ETFs + SPY)
CALENDAR_TICKER = "SPY"          # process_minutes takes the trading calendar from it
ARCHIVE_SUFFIXES = (".zip", ".tar.gz", ".tgz", ".tar")
GITHUB_API = "https://api.github.com"
TOKEN_NAME = "GITHUB_TOKEN"      # environment variable, or the name of the Colab secret


# ----------------------------------------------------------------------------- scripts
def run_script(script: str, args: list, cwd: Path = PROJECT) -> None:
    """Run ``ivol/data/<script>`` with this python and stream what it prints (the same as the command line)."""
    cmd = [sys.executable, "-u", str(HERE / script)] + [str(a) for a in args]
    print("$", " ".join(cmd[2:]), flush=True)
    # process_minutes is frozen code: hide pandas' per-ticker deprecation notice (dayofweek), nothing else
    env = {**os.environ, "PYTHONWARNINGS": "ignore::DeprecationWarning"}
    started = time.time()
    with subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{script} failed (exit code {proc.returncode})")
    print(f"-- {script} finished in {time.time() - started:,.0f} s")


# ----------------------------------------------------------------------------- download
def split_csv(text: str | list | None) -> list[str]:
    if not text:
        return []
    items = text if isinstance(text, list) else text.split(",")
    return [s.strip() for s in items if s.strip()]


def raw_ready(raw_dir: Path, min_files: int = MIN_RAW_FILES) -> bool:
    raw_dir = Path(raw_dir)
    return (raw_dir / f"{CALENDAR_TICKER}.parquet").is_file() and len(list(raw_dir.glob("*.parquet"))) >= min_files


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_name(name: str) -> PurePosixPath:
    """An archive member path that stays inside the target folder (no absolute paths, no '..')."""
    p = PurePosixPath(name.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"unsafe path in the archive: {name}")
    return p


def _flat_target(member: PurePosixPath, raw_dir: Path) -> Path | None:
    """Ticker files go straight into raw_dir, whatever folder they sit in inside the archive; other files are skipped."""
    if member.suffix != ".parquet" or member.name.startswith("."):
        return None
    return raw_dir / member.name


def _extract(archive: Path, raw_dir: Path) -> int:
    n = 0
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                target = None if info.is_dir() else _flat_target(_safe_name(info.filename), raw_dir)
                if target is None:
                    continue
                with z.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                n += 1
    elif archive.name.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive) as t:
            for member in t.getmembers():
                target = _flat_target(_safe_name(member.name), raw_dir) if member.isfile() else None
                if target is None:
                    continue
                with t.extractfile(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                n += 1
    else:
        raise ValueError(f"{archive.name}: expected a .zip, .tar.gz, .tgz or .tar archive")
    return n


def _save(resp, target: Path) -> None:
    """Stream a download to ``target`` through a .part file, so a broken download never looks complete."""
    part = target.with_name(target.name + ".part")
    with open(part, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    os.replace(part, target)


def _check_raw(raw_dir: Path, min_files: int) -> None:
    files = sorted(raw_dir.glob("*.parquet"))
    size = sum(f.stat().st_size for f in files) / 1e9
    print(f"{len(files)} raw ticker files in {raw_dir} ({size:.2f} GB)")
    if not raw_ready(raw_dir, min_files):
        raise RuntimeError(f"expected {CALENDAR_TICKER} and at least {min_files} ticker files in {raw_dir}, "
                           f"found {len(files)}: is an archive part missing?")


# ----------------------------------------------------------------------------- private GitHub release
def github_token() -> str | None:
    """The token from the ``GITHUB_TOKEN`` environment variable, else from the Colab secret of that name."""
    token = os.environ.get(TOKEN_NAME, "").strip()
    if token:
        return token
    try:
        from google.colab import userdata
    except ImportError:                       # not in Colab
        return None
    try:
        return (userdata.get(TOKEN_NAME) or "").strip() or None
    except userdata.SecretNotFoundError:
        return None                           # (no notebook access to the secret raises its own clear error)


def _github_get(url: str, token: str | None, accept: str = "application/vnd.github+json"):
    """GET a GitHub API URL. Returns the open response (use it in a ``with`` block)."""
    req = urllib.request.Request(url, headers={"Accept": accept, "X-GitHub-Api-Version": "2022-11-28",
                                               "User-Agent": "ivol-get-data"})
    if token:
        # Unredirected: an asset download answers with a redirect to a signed storage URL, and that server
        # rejects a request that carries a second credential. urllib drops unredirected headers on redirect.
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return urllib.request.urlopen(req)        # noqa: S310 (fixed https host)


def _github_json(url: str, token: str | None):
    with _github_get(url, token) as resp:
        return json.load(resp)


def release_assets(repo: str, tag: str, token: str | None) -> list[dict]:
    """Every asset of release ``tag`` in ``repo``: name, API url, size and sha256 (None if GitHub gives none)."""
    try:
        release = _github_json(f"{GITHUB_API}/repos/{repo}/releases/tags/{tag}", token)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404):         # GitHub answers 404 for a private repo you can't see
            raise PermissionError(
                f"GitHub refused release {tag!r} of {repo!r} (HTTP {e.code}). Check the repo name and tag, that "
                f"your account was added to the private repo, and that the token can read it (classic token with "
                f"the 'repo' scope, or a fine-grained token with read access to its contents).") from e
        raise
    assets, page = [], 1
    while True:                               # the release object lists at most a page of assets: page through them
        batch = _github_json(f"{GITHUB_API}/repos/{repo}/releases/{release['id']}/assets"
                             f"?per_page=100&page={page}", token)
        assets += batch
        if len(batch) < 100:
            break
        page += 1
    return [dict(name=a["name"], url=a["url"], browser_download_url=a["browser_download_url"], size=a["size"],
                 sha256=(a.get("digest") or "").removeprefix("sha256:") or None) for a in assets]

def download_release(repo: str, tag: str, raw_dir: Path, token: str | None = None,
                     min_files: int = MIN_RAW_FILES, keep_archives: bool = False) -> list[dict]:
    """Download release ``tag`` of the data repo ``repo`` ('owner/name') into ``raw_dir`` (flat).

    Works for public repos without a token; a token is only needed for private repos (or higher rate limits).
    ``.parquet`` assets are saved as they are; archive assets are unpacked (their ticker files only). Each file is
    checked against the sha256 digest GitHub stores for it. Skips everything if the raw folder is already complete.
    Returns the assets used (name, size, sha256), for the run record; an empty list if the download was skipped.
    """
    raw_dir = Path(raw_dir)
    if raw_ready(raw_dir, min_files):
        print(f"raw bars already in {raw_dir} ({len(list(raw_dir.glob('*.parquet')))} files): download skipped")
        return []
    if not repo or PLACEHOLDER in repo or repo.count("/") != 1:
        raise ValueError(f"set DATA_REPO to the data repo as 'owner/name' (got {repo!r}), or put the raw "
                         "bars in the raw folder and untick DOWNLOAD_RAW_DATA")
    token = token or None                                                    # CHANGED: no token is fine
    if token is None:
        print("no GitHub token: using anonymous access (public repos only)")  # CHANGED

    assets = [a for a in release_assets(repo, tag, token)
              if not a["name"].startswith(".") and a["name"].endswith((".parquet",) + ARCHIVE_SUFFIXES)]
    if not assets:
        raise RuntimeError(f"release {tag!r} of {repo!r} has no .parquet or archive assets")
    if not all(a["sha256"] for a in assets):
        print("note: GitHub gave no sha256 digest for some assets, so those files are not checked")

    raw_dir.mkdir(parents=True, exist_ok=True)
    started, total_bytes = time.time(), sum(a["size"] for a in assets)
    print(f"{repo} @ {tag}: {len(assets)} assets, {total_bytes / 1e9:.2f} GB", flush=True)
    for i, a in enumerate(assets):
        name = PurePosixPath(a["name"]).name
        is_archive = name.endswith(ARCHIVE_SUFFIXES)
        target = raw_dir.parent / f".{raw_dir.name}_{name}" if is_archive else raw_dir / name
        if token:                                                            # CHANGED
            resp_cm = _github_get(a["url"], token, accept="application/octet-stream")
        else:                                                                # public download link, no API call
            resp_cm = _github_get(a["browser_download_url"], None, accept="application/octet-stream")
        with resp_cm as resp:
            _save(resp, target)
        if a["sha256"] and _sha256(target) != a["sha256"].lower():
            target.unlink()
            raise ValueError(f"{name}: sha256 does not match GitHub's digest {a['sha256']}")
        if is_archive:
            print(f"[{i + 1}/{len(assets)}] {name}: unpacked {_extract(target, raw_dir)} ticker files", flush=True)
            if not keep_archives:
                target.unlink()
        elif (i + 1) % 25 == 0 or i + 1 == len(assets):
            print(f"[{i + 1}/{len(assets)}] files downloaded", flush=True)
    print(f"downloaded in {time.time() - started:,.0f} s")
    _check_raw(raw_dir, min_files)
    return [dict(name=a["name"], size=a["size"], sha256=a["sha256"]) for a in assets]

# ----------------------------------------------------------------------------- plain links
def download_raw(urls: str | list, raw_dir: Path, sha256s: str | list | None = None,
                 min_files: int = MIN_RAW_FILES, keep_archives: bool = False) -> Path:
    """Download and unpack the raw bars into ``raw_dir`` (flat: ``raw_dir/<TICKER>.parquet``). Skips if present."""
    raw_dir = Path(raw_dir)
    if raw_ready(raw_dir, min_files):
        print(f"raw bars already in {raw_dir} ({len(list(raw_dir.glob('*.parquet')))} files): download skipped")
        return raw_dir
    urls, sums = split_csv(urls), split_csv(sha256s)
    if not urls or any(PLACEHOLDER in u for u in urls):
        raise ValueError("set RAW_DATA_URL to the link of the raw data_5y archive (the form still holds the "
                         "placeholder), or put the raw bars in the raw folder and untick DOWNLOAD_RAW_DATA")
    if sums and len(sums) != len(urls):
        raise ValueError(f"{len(urls)} links but {len(sums)} sha256 values: give one per part, or none")

    raw_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for i, url in enumerate(urls):
        name = PurePosixPath(urllib.request.urlparse(url).path).name or f"part{i}.zip"
        archive = raw_dir.parent / f".{raw_dir.name}_{name}"
        print(f"[{i + 1}/{len(urls)}] downloading {name} ...", flush=True)
        started = time.time()
        with urllib.request.urlopen(url) as resp:   # noqa: S310 (the user's own link)
            _save(resp, archive)
        print(f"    {archive.stat().st_size / 1e9:.2f} GB in {time.time() - started:,.0f} s")
        if sums:
            got = _sha256(archive)
            if got != sums[i].lower():
                archive.unlink()
                raise ValueError(f"{name}: sha256 {got} does not match the expected {sums[i]}")
            print("    sha256 matches")
        n = _extract(archive, raw_dir)
        total += n
        print(f"    unpacked {n} ticker files")
        if not keep_archives:
            archive.unlink()

    _check_raw(raw_dir, min_files)
    return raw_dir


# ----------------------------------------------------------------------------- processing
def processed_current(raw_dir: Path, out_dir: Path, scaler: Path, tickers: list[str] | None = None) -> dict | None:
    """The build info if ``out_dir`` was built from these tickers with this scaler (and every file is there)."""
    info_path = Path(out_dir) / "build_info.json"
    if not info_path.is_file():
        return None
    info = json.loads(info_path.read_text())
    wanted = set(tickers) if tickers else {p.stem for p in Path(raw_dir).glob("*.parquet")}
    built = set(info.get("tickers", [])) | set(info.get("skipped_low_coverage", []))
    same_scaler = info.get("scaler_sha256") == _sha256(Path(scaler))
    all_files = all((Path(out_dir) / f"{t}.parquet").is_file() for t in info.get("tickers", []))
    return info if (same_scaler and built == wanted and all_files) else None


def build_processed(raw_dir: Path, out_dir: Path, scaler: Path, tickers: list[str] | None = None,
                    force: bool = False) -> dict:
    """Run process_minutes.py (stored scaler, never refit) unless ``out_dir`` is already current. Returns build_info."""
    raw_dir, out_dir, scaler = Path(raw_dir), Path(out_dir), Path(scaler)
    if not scaler.is_file():
        raise FileNotFoundError(f"no stored scaler at {scaler}")
    if not (raw_dir / f"{CALENDAR_TICKER}.parquet").is_file():
        raise FileNotFoundError(f"no {CALENDAR_TICKER}.parquet in {raw_dir}: get the raw bars first")
    info = None if force else processed_current(raw_dir, out_dir, scaler, tickers)
    if info is not None:
        print(f"{out_dir} is already built from these {len(info['tickers'])} tickers with this scaler: "
              "processing skipped")
        return info
    args = ["--data-dir", raw_dir, "--out-dir", out_dir, "--scaler", scaler]
    if tickers:
        args += ["--tickers", *tickers]
    run_script("process_minutes.py", args)
    return json.loads((out_dir / "build_info.json").read_text())
