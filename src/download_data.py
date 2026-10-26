"""Download UNSW-NB15 and CIC-IDS2017 (DoS-Wednesday) via ``kagglehub``.

    python -m src.download_data            # both datasets
    python -m src.download_data --only unsw
    python -m src.download_data --only cic

Requires Kaggle credentials (``~/.kaggle/kaggle.json`` or the ``KAGGLE_USERNAME`` /
``KAGGLE_KEY`` environment variables). Files are copied into ``data/``.
Already-present files (in ``data/`` or the sibling ``../dataset`` folder) are skipped.
"""
from __future__ import annotations

import argparse
import logging
import shutil
import zipfile
from pathlib import Path

from . import config

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("download")

TARGETS = {
    "unsw": (config.KAGGLE_UNSW, [config.UNSW_TRAIN_FILE, config.UNSW_TEST_FILE]),
    "cic": (config.KAGGLE_CIC, [config.CIC_FILES[0]]),
}


def _copy_matches(src_root: Path, filenames: list[str]) -> list[str]:
    missing = []
    for name in filenames:
        hits = list(src_root.rglob(name))
        if not hits:
            missing.append(name)
            continue
        dest = config.DATA_DIR / name
        if zipfile.is_zipfile(hits[0]):
            # kagglehub single-file downloads may be zip-wrapped
            with zipfile.ZipFile(hits[0]) as zf:
                member = next((m for m in zf.namelist() if m.endswith(name)), zf.namelist()[0])
                with zf.open(member) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        else:
            shutil.copy2(hits[0], dest)
        logger.info("  %s -> %s", hits[0].name, dest)
    return missing


def download(which: str) -> None:
    handle, files = TARGETS[which]
    todo = [f for f in files if config.find_data_file(f) is None]
    if not todo:
        logger.info("[%s] already available - skipping.", which)
        return
    try:
        import kagglehub
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("kagglehub is not installed: `pip install kagglehub`") from exc

    missing = []
    for name in todo:
        logger.info("[%s] downloading '%s' from Kaggle dataset '%s' ...", which, name, handle)
        try:
            # Single-file download avoids pulling multi-GB archives
            path = Path(kagglehub.dataset_download(handle, path=name))
            root = path if path.is_dir() else path.parent
        except Exception as exc:  # noqa: BLE001
            logger.warning("  single-file download failed (%s); fetching full dataset", exc)
            root = Path(kagglehub.dataset_download(handle))
        missing += _copy_matches(root, [name])
    if missing:
        logger.warning("[%s] not found in download: %s", which, missing)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=list(TARGETS), help="Download a single dataset.")
    args = p.parse_args()
    config.ensure_dirs()
    for key in ([args.only] if args.only else TARGETS):
        download(key)


if __name__ == "__main__":
    main()
