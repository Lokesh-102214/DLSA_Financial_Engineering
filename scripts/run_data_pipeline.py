"""CLI runner for the 100% free official DLSA India data gathering & panel pipeline."""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import sys
import time
from pathlib import Path


def _import_pipeline_modules(max_attempts: int = 3):
    """Import heavy scientific/pipeline modules with retries for transient Windows OSErrors."""
    for attempt in range(max_attempts):
        try:
            from data.config import ensure_dirs, load_config
            from data.corporate_actions import fetch_corporate_actions_range
            from data.http_client import NseHttpClient
            from data.nse_bhavcopy import download_bhavcopy_range
            from data.nse_masters import download_nse_masters
            from data.panel_builder import run_panel_build_from_disk
            from factors.iima import download_and_process_iima

            return (
                ensure_dirs,
                load_config,
                fetch_corporate_actions_range,
                NseHttpClient,
                download_bhavcopy_range,
                download_nse_masters,
                run_panel_build_from_disk,
                download_and_process_iima,
            )
        except OSError as exc:
            if attempt + 1 >= max_attempts:
                raise
            # Clean partially initialized numpy/pandas entries before retrying
            for mod_name in list(sys.modules):
                if mod_name.startswith(("numpy", "pandas", "pyarrow", "data.", "factors.")):
                    sys.modules.pop(mod_name, None)
            importlib.invalidate_caches()
            logging.warning("Transient import OSError (%s); retrying (%d/%d)...", exc, attempt + 1, max_attempts)
            time.sleep(0.5 * (attempt + 1))


def main() -> None:
    parser = argparse.ArgumentParser(description="DLSA India free official data pipeline")
    parser.add_argument("--config", type=str, default=None, help="Path to data_pipeline.yaml")
    parser.add_argument(
        "--step",
        choices=["all", "iima", "masters", "bhavcopy", "corp_actions", "panel"],
        default="all",
        help="Pipeline stage to execute",
    )
    parser.add_argument("--start-date", type=str, default=None, help="Override start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="Override end date (YYYY-MM-DD)")
    parser.add_argument("--workers", type=int, default=None, help="Override download worker threads")
    parser.add_argument("--overwrite", action="store_true", help="Re-download cached files")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    (
        ensure_dirs,
        load_config,
        fetch_corporate_actions_range,
        NseHttpClient,
        download_bhavcopy_range,
        download_nse_masters,
        run_panel_build_from_disk,
        download_and_process_iima,
    ) = _import_pipeline_modules()

    cfg = load_config(args.config)
    ensure_dirs(cfg)

    start_date = args.start_date or cfg["sample"]["start_date"]
    end_date = args.end_date or cfg["sample"]["end_date"]
    if args.workers is not None:
        cfg["nse"]["download_workers"] = int(args.workers)

    http = NseHttpClient(
        base_url=cfg["nse"]["base_url"],
        request_delay=float(cfg["nse"].get("request_delay_seconds", 0.15)),
        timeout=int(cfg["nse"].get("timeout_seconds", 20)),
        max_retries=int(cfg["nse"].get("max_retries", 4)),
    )

    if args.step in ("all", "iima"):
        _, iima_manifest = download_and_process_iima(cfg, client=http, overwrite=args.overwrite)
        print("IIMA factors:", json.dumps(iima_manifest, indent=2))

    if args.step in ("all", "masters"):
        download_nse_masters(cfg, client=http, overwrite=args.overwrite)

    if args.step in ("all", "bhavcopy"):
        shards = download_bhavcopy_range(cfg, start_date=start_date, end_date=end_date, client=http, overwrite=args.overwrite)
        print(
            f"Bhavcopy shards built: cm={len(shards['cm_shards'])}, "
            f"fo={len(shards['fo_shards'])}, sec={len(shards['sec_shards'])}, "
            f"index={len(shards['index_shards'])}"
        )

    if args.step in ("all", "corp_actions"):
        ca_df = fetch_corporate_actions_range(cfg, start_date=start_date, end_date=end_date, client=http, overwrite=args.overwrite)
        print(f"Corporate actions collected: {len(ca_df)} rows")

    if args.step in ("all", "panel"):
        _, _, summary = run_panel_build_from_disk(cfg)
        print("Panel summary:", json.dumps(summary, indent=2))
        log_path = Path(cfg["paths"]["logs_dir"]) / "panel_summary.json"
        print(f"Summary saved to {log_path}")


if __name__ == "__main__":
    main()
