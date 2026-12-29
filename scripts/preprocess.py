"""Raw recordings -> filtered epochs, one .npz per recording. Recordings already done are skipped.

python -m scripts.preprocess --config configs/preprocessing/ica.yaml --jobs 8
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.preprocessing.pipeline import preprocess_recording
from src.utils.config import ROOT, load_data_config, load_yaml, save_or_check


def process(rec_id, path, classes, config, output):
    with threadpool_limits(1):
        arrays, report = preprocess_recording(path, classes, config)
    partial = output.with_suffix(".partial.npz")
    np.savez(partial, **arrays)
    partial.replace(output)
    return dict(rec_id=rec_id, **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--jobs", type=int, default=4, help="recordings processed in parallel (about 3 GB each)")
    parser.add_argument("--subjects", type=int, nargs="+", help="only these subjects")
    args = parser.parse_args()

    data, config = load_data_config(), load_yaml(args.config)
    recordings_file = ROOT / data["recordings_file"]
    if not recordings_file.exists():
        raise SystemExit("Run scripts.check_dataset first.")
    table = pd.read_csv(recordings_file)
    table = table[table.usable]
    if args.subjects:
        table = table[table.subject.isin(args.subjects)]

    output_dir = ROOT / data["processed_dir"] / config["name"]
    output_dir.mkdir(parents=True, exist_ok=True)
    save_or_check(config, output_dir / "config.yaml")
    todo = [r for r in table.itertuples() if not (output_dir / f"{r.rec_id}.npz").exists()]
    print(f"{len(table)} recordings, {len(todo)} to process -> {output_dir}", flush=True)

    failed = []
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = {pool.submit(process, r.rec_id, r.path, data["paradigms"][r.paradigm], config,
                            output_dir / f"{r.rec_id}.npz"): r.rec_id for r in todo}
        for n, job in enumerate(as_completed(jobs), 1):
            try:
                r = job.result()
                print(f"[{n}/{len(todo)}] {r['rec_id']}: {r['n_trials']} trials, {r['n_dropped']} dropped, "
                      f"ICA removed {r['ica_removed']}", flush=True)
            except Exception as error:
                failed.append(jobs[job])
                print(f"[{n}/{len(todo)}] {jobs[job]} FAILED: {type(error).__name__}: {error}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} recordings failed: {failed}")


if __name__ == "__main__":
    main()
