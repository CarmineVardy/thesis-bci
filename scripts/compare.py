"""Compare models with a reference: paired Wilcoxon over the subjects, Holm correction over the comparisons.

python -m scripts.compare --reference emg_encoder --models fusion_tcn fusion_tcn_sham --paradigm multigrasp
"""
import argparse

from src.evaluation.metrics import METRICS, per_subject
from src.evaluation.statistics import holm, non_inferiority, paired_wilcoxon
from src.training.experiment import read_results
from src.utils.config import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--paradigm", default="multigrasp")
    parser.add_argument("--conditions", nargs="+", default=["realMove"])
    parser.add_argument("--validation", default="within_session")
    parser.add_argument("--metric", choices=METRICS, default="accuracy")
    parser.add_argument("--margin", type=float, default=1.0, help="non-inferiority margin, in points")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    def results_of(name):
        group = "_".join([args.paradigm, *args.conditions])
        path = ROOT / "results" / name / args.validation / group / f"seed{args.seed}" / "folds.jsonl"
        results = read_results(path)
        if not results:
            raise SystemExit(f"No results in {path}")
        return results

    reference = results_of(args.reference)
    folds = {r["fold"]: r["test"] for r in reference}
    base, rows = 100 * per_subject(reference)[args.metric], []
    for name in args.models:
        results = results_of(name)
        if {r["fold"]: r["test"] for r in results} != folds:
            raise SystemExit(f"{name} and {args.reference} were not tested on the same trials (incomplete run?)")
        values = 100 * per_subject(results)[args.metric]
        rows.append((name, values, paired_wilcoxon(values, base), non_inferiority(values, base, args.margin)))

    print(f"{args.paradigm}, {args.validation}, {args.metric} (%), {len(base)} subjects")
    print(f"{args.reference:<28} {base.mean():5.1f} ± {base.std():4.1f}   (reference)")
    for (name, values, p, p_ni), corrected in zip(rows, holm([r[2] for r in rows])):
        print(f"{name:<28} {values.mean():5.1f} ± {values.std():4.1f}   difference {(values - base).mean():+5.1f}, "
              f"better in {(values > base).sum()}/{len(base)} | p {p:.4f}, Holm {corrected:.4f} | "
              f"not worse by {args.margin:g}: p {p_ni:.4f}")


if __name__ == "__main__":
    main()
