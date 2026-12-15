"""Command-line entry point that reproduces the persisted D2, D3 and D4 runs.

Run from the repository root, for example::

    python run_experiments.py d2 --seeds 42 --run-id d2_uci_seed42_yeni
    python run_experiments.py d3 --seed 42 --run-id d3_uci_seed42_yeni
    python run_experiments.py d4 --d2-run d2_uci_seed42_20261211 --run-id d4_yeni

Every command writes to a NEW directory under ``Deney_Sonuclari`` and refuses to
overwrite an existing one, so earlier results are never modified.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from Kaynak_Kodlar.d2_experiments import run_d2_experiments
from Kaynak_Kodlar.d3_d4_analysis import analyze_d4_monthly, run_d3_experiments

RESULTS = Path(__file__).resolve().parent / "Deney_Sonuclari"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="YZM517 deneylerini yeniden üretir.")
    commands = parser.add_subparsers(dest="command", required=True)

    d2 = commands.add_parser("d2", help="Altı modelin ortak test karşılaştırması")
    d2.add_argument("--seeds", type=int, nargs="+", default=[42])
    d2.add_argument("--run-id", required=True)

    d3 = commands.add_parser("d3", help="1/2/4/8 haftalık eğitim süresi deneyi")
    d3.add_argument("--seed", type=int, default=42)
    d3.add_argument("--run-id", required=True)

    d4 = commands.add_parser("d4", help="Kayıtlı bir D2 koşusunun aylık analizi")
    d4.add_argument("--d2-run", required=True, help="D2_Ortak altındaki koşu adı")
    d4.add_argument("--run-id", required=True)

    args = parser.parse_args(argv)
    if args.command == "d2":
        report = run_d2_experiments(
            seeds=args.seeds, run_id=args.run_id, results_root=RESULTS / "D2_Ortak"
        )
        print(report.comparison.to_string(index=False))
        print(f"Hatalar: {len(report.failures)} · Çıktı: {report.output_directory}")
    elif args.command == "d3":
        report = run_d3_experiments(
            seed=args.seed,
            results_root=RESULTS / "D3_Tegitim_Suresi" / args.run_id,
            run_prefix=args.run_id,
        )
        print(f"D3 tamamlandı: {report}")
    else:
        monthly = analyze_d4_monthly(
            d2_run_directory=RESULTS / "D2_Ortak" / args.d2_run,
            output_directory=RESULTS / "D4_Aylik_Performans" / args.run_id,
        )
        print(monthly.to_string(index=False))


if __name__ == "__main__":
    main()
