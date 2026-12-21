import argparse
import re

import paperb_rev4_figures as F


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-only", action="store_true",
                        help="verify PGFPlots sources without the separate manuscript PDFs")
    args = parser.parse_args()
    total = 0
    for name, (pdf, builder) in F.FIGURES.items():
        saved = (F.FIG_SRC / name).read_text()
        rebuilt = builder()
        if saved != rebuilt:
            raise SystemExit(f"{name}: saved source differs from the logs; rerun "
                             "paperb_rev4_figures.py --write")
        if not args.sources_only and not (F.PAPER_FIGS / pdf).is_file():
            raise SystemExit(f"missing {pdf}")
        points = len(re.findall(r"\(\s*[-\d.]+,\s*[-\d.]+\)", rebuilt))
        print(f"{name} -> {pdf}: {points} plotted coordinates match the logs")
        total += points
    print(f"Verified {total} plotted coordinates against runs/paperb_rev4.")


if __name__ == "__main__":
    main()
