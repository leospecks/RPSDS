"""Run the whole pipeline in order (about 12 minutes; downloads are cached).

Usage (from the repository root):
    python -m pipeline.run_all                 # all steps
    python -m pipeline.run_all --from 3        # start at step 3 (earlier outputs must exist)
    python -m pipeline.run_all --refresh       # re-download all Eurostat data in step 1

Each step can also be run on its own, e.g. python -m pipeline.step02_harmonise
"""

from __future__ import annotations

import argparse
import time


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", type=int, default=1, choices=range(1, 8), help="first step to run")
    ap.add_argument("--refresh", action="store_true", help="re-download Eurostat data in step 1")
    args = ap.parse_args(argv)

    # Imports inside the steps so that e.g. --from 5 does not load unrelated modules.
    def step1():
        from pipeline.step01_collect.fetch_data import main as run
        return run(["--refresh"] if args.refresh else [])

    def step2():
        from pipeline.step02_harmonise.harmonise import main as run
        return run()

    def step3():
        from pipeline.step03_features.features import main as run
        # the stable panel is only needed for a robustness check in step 6; current last so its
        # report (reports/03_features.md) describes the main specification
        return run(["--mode", "stable"]) or run(["--mode", "current"])

    def step4():
        from pipeline.step04_eda.eda import main as run
        return run([])

    def step5():
        from pipeline.step05_models.models import main as run
        return run([])

    def step6():
        from pipeline.step06_interpret.interpret import main as run
        return run()

    def step7():
        from pipeline.step07_dashboard.export import main as run
        return run()

    steps = [("Collect", step1), ("Harmonise", step2), ("Features", step3), ("Explore", step4),
             ("Models", step5), ("Interpret", step6), ("Dashboard data", step7)]
    for i, (name, run) in enumerate(steps, start=1):
        if i < args.start:
            continue
        t0 = time.time()
        print(f"\n=== Step {i}: {name} ===", flush=True)
        code = run()
        if code:
            print(f"Step {i} failed with exit code {code}")
            return code
        print(f"=== Step {i} done in {time.time() - t0:.0f} s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
