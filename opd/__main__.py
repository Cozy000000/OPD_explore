"""Summarize existing measurements or evaluate the prespecified study gate."""
import argparse

from .runtime import configure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("report", "study"))
    parser.add_argument("--save", action="store_true", help="Save report.md and summary.json on /data")
    args = parser.parse_args()
    configure()
    if args.command == "report":
        from .report import markdown, write, summary
        print(markdown(write() if args.save else summary()))
    else:
        from .study import run
        decision = run()
        print("Upper CI vs fastest measured baseline: %.2f%%" % decision["upper_pct"])
        print("Longitudinal experiment:", "completed" if "long" in decision else "stopped at gate")


if __name__ == "__main__":
    main()
