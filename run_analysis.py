import argparse
from pathlib import Path

from ai_ml.analysis import create_demand_plot
from ai_ml.data_loader import load_dataset, print_dataset_overview
from ai_ml.specialists import researcher_role, reviewer_role, writer_role


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze the UCI Bike Sharing daily dataset."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample_dataset.csv",
        help="Path to the input CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "docs" / "week1_output.png",
        help="Path for the generated chart.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = load_dataset(args.data)
    print_dataset_overview(dataset)

    findings = researcher_role(dataset)
    draft = writer_role(findings)
    report = reviewer_role(findings, draft)
    create_demand_plot(dataset, args.output)

    print("\nFinal reviewed report:")
    print(report)
    print(f"\nChart saved to: {args.output}")


if __name__ == "__main__":
    main()
