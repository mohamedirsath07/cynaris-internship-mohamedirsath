from ai_ml.analysis import ResearchFindings, analyze_bike_demand
import pandas as pd


def researcher_role(dataset: pd.DataFrame) -> ResearchFindings:
    """Gather evidence from the dataset for the writer."""
    print("Researcher: inspecting daily rentals, seasons, and temperature.")
    return analyze_bike_demand(dataset)


def writer_role(findings: ResearchFindings) -> str:
    """Turn measured findings into a concise business summary."""
    print("Writer: drafting a summary from the research findings.")
    direction = (
        "positive"
        if findings.temperature_demand_correlation >= 0
        else "negative"
    )
    return (
        f"Across {findings.row_count} daily records from {findings.first_date} "
        f"to {findings.last_date}, average bike rentals were "
        f"{findings.average_daily_rentals:,.0f} per day (median "
        f"{findings.median_daily_rentals:,.0f}). {findings.highest_demand_season} "
        f"had the highest average demand. Temperature and rentals had a "
        f"{direction} correlation of "
        f"{findings.temperature_demand_correlation:.2f}."
    )


def reviewer_role(findings: ResearchFindings, draft: str) -> str:
    """Check that the report is grounded and label its interpretation."""
    print("Reviewer: checking evidence and adding an interpretation caveat.")
    if findings.row_count <= 0 or not draft.strip():
        raise ValueError("The reviewer cannot approve an empty analysis.")

    return (
        f"{draft}\n"
        "Review note: These are descriptive associations in this dataset; "
        "they do not establish that temperature or season caused demand changes."
    )
