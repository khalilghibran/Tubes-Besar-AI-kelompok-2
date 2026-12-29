"""Bangun kembali tabel pemodelan H-7 dari berkas CSV sumber OULAD."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


COURSE = ["code_module", "code_presentation"]
ENROLLMENT = [*COURSE, "id_student"]
OUTPUT_COLUMNS = [
    "id_student",
    "id_assessment",
    *COURSE,
    "snapshot_day",
    "due_day",
    "weight",
    "is_cma",
    "other_deadlines",
    "log_clicks_7d",
    "active_days_7d",
    "log_clicks_prior_21d",
    "previous_deadlines",
    "previous_missed_share",
    "target_late_or_missing",
    "submission_outcome",
    "dataset_split",
]


def read_assessments(source, registrations):
    assessments = pd.read_csv(source / "assessments.csv", na_values="?")
    assessments = assessments.loc[
        assessments["assessment_type"].isin(["TMA", "CMA"]) & assessments["date"].notna()
    ].rename(columns={"date": "due_day"})
    # Heapsort mempertahankan urutan tabel acuan pada penilaian dengan tenggat sama.
    assessments = pd.concat([
        group.sort_values("due_day", kind="heapsort")
        for _, group in assessments.groupby(COURSE, sort=True)
    ], ignore_index=True)
    assessments["assessment_order"] = assessments.index
    assessments["due_day"] = assessments["due_day"].astype("int64")
    assessments["is_cma"] = assessments["assessment_type"].eq("CMA").astype(int)
    assessments["snapshot_day"] = assessments["due_day"] - 7

    submissions = pd.read_csv(
        source / "studentAssessment.csv",
        usecols=["id_assessment", "id_student", "date_submitted", "is_banked"],
        na_values="?",
    )
    tasks = assessments.merge(registrations, on=COURSE).merge(
        submissions, on=["id_student", "id_assessment"], how="left", validate="one_to_one"
    )
    tasks = tasks.loc[tasks["is_banked"].ne(1)].copy()
    tasks["submission_outcome"] = np.select(
        [tasks["date_submitted"].isna(), tasks["date_submitted"].gt(tasks["due_day"])],
        ["missing", "late"],
        default="on_time",
    )
    tasks["target_late_or_missing"] = tasks["submission_outcome"].ne("on_time").astype(int)
    return tasks


def select_snapshots(tasks):
    snapshots = tasks.loc[
        tasks["date_registration"].le(tasks["snapshot_day"])
        & (
            tasks["date_unregistration"].isna()
            | tasks["date_unregistration"].gt(tasks["snapshot_day"])
        )
        & (
            tasks["date_submitted"].isna()
            | tasks["date_submitted"].gt(tasks["snapshot_day"])
        )
    ].copy()

    # Mahasiswa pada test dipisahkan dari seluruh data yang mendahuluinya.
    test = snapshots.loc[snapshots["code_presentation"].eq("2014J")]
    earlier = snapshots.loc[
        snapshots["code_presentation"].isin(["2013B", "2013J", "2014B"])
        & ~snapshots["id_student"].isin(test["id_student"])
    ]
    validation = earlier.loc[earlier["code_presentation"].eq("2014B")]
    candidates_2013 = earlier.loc[earlier["code_presentation"].isin(["2013B", "2013J"])]
    in_validation = candidates_2013["id_student"].isin(validation["id_student"])
    splits = {
        "train": candidates_2013.loc[~in_validation],
        "validation": validation,
        "refit_only": candidates_2013.loc[in_validation],
        "test": test,
    }
    return pd.concat([
        split.sort_values(["assessment_order", "id_student"]).assign(dataset_split=name)
        for name, split in splits.items()
    ], ignore_index=True)


def cumulative_events(events, event_day, columns):
    events = events[["enrollment", event_day, *columns]].rename(columns={event_day: "day"})
    events = events.sort_values("day")
    events[columns] = events.groupby("enrollment")[columns].cumsum()
    return events


def counts_through(snapshots, cutoff, cumulative):
    # Ambil hitungan terakhir hingga hari cutoff untuk tiap pendaftaran.
    lookup = snapshots[["enrollment"]].assign(day=cutoff).sort_values("day")
    counts = pd.merge_asof(lookup, cumulative, on="day", by="enrollment")
    counts = counts.drop(columns=["enrollment", "day"]).set_axis(lookup.index)
    return counts.reindex(snapshots.index).fillna(0)


def add_deadline_features(snapshots, tasks):
    eligible_history = tasks.loc[tasks["date_registration"].le(tasks["due_day"])]
    history = cumulative_events(
        eligible_history.assign(previous_deadlines=1),
        "due_day",
        ["previous_deadlines", "target_late_or_missing"],
    )
    prior = counts_through(snapshots, snapshots["snapshot_day"], history)
    snapshots["previous_deadlines"] = prior["previous_deadlines"].astype(int)
    denominators = prior["previous_deadlines"].replace(0, np.nan)
    snapshots["previous_missed_share"] = prior["target_late_or_missing"].div(denominators).fillna(0)

    deadlines = snapshots[["enrollment", "id_assessment", "snapshot_day"]].reset_index(names="row")
    other = deadlines.merge(
        tasks[["enrollment", "id_assessment", "due_day", "date_submitted"]],
        on="enrollment",
        suffixes=("", "_other"),
    )
    other = other.loc[
        other["id_assessment"].ne(other["id_assessment_other"])
        & other["due_day"].gt(other["snapshot_day"])
        & other["due_day"].le(other["snapshot_day"] + 14)
        & (
            other["date_submitted"].isna()
            | other["date_submitted"].gt(other["snapshot_day"])
        )
    ]
    snapshots["other_deadlines"] = other.groupby("row").size().reindex(snapshots.index, fill_value=0)


def add_activity_features(snapshots, source, registrations):
    activity = pd.read_csv(
        source / "studentVle.csv",
        usecols=[*ENROLLMENT, "date", "sum_click"],
        dtype={"code_module": "category", "code_presentation": "category", "id_student": "int32"},
    )
    daily = activity.groupby([*ENROLLMENT, "date"], observed=True, sort=False, as_index=False)
    daily = daily["sum_click"].sum().merge(
        registrations[[*ENROLLMENT, "enrollment"]], on=ENROLLMENT, validate="many_to_one"
    )
    daily["active_days"] = daily["sum_click"].gt(0).astype(int)
    cumulative = cumulative_events(daily, "date", ["sum_click", "active_days"])

    today = counts_through(snapshots, snapshots["snapshot_day"], cumulative)
    week_ago = counts_through(snapshots, snapshots["snapshot_day"] - 7, cumulative)
    four_weeks_ago = counts_through(snapshots, snapshots["snapshot_day"] - 28, cumulative)
    snapshots["log_clicks_7d"] = np.log1p(today["sum_click"] - week_ago["sum_click"])
    snapshots["active_days_7d"] = (today["active_days"] - week_ago["active_days"]).astype(int)
    snapshots["log_clicks_prior_21d"] = np.log1p(week_ago["sum_click"] - four_weeks_ago["sum_click"])


def build_table(source):
    registrations = pd.read_csv(source / "studentRegistration.csv", na_values="?")
    registrations["enrollment"] = registrations.index
    tasks = read_assessments(source, registrations)
    snapshots = select_snapshots(tasks)
    add_deadline_features(snapshots, tasks)
    add_activity_features(snapshots, source, registrations)
    return snapshots[OUTPUT_COLUMNS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sumber", type=Path, help="Direktori CSV hasil ekstraksi OULAD.")
    parser.add_argument("-o", "--output", type=Path, default=Path("StudyWise_OULAD_Modeling_7_Hari.csv"))
    args = parser.parse_args()
    table = build_table(args.sumber)
    table.to_csv(args.output, index=False)
    print(f"{len(table):,} baris disimpan ke {args.output}")


if __name__ == "__main__":
    main()
