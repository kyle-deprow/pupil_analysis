#!/usr/bin/env python3
"""
Memory-efficient version: Process one phase at a time to reduce memory usage.

This script processes phases separately and writes directly to disk,
making it suitable for very large datasets that don't fit in memory.

This is the robust, combined version that includes all necessary functions
and doesn't depend on external imports. Use this for production work with
large datasets (6GB+).
"""

import argparse
import re
from pathlib import Path
from typing import Dict
import polars as pl


# Event pairing definitions
EVENT_PAIRS = {
    "Practice": [
        ("PRAC_FIX_START", "PRAC_FIX_FINISHED", "PRACTICE_FIXATION"),
        ("PRAC_TRL_START", "PRAC_TRL_FINISHED", "PRACTICE_TRIAL"),
    ],
    "Study": [
        ("STUDY_FIX_START", "STUDY_FIX_FINISHED", "STUDY_FIXATION"),
        ("VALUE_TRL_START", "VALUE_TRL_FINISHED", "VALUE_TRIAL"),
        ("STUDY_TRL_START", "STUDY_TRL_FINISHED", "STUDY_TRIAL"),
    ],
    "Test": [
        ("TEST_FIX_START", "TEST_FIX_FINISHED", "TEST_FIXATION"),
        ("RECOG_TRL_START", "RECOG_TRL_RESP", "RECOG_TRIAL"),
    ],
}

# Column selections
MESSAGE_COLS = ["logged_time", "time", "delay", "text", "subject"]
PUPIL_COLS = [
    "event_id", "logged_time", "time", "delay", "subject",
    "left_gaze_x", "left_gaze_y", "left_raw_x", "left_raw_y",
    "left_pupil_measure1", "left_pupil_measure1_type",
    "left_pupil_measure2", "left_pupil_measure2_type",
    "right_gaze_x", "right_gaze_y", "right_raw_x", "right_raw_y",
    "right_pupil_measure1", "right_pupil_measure1_type",
    "right_pupil_measure2", "right_pupil_measure2_type",
]


def extract_trial_number(text: str) -> int:
    """Extract trial number from event text (e.g., 'PRAC_FIX_START 1' -> 1)."""
    match = re.search(r'\d+', text)
    return int(match.group()) if match else 0


def parse_message_data(message_df: pl.DataFrame) -> pl.DataFrame:
    """
    Parse message data to create event pair intervals.
    
    Returns a DataFrame with columns:
    - subject, phase, trial_number, event_type, start_time, end_time
    """
    # Extract event base name and trial number
    message_df = message_df.with_columns([
        pl.col("text").map_elements(extract_trial_number, return_dtype=pl.Int64).alias("trial_number"),
        pl.col("text").str.extract(r'^([A-Z_]+)', 1).alias("event_base"),
    ])
    
    intervals = []
    
    for phase, pairs in EVENT_PAIRS.items():
        for start_event, end_event, event_type in pairs:
            # Get start events
            start_df = message_df.filter(
                pl.col("text").str.contains(f"^{start_event}")
            ).select([
                "subject",
                "trial_number",
                pl.col("time").alias("start_time"),
            ])
            
            # Get end events
            end_df = message_df.filter(
                pl.col("text").str.contains(f"^{end_event}")
            ).select([
                "subject",
                "trial_number", 
                pl.col("time").alias("end_time"),
            ])
            
            # Join start and end events
            paired = start_df.join(
                end_df,
                on=["subject", "trial_number"],
                how="inner"
            )
            
            # Add metadata
            paired = paired.with_columns([
                pl.lit(phase).alias("phase"),
                pl.lit(event_type).alias("event_type"),
            ])
            
            intervals.append(paired)
    
    # Combine all intervals
    all_intervals = pl.concat(intervals)
    
    return all_intervals.select([
        "subject", "phase", "trial_number", "event_type", 
        "start_time", "end_time"
    ])


def merge_test_with_gf(test_df: pl.DataFrame, test_gf_path: Path) -> pl.DataFrame:
    """
    Merge test phase data with test_GF behavioral data.
    
    Args:
        test_df: Test phase pupil data
        test_gf_path: Path to test_GF CSV file
        
    Returns:
        Merged dataframe with test_GF columns added
    """
    # Load test_GF data
    test_gf = pl.read_csv(test_gf_path)
    
    # Extract numeric subject ID from subject column (e.g., "1016_VD" -> "1016")
    test_df = test_df.with_columns([
        pl.col("subject").str.extract(r'^(\d+)', 1).alias("subject_id")
    ])
    
    # Convert test_GF subject to string for joining
    test_gf = test_gf.with_columns([
        pl.col("subject").cast(pl.Utf8).alias("subject_id")
    ])
    
    # Test phase trials are 1-indexed in our data, but 0-indexed in test_GF
    # So we need to adjust: trial_number - 1 = test_GF trial
    test_df = test_df.with_columns([
        (pl.col("trial_number") - 1).alias("gf_trial")
    ])
    
    # Merge on subject_id and trial
    # event_id and other pupil columns are automatically preserved from left table
    merged = test_df.join(
        test_gf,
        left_on=["subject_id", "gf_trial"],
        right_on=["subject_id", "trial"],
        how="left",
        suffix="_right"
    )
    
    # Drop temporary columns and duplicate subject column from right table
    cols_to_drop = ["subject_id", "gf_trial"]
    if "subject_right" in merged.columns:
        cols_to_drop.append("subject_right")
    
    merged = merged.drop(cols_to_drop)
    
    return merged


def merge_practice_with_behavioral(practice_df: pl.DataFrame, practice_path: Path) -> pl.DataFrame:
    """
    Merge practice phase data with behavioral data.
    
    Args:
        practice_df: Practice phase pupil data
        practice_path: Path to practice behavioral CSV file
        
    Returns:
        Merged dataframe with practice behavioral columns added
    """
    # Load practice behavioral data
    practice_behavioral = pl.read_csv(practice_path)
    
    # Extract numeric subject ID from subject column (e.g., "1016_VD" -> "1016")
    practice_df = practice_df.with_columns([
        pl.col("subject").str.extract(r'^(\d+)', 1).alias("subject_id")
    ])
    
    # Convert practice behavioral subject to string for joining
    practice_behavioral = practice_behavioral.with_columns([
        pl.col("subject").cast(pl.Utf8).alias("subject_id")
    ])
    
    # Practice phase trials are 1-indexed in our data, but 0-indexed in behavioral file
    # So we need to adjust: trial_number - 1 = behavioral trial
    practice_df = practice_df.with_columns([
        (pl.col("trial_number") - 1).alias("prac_trial")
    ])
    
    # Merge on subject_id and trial
    # event_id and other pupil columns are automatically preserved from left table
    merged = practice_df.join(
        practice_behavioral,
        left_on=["subject_id", "prac_trial"],
        right_on=["subject_id", "trial"],
        how="left",
        suffix="_right"
    )
    
    # Drop temporary columns and duplicate subject column from right table
    cols_to_drop = ["subject_id", "prac_trial"]
    if "subject_right" in merged.columns:
        cols_to_drop.append("subject_right")
    
    merged = merged.drop(cols_to_drop)
    
    return merged


def merge_study_with_gf(study_df: pl.DataFrame, study_gf_path: Path) -> pl.DataFrame:
    """
    Merge study phase data with study_GF behavioral data.
    
    Args:
        study_df: Study phase pupil data
        study_gf_path: Path to study_GF CSV file
        
    Returns:
        Merged dataframe with study_GF columns added
    """
    # Load study_GF data
    study_gf = pl.read_csv(study_gf_path)
    
    # Extract numeric subject ID from subject column (e.g., "1016_VD" -> "1016")
    study_df = study_df.with_columns([
        pl.col("subject").str.extract(r'^(\d+)', 1).alias("subject_id")
    ])
    
    # Convert study_GF subject to string for joining
    study_gf = study_gf.with_columns([
        pl.col("subject").cast(pl.Utf8).alias("subject_id")
    ])
    
    # Study phase trials are 1-indexed in our data, but 0-indexed in study_GF
    # So we need to adjust: trial_number - 1 = study_GF trial
    study_df = study_df.with_columns([
        (pl.col("trial_number") - 1).alias("study_trial")
    ])
    
    # Merge on subject_id and trial
    # event_id and other pupil columns are automatically preserved from left table
    merged = study_df.join(
        study_gf,
        left_on=["subject_id", "study_trial"],
        right_on=["subject_id", "trial"],
        how="left",
        suffix="_right"
    )
    
    # Drop temporary columns and duplicate subject column from right table
    cols_to_drop = ["subject_id", "study_trial"]
    if "subject_right" in merged.columns:
        cols_to_drop.append("subject_right")
    
    merged = merged.drop(cols_to_drop)
    
    return merged


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Merge pupil tracking data with experimental event markers (memory-efficient streaming version)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  # Process large dataset with streaming
  python merge_pupil_events_streaming.py \\
    --message-data data/messagedata_Exp3symbols2025_12_28.csv \\
    --pupil-data data/pupildata_Exp3symbols2025_12_28.csv \\
    --output-dir data \\
    --practice-data data/prac_Exp3Symbols_2025_12_28.csv \\
    --study-gf data/study_GF_2025_12_28.csv \\
    --test-gf data/test_GF_2025_12_28.csv
        """
    )
    
    parser.add_argument(
        "--message-data",
        type=Path,
        required=True,
        help="Path to message data CSV file (event markers)"
    )
    
    parser.add_argument(
        "--pupil-data",
        type=Path,
        required=True,
        help="Path to pupil data CSV file (measurements)"
    )
    
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for output CSV files (will be created if it doesn't exist)"
    )
    
    parser.add_argument(
        "--test-gf",
        type=Path,
        required=False,
        help="Path to test_GF CSV file (for merging with test phase data)"
    )
    
    parser.add_argument(
        "--practice-data",
        type=Path,
        required=False,
        help="Path to practice behavioral CSV file (for merging with practice phase data)"
    )
    
    parser.add_argument(
        "--study-gf",
        type=Path,
        required=False,
        help="Path to study_GF CSV file (for merging with study phase data)"
    )
    
    return parser.parse_args()


def match_pupil_to_intervals_for_phase(
    pupil_df: pl.DataFrame,
    intervals_df: pl.DataFrame,
    phase: str
) -> pl.DataFrame:
    """
    Match pupil data to intervals for a specific phase only.
    More memory efficient than processing all phases at once.
    """
    # Filter intervals for this phase only
    phase_intervals = intervals_df.filter(pl.col("phase") == phase)
    
    if len(phase_intervals) == 0:
        return pl.DataFrame()
    
    # Rename time column
    pupil_df = pupil_df.rename({"time": "pupil_time"})
    
    subjects = pupil_df.select("subject").unique()["subject"].to_list()
    print(f"    Processing {len(subjects)} subjects for {phase} phase...")
    
    results = []
    
    # Process subjects one at a time for max memory efficiency
    for idx, subject in enumerate(subjects, 1):
        if idx % 5 == 0:
            print(f"      Subject {idx}/{len(subjects)}...")
        
        subject_pupil = pupil_df.filter(pl.col("subject") == subject).sort("pupil_time")
        subject_intervals = phase_intervals.filter(pl.col("subject") == subject).sort("start_time")
        
        if len(subject_intervals) == 0:
            continue
        
        matched = subject_pupil.join_asof(
            subject_intervals,
            left_on="pupil_time",
            right_on="start_time",
            strategy="backward"
        )
        
        matched = matched.filter(
            (pl.col("pupil_time") <= pl.col("end_time")) &
            pl.col("end_time").is_not_null()
        )
        
        if len(matched) > 0:
            results.append(matched)
        
        del subject_pupil, subject_intervals, matched
        
        # Consolidate every 5 subjects
        if len(results) >= 5:
            temp = pl.concat(results)
            results = [temp]
            del temp
    
    if not results:
        return pl.DataFrame()
    
    all_matched = pl.concat(results)
    del results
    
    # Rename back and select columns
    all_matched = all_matched.rename({"pupil_time": "time"})
    
    final_cols = ["event_id", "subject", "event_type", "trial_number", "phase"] + [
        col for col in PUPIL_COLS if col not in ["subject", "event_id"]
    ]
    all_matched = all_matched.select(final_cols)
    
    # Sort by subject first, then by event_id within each subject
    return all_matched.sort(["subject", "event_id"])


def main():
    """Process each phase separately to minimize memory usage."""
    args = parse_args()
    
    message_file = args.message_data
    pupil_file = args.pupil_data
    output_path = args.output_dir
    output_path.mkdir(parents=True, exist_ok=True)
    
    if not message_file.exists():
        raise FileNotFoundError(f"Message data file not found: {message_file}")
    if not pupil_file.exists():
        raise FileNotFoundError(f"Pupil data file not found: {pupil_file}")
    
    print("=" * 80)
    print("Pupil Data & Event Merger (Memory-Efficient Streaming Version)")
    print("=" * 80)
    
    # Load and parse message data
    print("\n[1/3] Loading message data...")
    message_df = pl.read_csv(message_file, columns=MESSAGE_COLS)
    print(f"  Loaded {len(message_df):,} message events")
    
    print("\n[2/3] Parsing event intervals...")
    intervals_df = parse_message_data(message_df)
    print(f"  Created {len(intervals_df):,} time intervals")
    
    del message_df  # Free memory
    
    # Load pupil data once (will be filtered per phase)
    print("\n[3/3] Processing phases...")
    print(f"  Loading pupil data from {pupil_file.name}...")
    pupil_df = pl.read_csv(pupil_file, columns=PUPIL_COLS)
    print(f"  Loaded {len(pupil_df):,} pupil measurements")
    
    # Process each phase separately
    for phase in ["Practice", "Study", "Test"]:
        print(f"\n  {'='*60}")
        print(f"  Processing {phase} Phase")
        print(f"  {'='*60}")
        
        # Match pupil data for this phase only
        phase_data = match_pupil_to_intervals_for_phase(pupil_df, intervals_df, phase)
        
        if len(phase_data) == 0:
            print(f"    ⚠️  Warning: No data for {phase} phase")
            continue
        
        print(f"    Matched {len(phase_data):,} pupil measurements")
        
        # Merge with behavioral data
        if phase == "Practice" and args.practice_data and args.practice_data.exists():
            print(f"    Merging with {args.practice_data.name}...")
            phase_data = merge_practice_with_behavioral(phase_data, args.practice_data)
        
        if phase == "Study" and args.study_gf and args.study_gf.exists():
            print(f"    Merging with {args.study_gf.name}...")
            phase_data = merge_study_with_gf(phase_data, args.study_gf)
        
        if phase == "Test" and args.test_gf and args.test_gf.exists():
            print(f"    Merging with {args.test_gf.name}...")
            phase_data = merge_test_with_gf(phase_data, args.test_gf)
        
        # Sort by subject and event_id before writing
        print(f"    Sorting {len(phase_data):,} rows by subject and event_id...")
        phase_data = phase_data.sort(["subject", "event_id"])
        
        # Write to disk immediately
        output_file = output_path / f"{phase.lower()}_phase_data.csv"
        print(f"    Writing {len(phase_data):,} rows to {output_file}...")
        phase_data.write_csv(output_file)
        print(f"    ✓ Saved {len(phase_data):,} rows")
        print(f"    File size: ~{output_file.stat().st_size / 1024 / 1024:.1f} MB")
        
        # Free memory before next phase
        del phase_data
    
    print("\n" + "=" * 80)
    print("Processing complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
