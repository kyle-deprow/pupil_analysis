# Pupil Data Analysis - E3 Symbols Study

This repository contains analysis code and data for pupil tracking experiments related to the E3 Symbols study.

## Quick Start with UV

### Cold Start: Install UV

UV is a fast Python package installer and resolver. If you don't have UV installed, follow these steps:

#### Linux/macOS
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

#### Windows (PowerShell)
```powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Verify Installation
```bash
uv --version
```

### Sync Dependencies

Once UV is installed, synchronize the project dependencies:

```bash
uv sync
```

This command will:
- Create a virtual environment (`.venv`) if it doesn't exist
- Install all dependencies specified in `pyproject.toml`
- Generate/update `uv.lock` for reproducible builds

### Activate the Virtual Environment

#### Linux/macOS
```bash
source .venv/bin/activate
```

#### Windows
```powershell
.venv\Scripts\activate
```

## Running the Analysis

### Pupil Data & Event Merger

The main analysis script merges continuous pupil tracking data with experimental event markers. It processes three experimental phases (Practice, Study, Test) and integrates behavioral response data.

#### Basic Usage

```bash
uv run python scripts/merge_pupil_events.py \
  --message-data "preliminary data/messagedata_Exp3symbols2025_11_04.csv" \
  --pupil-data "preliminary data/pupildata_Exp3symbols_5percent_sample.csv" \
  --output-dir "preliminary data/processed" \
  --practice-data "preliminary data/prac_Exp3Symbols_2025_11_04.csv" \
  --study-gf "preliminary data/study_GF_2025_11_04.csv" \
  --test-gf "preliminary data/test_GF_2025_11_04.csv"
```

#### Script Options

- `--message-data`: Path to message/event data CSV (required)
- `--pupil-data`: Path to pupil measurements CSV (required)
- `--output-dir`: Directory for output files (required)
- `--practice-data`: Path to practice behavioral data CSV (optional)
- `--study-gf`: Path to study behavioral data CSV (optional)
- `--test-gf`: Path to test behavioral data CSV (optional)

#### Output Files

The script generates three CSV files in the output directory:

1. **practice_phase_data.csv**: Practice phase pupil data + behavioral responses
2. **study_phase_data.csv**: Study phase pupil data + behavioral responses
3. **test_phase_data.csv**: Test phase pupil data + behavioral responses

All outputs are sorted by subject, trial_number, and time for easy analysis.

#### View Help

```bash
uv run python scripts/merge_pupil_events.py --help
```

## Project Structure

```
pupil/
├── data/
│   ├── messagedata_Exp3symbols2025_11_04.csv       # Event markers
│   ├── pupildata_Exp3symbols2025_11_04.csv         # Full pupil data (~17M rows)
│   ├── pupildata_Exp3symbols_5percent_sample.csv   # 5% sample for testing
│   ├── prac_Exp3Symbols_2025_11_04.csv             # Practice behavioral data
│   ├── study_GF_2025_11_04.csv                     # Study behavioral data
│   ├── test_GF_2025_11_04.csv                      # Test behavioral data
│   └── processed/                                   # Output directory
├── merge_pupil_events.py              # Main analysis script
├── pyproject.toml                     # Project configuration
├── REQUIREMENTS.md                    # Detailed requirements
├── PROJECT_CONTEXT.md                 # Complete project documentation
└── README.md                          # This file
```

## Dependencies

Core dependencies (automatically installed with `uv sync`):
- pandas
- numpy
- matplotlib
- seaborn
- scipy

Development dependencies (install with `uv sync --extra dev`):
- jupyter
- ipykernel
- pytest
- black
- ruff
