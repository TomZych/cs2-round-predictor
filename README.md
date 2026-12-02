# cs2-round-predictor

CS2 round-win probability models (CS 412, UIC). Run every command from the repo root.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Round-level pipeline (main results)

Download the pro dataset into `data/raw/hf/`:

```bash
mkdir -p data/raw/hf
for f in full_team_round_economy full_rounds full_maps; do
  curl -L -o data/raw/hf/$f.parquet \
    https://huggingface.co/datasets/sneakyzero/cs2-pro-round-economy/resolve/main/data/$f.parquet
done
```

Optional: put CS2 `.dem` files in `data/demos/hue/` for the matchmaking test.

```bash
python src/round_features.py   # -> data/processed/rounds_pro.csv
python src/parse_demos.py      # -> data/processed/rounds_hue.csv (needs .dem files)
python src/train_rounds.py     # -> results_rounds.csv, multiseed_rounds.csv, results_hue_rounds.csv
python src/analysis.py         # -> ablation, learning curve, importance, breakdown CSVs
```

The CSVs are saved to `data/processed/`, and the figures to `report/figures/`. If there are no demos, `train_rounds.py` skips the matchmaking test.

## 2. FACEIT match-level study (optional)

You need a FACEIT Data API key. Put it in a `.env` file in the repo root:

```
FACEIT_API_KEY=your_key_here
```

```bash
python src/collect.py top_specific EU 100 100   # top 100 players x 100 matches -> data/raw/EU/*.json (also: NA)
python src/features.py EU                       # -> data/processed/matches_EU.csv
python src/train.py EU                          # -> results_EU.csv, multiseed_EU.csv, report/figures/calibration_EU.png
```

`data/` and `.env` are gitignored, so you have to generate them locally.
