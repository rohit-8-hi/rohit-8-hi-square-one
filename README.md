# Square One Task 1 — Chess Elo Prediction

- **Candidate Name:** Rohit Sai P
- **Roll Number:** 260107072
- **Task Attempted:** Task 1 only (Task 2 bonus not attempted)

## Overview
This repository contains my submission for **Square One Task 1**, predicting `white_elo` and `black_elo` (`{game_id}_white`, `{game_id}_black`) evaluated by Mean Absolute Error (MAE).

## Approach Summary
- **Data Cleaning & Target Framing:** Parsed and filtered Elo values to a valid range, deduplicated games by `game_id`, and modeled `avg_elo` and `elo_diff` before reconstructing clipped White/Black ratings.
- **Feature Engineering:** Extracted move-string statistics (move/ply counts, captures, checks, mates, promotions, castling, disambiguation counts, rates) and categorical metadata codes (`result`, `time_control`, `eco`, `termination`).
- **Text Stacking & Model:** Built word/character TF-IDF representations with 5-fold out-of-fold `Ridge` predictions (`ridge_avg`, `ridge_diff`), then trained 5-fold `LightGBM` (`regression_l1`) regressors.
- **Verification:** Verified `task1/submission.csv` against `sample_submission.csv` (14,732 prediction rows, `id,elo` header, exact ID order, zero `NaN`/`null`/`inf`).

