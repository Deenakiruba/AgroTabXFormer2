# AgroTabXFormer2
Code and data for "Agroclimatic Forecasting of Rainfall and Temperature for Crop Sowing and Thermal-Time-Based Harvest prediction Using Artificial Intelligence"

The code predicts the rice harvest day (days after sowing) from information available on the day of sowing, for six agroclimatic zones of Tamil Nadu, India, using NASA POWER daily data for 1 January 1981 – 31 August 2025.

## Overview

The harvest-day target is a thermal-time reference date: the first day, counting the sowing day as day 1, on which growing degree days accumulated after sowing (AGDD; base temperature 10 °C) reach 1900 °C-days, the requirement of the reference cultivar CO 47 (search horizon 170 days). Seven rice seasons are each assigned a fixed representative sowing date and applied to every district, giving one observation per district–season–year: 1,866 sowing events. Sowings in 2025 that did not reach the requirement by 31 August 2025 are excluded.

Each event has 27 inputs known at sowing: sowing year and day of year; sowing-day soil moisture, relative humidity and maximum and minimum temperature; 30-day pre-sowing rainfall, mean temperature, GDD, soil moisture and relative humidity; 90-day pre-sowing rainfall, mean temperature and GDD; and one-hot encoded district (6) and season (7). Post-sowing GDD, AGDD and harvest day define the target only and are never model inputs.

**AgroTabXFormer** projects the 27 inputs with a dense layer into eight learned tokens (dimension 64), models their interactions with two Transformer blocks (four heads), aggregates the tokens by attention pooling, and predicts the deviation of harvest day from the training-period district–season mean, which is then added back.


## Evaluation protocol

- **Cross-validation:** five year-blocked rolling-origin folds, each training on all earlier years and testing on 1991–1997, 1998–2004, 2005–2011, 2012–2018 and 2019–2025. Sowings from the last training year whose harvest falls in the test block are excluded from training.
- **Training:** scalers and the district–season climatology are fitted on training years only; hyperparameters are fixed in advance (learning rate 1e-3, batch size 32, up to 300 epochs, early stopping with patience 25 on the last 15% of training years); five seeds (42, 7, 123, 2024, 999).
- **Models:** Random Forest, XGBoost, LSTM, CNN, Transformer, TabTransformer and AgroTabXFormer, compared with district–season climatology, persistence and a climatological GDD projection.
- **Statistics:** pairwise Diebold–Mariano tests (Harvey–Leybourne–Newbold correction) on yearly mean squared-error differentials with Holm adjustment; year-block bootstrap confidence intervals for RMSE differences; split-conformal 90% prediction intervals calibrated on earlier folds.


## Data

Daily data were downloaded from the NASA POWER Data Access Viewer (https://power.larc.nasa.gov/data-access-viewer) for the grid cell containing each district centroid (MERRA-2, 0.5° × 0.625°). Variables: `T2M_MAX`, `T2M_MIN`, `RH2M`, `GWETTOP`, `PRECTOTCORR`. `build_dataset.py` writes one cleaned file per district (`Clean_<District>.csv`) and `model_dataset.csv`.

## Requirements

Tested with:
```
Python 3.13.2
torch 2.6.0 (CUDA 12.4)
scikit-learn 1.9.1
xgboost 3.4.0
numpy, pandas, scipy, matplotlib
shap            
## Version history
```
- **v2:** five-fold cross-validation with purging, five seeds and three baselines; PyTorch implementation; ablation, threshold sensitivity, SHAP and error propagation. Supersedes v1.
- **v1:** earlier analysis, retained for record only. Its results are not those reported in the paper.


## Citation

Citation details will be added on publication.

## License

MIT
