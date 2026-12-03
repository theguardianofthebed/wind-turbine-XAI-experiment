# Wind Turbine XAI Experiment

[Open the notebook in Colab](https://colab.research.google.com/github/theguardianofthebed/wind-turbine-XAI-experiment/blob/research/wind-xai-experiment/wind_xai_experiment.ipynb) · [Notebook on GitHub](wind_xai_experiment.ipynb)

The notebook compares six signed attribution methods on the same frozen predictor per turbine. It investigates how VXAI #32 (Neighborhood Continuity) relates to two Fidelity measures, with a known-model control and a repeat on another turbine. The notebook's Markdown explains each code cell in English.

## Start here

- In Colab, open the link above and run the notebook on a CPU runtime. **Synthetic** is the default. It exercises the full explanatory workflow on labelled teaching data.
- For the verified real-data run, select **wind_refit** and set `ALLOW_AUTHOR_PICKLES = True` for the pinned author split metadata. The loader downloads the four official 2016–2017 [EDP Wind Farm 1](https://edp.com/en/innovation/data) workbooks. If needed, place the original CSV/XLSX files in `data/`, or change `DATA_DIR`. Filenames must include the year. SCADA filenames should contain `signals` or `scada`; met mast filenames should contain `mast`.
- To use the original fitted weights, select **wind**. The loader fetches split metadata from the pinned author repository and tries [the original Zenodo model record](https://zenodo.org/records/15119924). If Zenodo download is unavailable in the runtime, download the official pickle and place it at `data/dct_models.pkl`. Only then enable `ALLOW_AUTHOR_PICKLES`. The legacy export uses an isolated Python 3.10 environment through `uv` for the author pickle formats.
- In a local Jupyter environment, clone the research branch, launch Jupyter from its repository root, and run the same notebook. Use Colab or Linux for the EDP modes because the upstream helper assumes the Unix fork start method. The bootstrap checks for the package dependencies. A recent Python/NumPy/pandas/matplotlib scientific environment is expected.

## Repository files

| File | Role |
|---|---|
| [wind_xai_experiment.ipynb](wind_xai_experiment.ipynb) | Main run and explanation of design, methods, results and limitations. |
| [wind_assets.py](wind_assets.py) | Source verification, EDP parsing and timestamp alignment, and synthetic teaching data. |
| [legacy_export.py](legacy_export.py) | Isolated export of split times, scaler and ANN weights from the authors' pickle formats, with prediction-parity probes. |
| [experiment.py](experiment.py) | Six explainers, VXAI metric adaptations, paired analyses, and the known-model control. |
| [requirements.txt](requirements.txt) | Additional dependencies for the notebook. |

The original test split is retained to check the authors’ predictive RMSE in **wind** mode. The new attribution analysis excludes times on or before the last training/validation timestamp. The original model archive also contains the author physics diagnostics, which are reported separately in **wind** mode. New metric and attribution tables go under `results/<mode>/`. Raw source files and generated caches stay local.

## Verification status

All notebook code cells ran in the local Python/IPython runner in **synthetic** and **wind_refit** modes. The EDP run downloaded the official 2016–2017 workbooks and reconstructed the author timestamps. See [RESULTS.md](RESULTS.md) for the completed real-data comparison. The official Zenodo weight archive was unavailable from the execution environment. The **wind** data and model loading path was checked with official author metadata and generated replacements for the weights and measurements; original-weight predictions and physics diagnostics are pending the archive.

## Sources

- [Letzgus and Müller, *Energy and AI* (2024)](https://doi.org/10.1016/j.egyai.2023.100328), [author code](https://github.com/sltzgs/XAI4WindPowerCurves/tree/8e256b16be616ab405830be8c5766b433ad1c7d5)
- [Langer et al., *Artificial Intelligence* (2021)](https://doi.org/10.1016/j.artint.2021.103473)
- [Dembinsky et al., *Unifying VXAI* (2026)](https://vxai.dfki.de/assets/UnifyingVXAISurvey.pdf)
