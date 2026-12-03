"""Load the paper's EDP inputs and frozen models, or construct a labelled teaching control."""

import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler

FEATURES = ("wind_speed", "air_density", "turbulence_intensity")
TURBINES = {"Turbine_A": "T01", "Turbine_B": "T06"}
UPSTREAM_COMMIT = "8e256b16be616ab405830be8c5766b433ad1c7d5"
UPSTREAM = f"https://raw.githubusercontent.com/sltzgs/XAI4WindPowerCurves/{UPSTREAM_COMMIT}"
RECORD = "https://zenodo.org/records/15119924"
EDP = "https://edp.com/en/innovation/data"
EDP_DOWNLOADS = {
    ("mast", 2016): "https://edp.com/sites/default/files/document/2025-04/Onsite-MetMast-SCADA-data-2016.xlsx",
    ("mast", 2017): "https://edp.com/sites/default/files/document/2025-04/Onsite-MetMast-SCADA-data-2017.xlsx",
    ("scada", 2016): "https://edp.com/sites/default/files/document/2025-04/Wind-Turbine-SCADA-signals-2016.xlsx",
    ("scada", 2017): "https://edp.com/sites/default/files/document/2025-04/Wind-Turbine-SCADA-signals-2017_0.xlsx",
}
METADATA_SHA256 = "28fedcc62f7733f5e2c96685b63753000fd8a29dc9a87f2668d070995db0e45b"
UPSTREAM_DEPS = ("numpy==1.24.4", "pandas==1.5.3", "scipy==1.10.1", "scikit-learn==1.1.3",
                 "tqdm==4.67.1", "ipywidgets==8.1.5", "matplotlib==3.8.4")
SCADA_COLUMNS = ("Amb_WindSpeed_Avg", "Amb_WindSpeed_Std", "Grd_Prod_Pwr_Avg")
MAST_COLUMNS = ("Avg_Pressure", "Avg_AmbientTemp", "Avg_Humidity", "Var_Windspeed2")


def download(url, path, timeout=22, validator=None):
    """Cache completed downloads and reject unexpected HTML responses."""
    path = Path(path)
    if path.exists():
        if validator:
            validator(path)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    try:
        with urlopen(Request(url, headers={"User-Agent": "Wind-XAI-Experiment/1.0"}), timeout=timeout) as response:
            if "text/html" in response.headers.get("Content-Type", ""):
                raise ValueError(f"Expected a data file, got HTML from {url}")
            with temporary.open("wb") as output:
                while chunk := response.read(1 << 20):
                    output.write(chunk)
        if validator:
            validator(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def author_module(cache):
    """Load the pinned upstream utils under the name the model pickle expects."""
    path = download(f"{UPSTREAM}/utils.py", Path(cache) / "utils.py")
    if sha256(path) != "e8b83477ca233f8b5341594b7c9acd810c4a774b85b2d2f4a5b064ab8b23be82":
        raise ValueError("Pinned author utils failed its SHA-256 check")
    spec = importlib.util.spec_from_file_location("utils", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def download_model(cache):
    """Use Zenodo file metadata to resolve the actual pickle name and verify its checksum."""
    cache = Path(cache)
    manual = cache / "dct_models.pkl"
    if manual.exists():
        return manual
    metadata = urlopen(f"https://zenodo.org/api/records/15119924", timeout=14)
    with metadata:
        files = json.load(metadata)["files"]
    exact = [item for item in files if item["key"] == "dct_models.pkl"]
    candidates = exact or [item for item in files if item["key"].endswith((".pkl", ".pickle"))]
    if len(candidates) != 1:
        raise ValueError(f"Could not identify the author model pickle at {RECORD}")
    item = candidates[0]
    algorithm, checksum = item["checksum"].split(":", 1)

    def verify(file):
        with Path(file).open("rb") as stream:
            if hashlib.file_digest(stream, algorithm).hexdigest() != checksum:
                raise ValueError("Zenodo checksum mismatch")

    links = item["links"]
    url = links.get("content") or f"{RECORD}/files/{item['key']}?download=1"
    return download(url, cache / item["key"], validator=verify)


def find_edp_file(directory, year, kind):
    """Accept original EDP annual CSV or XLSX names and unambiguous renamed copies."""
    candidates = []
    for path in Path(directory).iterdir():
        name = path.stem.lower()
        if path.suffix.lower() not in {".csv", ".xlsx"} or str(year) not in name:
            continue
        mast = "mast" in name
        if (kind == "mast" and mast) or (kind == "scada" and not mast and re.search("signal|scada", name)):
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError(f"No {kind} file for {year} in {directory}. See {EDP}.")
    if len(candidates) != 1:
        raise ValueError(f"Multiple {kind} files for {year}: {[file.name for file in candidates]}")
    return candidates[0]


def resolve_edp(directory):
    """Reuse supplied originals and try the official source for any missing annual file."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    missing = []
    for (kind, year), url in EDP_DOWNLOADS.items():
        try:
            find_edp_file(directory, year, kind)
        except FileNotFoundError:
            path = directory / f"EDP_{kind}_{year}.xlsx"

            def verify_workbook(file):
                with file.open("rb") as stream:
                    if stream.read(4) != b"PK\x03\x04":
                        raise ValueError("Expected an XLSX workbook")

            try:
                download(url, path, validator=verify_workbook)
            except (OSError, ValueError) as error:
                missing.append(f"{kind} {year}: {error}")
    if missing:
        raise RuntimeError(f"Add the original EDP files to {directory}. Downloads failed: " + " | ".join(missing))


def read_table(path, required):
    """Read only the fields used by the paper; allow common EDP CSV separators."""
    if path.suffix.lower() == ".xlsx":
        frame = pd.read_excel(path, engine="calamine", usecols=lambda name: str(name).strip() in required)
    else:
        frame = pd.read_csv(path, sep=None, engine="python", usecols=lambda name: str(name).strip() in required)
    frame.columns = frame.columns.str.strip()
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing EDP columns {sorted(missing)}")
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], utc=True, format="mixed")
    return frame


def edp_observations(directory):
    files = {kind: [find_edp_file(directory, year, kind) for year in (2016, 2017)] for kind in ("scada", "mast")}
    scada = pd.concat([read_table(p, ("Timestamp", "Turbine_ID", *SCADA_COLUMNS)) for p in files["scada"]])
    mast = pd.concat([read_table(p, ("Timestamp", *MAST_COLUMNS)) for p in files["mast"]])
    mast = mast.loc[mast["Var_Windspeed2"] < 25].drop_duplicates("Timestamp").set_index("Timestamp")
    temperature = mast["Avg_AmbientTemp"] + 273.15
    pressure = mast["Avg_Pressure"] * 100
    humidity = mast["Avg_Humidity"] / 100
    vapor = 0.0000205 * np.exp(0.0631846 * temperature)
    density = (pressure / 287.05 - humidity * vapor * (1 / 287.05 - 1 / 461.5)) / temperature
    scada["turbine"] = scada["Turbine_ID"].astype(str).str.extract(r"(T\d\d)", expand=False)
    data = {}
    for label, sensor in TURBINES.items():
        rows = scada.loc[scada["turbine"] == sensor].drop_duplicates("Timestamp").set_index("Timestamp").sort_index()
        data[label] = pd.DataFrame({
            FEATURES[0]: rows[SCADA_COLUMNS[0]],
            FEATURES[1]: density.reindex(rows.index),
            FEATURES[2]: rows[SCADA_COLUMNS[1]] / rows[SCADA_COLUMNS[0]],
            "power_kw": rows[SCADA_COLUMNS[2]],
        })
    return data, [p for group in files.values() for p in group]


class FrozenANN:
    """Predict with neutral weights from the original sklearn ANN without refitting."""

    activation = "logistic"
    out_activation_ = "identity"

    def __init__(self, weights, intercepts):
        self.coefs_ = [np.asarray(weights_layer) for weights_layer in weights]
        self.intercepts_ = [np.asarray(bias_layer) for bias_layer in intercepts]

    def predict(self, model_space_x):
        hidden = np.asarray(model_space_x)
        for weights, intercept in zip(self.coefs_[:-1], self.intercepts_[:-1], strict=True):
            hidden = expit(hidden @ weights + intercept)
        return (hidden @ self.coefs_[-1] + self.intercepts_[-1]).ravel()


class FrozenScaler:
    """Apply the published scaler parameters; no data are used to refit them."""

    def __init__(self, scale, offset):
        self.scale = np.asarray(scale)
        self.offset = np.asarray(offset)

    def transform(self, x):
        return np.asarray(x)*self.scale + self.offset


def verify_metadata(path):
    if sha256(path) != METADATA_SHA256:
        raise ValueError("Pinned author split metadata failed its SHA-256 check")


def legacy_export(metadata, model, cache):
    """Run the original pickle loading step through a version-pinned Python 3.10 process."""
    cache = Path(cache).resolve()
    script = Path(__file__).with_name("legacy_export.py").resolve()
    tag = sha256(model) if model else "splits"
    artifact = cache / f"author_export_{tag}.json"
    if not artifact.exists():
        executable = shutil.which("uv")
        if executable is None:
            raise RuntimeError("Install uv to read the legacy author pickles: python -m pip install uv")
        temporary = artifact.with_suffix(".part")
        command = [executable, "run", "--no-project", "--python", "3.10"]
        for dependency in UPSTREAM_DEPS:
            command.extend(["--with", dependency])
        command.extend(["python", str(script), "--metadata", str(metadata), "--output", str(temporary),
                        "--upstream", str(cache)])
        if model is not None:
            command.extend(["--models", str(model)])
        try:
            subprocess.run(command, check=True)
            temporary.replace(artifact)
        finally:
            temporary.unlink(missing_ok=True)
    return json.loads(artifact.read_text(encoding="utf-8"))


def load_wind(directory, cache, allow_author_pickles, refit_seed=None):
    """Join EDP observations to author splits and keep only later dates for the new experiment."""
    if not allow_author_pickles:
        raise ValueError("Set ALLOW_AUTHOR_PICKLES=True only for the pinned author metadata and official Zenodo weights.")
    directory, cache = Path(directory).resolve(), Path(cache).resolve()
    resolve_edp(directory)
    tables, origins = edp_observations(directory)
    author = author_module(cache)
    metadata = download(f"{UPSTREAM}/dct_data.pkl", cache / "dct_data.pkl", validator=verify_metadata)
    model_file = None if refit_seed is not None else directory / "dct_models.pkl"
    if model_file is not None and not model_file.exists():
        try:
            model_file = download_model(cache)
        except (OSError, ValueError, KeyError) as error:
            raise RuntimeError(f"Download the official model pickle from {RECORD} and place it at {model_file}") from error
    data_export = legacy_export(metadata, model_file, cache)

    datasets = {}
    for turbine_number, (name, observed) in enumerate(tables.items()):
        meta = data_export[name]
        parts = {}
        for split in ("train", "val", "test"):
            timestamps = pd.to_datetime(meta["splits_ns"][split], unit="ns", utc=True)
            if not timestamps.is_unique:
                raise ValueError(f"Non-unique timestamps in {name} {split}")
            selected = observed.reindex(timestamps).sort_index()
            if invalid := int((~np.isfinite(selected.to_numpy())).any(axis=1).sum()):
                raise ValueError(f"{name} {split}: {invalid} of {len(selected)} author timestamps could not be reconstructed.")
            parts[split] = selected
        # The upstream test timestamp list overlaps the end of the upstream training year.
        # Keep that split for reproducing the paper's RMSE, and remove it for new inference.
        cutoff = max(parts["train"].index.max(), parts["val"].index.max())
        official = parts["test"]
        parts["test"] = official.loc[official.index > cutoff]
        scaler = FrozenScaler(meta["scale"], meta["offset"])
        if refit_seed is None:
            model = FrozenANN(meta["weights"], meta["intercepts"])
            np.testing.assert_allclose(model.predict(meta["probe_x"]), meta["probe_kw"], rtol=1e-7, atol=1e-5)
            diagnostics = {key: meta[key] for key in ("author_ann_rmse", "author_phys_rmse", "author_phys_alignment")}
        else:
            # Wind Appendix A.2 settings. The seeded refit is a different estimator from Zenodo.
            model = MLPRegressor(hidden_layer_sizes=(3, 3), activation="logistic", solver="adam",
                                 learning_rate_init=.1, learning_rate="adaptive", max_iter=10000,
                                 tol=1e-6, alpha=0, early_stopping=True, n_iter_no_change=100,
                                 random_state=refit_seed+turbine_number)
            starting_split = parts["train"]
            model.fit(scaler.transform(starting_split[list(FEATURES)].to_numpy()), starting_split["power_kw"])
            diagnostics = {"refit_iterations": model.n_iter_,
                           "refit_validation_r2": model.best_validation_score_}
        datasets[name] = {
            **parts, "official_test": official, "model": model, "scaler": scaler,
            "published_diagnostics": diagnostics,
        }
    paths = [*origins, metadata] + ([model_file] if model_file is not None else [])
    provenance = {str(path): sha256(path) for path in paths}
    return datasets, author, provenance


def synthetic_turbines(seed):
    """Create two correlated, wind-shaped teaching fixtures. They are not EDP data."""
    rng = np.random.default_rng(seed)
    series = {}
    for index, name in enumerate(TURBINES):
        time = pd.date_range("2016-01-01", periods=2100, freq="8h", tz="UTC")
        n = len(time)
        day = np.arange(n) / 3
        wind = np.clip(9.1 + 2.2*np.sin(day/6 + index) + 2.0*np.cos(day/30) + rng.normal(0, 2.7, n), 2.5, 17)
        density = 1.22 + 0.035*np.cos(day/28) + 0.0015*(wind-9) + rng.normal(0, .014, n)
        ti = np.clip(.105 + 0.003*(wind-9) + rng.normal(0, .022, n), .035, .21)
        curve = np.clip((wind**3 - 3**3) / (12**3 - 3**3), 0, 1)
        power = np.clip(2000 * curve * (density/1.22)**0.45 + (ti-.105) * 900 * (0.7-curve)
                        + index*12 + rng.normal(0, 14, n), 0, 2050)
        frame = pd.DataFrame(np.column_stack([wind, density, ti, power]), index=time, columns=[*FEATURES, "power_kw"])
        train, val, test = frame.iloc[:830], frame.iloc[830:1050], frame.iloc[1050:]
        scaler = MinMaxScaler().fit(train[list(FEATURES)].to_numpy())
        # Train only a teaching predictor. The wind path keeps the author's frozen estimator.
        model = MLPRegressor(hidden_layer_sizes=(3, 3), activation="logistic",
                             solver="lbfgs", max_iter=1800, max_fun=30000, random_state=seed+index)
        model.fit(scaler.transform(train[list(FEATURES)].to_numpy()), train["power_kw"]/2000)
        model.coefs_[-1] *= 2000
        model.intercepts_[-1] *= 2000
        series[name] = {"train": train, "val": val, "test": test, "model": model, "scaler": scaler, "physics": None}
    return series
