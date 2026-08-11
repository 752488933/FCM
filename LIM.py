"""
FCM-matched forcing-conditioned lag-8 noise-forced LIM.

Input
-----
inputs: [N, 3, 8, H, W]
labels: [N, H, W] or [N, 1, H, W]
channels: temperature=0, CO2=1, AOD=2

Model
-----
The temperature state is represented in one shared area-weighted EOF basis.
All eight input months are used:

    z_(t+1) = A [z_(t-7), ..., z_t]
              + B [f_(t-7), ..., f_t]
              + epsilon_t

CO2 is reduced from the broadcast 2-D field to its original zonal profile
before PCA. AOD uses an area-weighted EOF basis. Ridge regression estimates
the deterministic operator, and the residual covariance supplies Gaussian
noise for ensemble/statistical experiments.

Use exactly the same FCM data protocol outside this module:
- exclude MIROC-ES2L from training and validation;
- use the same retained periods;
- use each dataset's final contiguous 10% as validation;
- purge 8 samples at each train/validation boundary;
- select EOF counts and ridge alpha using validation only;
- evaluate once on MIROC-ES2L 1750-1849.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional, Sequence, Tuple

import numpy as np
from sklearn.decomposition import IncrementalPCA
from sklearn.preprocessing import StandardScaler


Array = np.ndarray


@dataclass
class LIMTrainingBlock:
    """One strict chronological training/validation block."""

    inputs: Array
    labels: Array
    target_months: Array
    name: str = "unnamed"


def build_month_numbers(count: int, first_target_month: int = 9) -> Array:
    if count <= 0:
        raise ValueError("count must be positive")
    if not 1 <= first_target_month <= 12:
        raise ValueError("first_target_month must be in 1..12")
    return ((np.arange(count) + first_target_month - 1) % 12) + 1


def normalize_labels(labels: Array, name: str = "labels") -> Array:
    labels = np.asarray(labels)
    if labels.ndim == 3:
        return labels
    if labels.ndim == 4 and labels.shape[1] == 1:
        return labels[:, 0]
    raise ValueError(
        f"{name} must be [N,H,W] or [N,1,H,W], got {labels.shape}"
    )


class ForcingConditionedLag8LIM:
    """Area-weighted, forcing-conditioned, lag-8, noise-forced LIM."""

    def __init__(
        self,
        n_temperature_modes: int = 60,
        n_co2_modes: int = 3,
        n_aod_modes: int = 10,
        ridge_alpha: float = 1.0e-2,
        noise_shrinkage: float = 0.10,
        pca_batch_size: int = 512,
        work_batch_size: int = 256,
        random_state: int = 429,
        latitudes: Optional[Array] = None,
        lat_order: str = "south_to_north",
    ):
        if min(n_temperature_modes, n_co2_modes, n_aod_modes) < 1:
            raise ValueError("all mode counts must be positive")
        if ridge_alpha < 0:
            raise ValueError("ridge_alpha must be non-negative")
        if not 0 <= noise_shrinkage <= 1:
            raise ValueError("noise_shrinkage must be in [0,1]")
        if pca_batch_size < max(
            n_temperature_modes, n_co2_modes, n_aod_modes
        ):
            raise ValueError("pca_batch_size is smaller than a mode count")
        if lat_order not in {"south_to_north", "north_to_south"}:
            raise ValueError("invalid lat_order")

        self.n_temperature_modes = int(n_temperature_modes)
        self.n_co2_modes = int(n_co2_modes)
        self.n_aod_modes = int(n_aod_modes)
        self.ridge_alpha = float(ridge_alpha)
        self.noise_shrinkage = float(noise_shrinkage)
        self.pca_batch_size = int(pca_batch_size)
        self.work_batch_size = int(work_batch_size)
        self.random_state = int(random_state)
        self.user_latitudes = None if latitudes is None else np.asarray(latitudes)
        self.lat_order = lat_order

        self.temperature_pca: Optional[IncrementalPCA] = None
        self.co2_pca: Optional[IncrementalPCA] = None
        self.aod_pca: Optional[IncrementalPCA] = None
        self.feature_scaler: Optional[StandardScaler] = None

        # Standardized X -> temperature EOF target.
        self.coefficients: Optional[Array] = None
        self.intercept: Optional[Array] = None
        self.noise_covariance: Optional[Array] = None
        self.noise_transform: Optional[Array] = None

        self.monthly_temperature_climatology: Optional[Array] = None
        self.height: Optional[int] = None
        self.width: Optional[int] = None
        self.latitudes: Optional[Array] = None
        self.area_weights: Optional[Array] = None
        self.sqrt_area_flat: Optional[Array] = None

        self.training_sample_count = 0
        self.training_block_names: list[str] = []
        self.discarded_pca_rows: Dict[str, int] = {}
        self.is_fitted = False

    @property
    def features_per_month(self) -> int:
        return (
            self.n_temperature_modes
            + self.n_co2_modes
            + self.n_aod_modes
        )

    @property
    def feature_count(self) -> int:
        return 8 * self.features_per_month

    @staticmethod
    def input_month_numbers(target_months: Array) -> Array:
        target_months = np.asarray(target_months, dtype=np.int64)
        offsets = np.arange(-8, 0, dtype=np.int64)
        return ((target_months[:, None] - 1 + offsets) % 12) + 1

    def _init_geometry(self, height: int, width: int) -> None:
        self.height, self.width = int(height), int(width)
        if self.user_latitudes is not None:
            if len(self.user_latitudes) != height:
                raise ValueError("latitude length does not match grid")
            latitudes = np.asarray(self.user_latitudes, dtype=np.float64)
        elif height == 90:
            latitudes = np.linspace(-89.0, 89.0, 90)
        else:
            step = 180.0 / height
            latitudes = np.linspace(
                -90 + step / 2,
                90 - step / 2,
                height,
            )
        if self.lat_order == "north_to_south":
            latitudes = latitudes[::-1]

        lat_weights = np.cos(np.deg2rad(latitudes))
        lat_weights /= np.mean(lat_weights)
        weights = np.repeat(lat_weights[:, None], width, axis=1)

        self.latitudes = latitudes
        self.area_weights = weights
        self.sqrt_area_flat = np.sqrt(weights.reshape(-1))

    def _validate_block(
        self, block: LIMTrainingBlock
    ) -> Tuple[Array, Array, Array]:
        x = np.asarray(block.inputs)
        y = normalize_labels(block.labels, block.name)
        months = np.asarray(block.target_months, dtype=np.int64)

        if x.ndim != 5 or x.shape[1] != 3 or x.shape[2] != 8:
            raise ValueError(
                f"{block.name}: expected [N,3,8,H,W], got {x.shape}"
            )
        if len(x) != len(y) or len(x) != len(months):
            raise ValueError(f"{block.name}: inconsistent lengths")
        if x.shape[-2:] != y.shape[-2:]:
            raise ValueError(f"{block.name}: spatial shapes differ")
        if np.any((months < 1) | (months > 12)):
            raise ValueError(f"{block.name}: invalid month values")

        if self.height is None:
            self._init_geometry(x.shape[-2], x.shape[-1])
        elif x.shape[-2:] != (self.height, self.width):
            raise ValueError(f"{block.name}: inconsistent grid")
        return x, y, months

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("LIM is not fitted")

    # ---------------- monthly climatology ----------------
    def _fit_monthly_climatology(
        self, blocks: Sequence[LIMTrainingBlock]
    ) -> None:
        sums = np.zeros((12, self.height, self.width), dtype=np.float64)
        counts = np.zeros(12, dtype=np.int64)
        for block in blocks:
            _, labels, months = self._validate_block(block)
            for month in range(1, 13):
                mask = months == month
                if np.any(mask):
                    sums[month - 1] += np.sum(
                        labels[mask], axis=0, dtype=np.float64
                    )
                    counts[month - 1] += int(np.sum(mask))
        if np.any(counts == 0):
            raise RuntimeError(f"empty climatology months: {counts}")
        self.monthly_temperature_climatology = (
            sums / counts[:, None, None]
        )

    # ---------------- streaming PCA ----------------
    def _iter_temp_rows(
        self, blocks: Sequence[LIMTrainingBlock]
    ) -> Iterator[Array]:
        for block in blocks:
            x, y, target_months = self._validate_block(block)
            input_months = self.input_month_numbers(target_months)
            for start in range(0, len(x), self.work_batch_size):
                stop = min(start + self.work_batch_size, len(x))
                temp = np.asarray(x[start:stop, 0], dtype=np.float64)
                clim = self.monthly_temperature_climatology[
                    input_months[start:stop] - 1
                ]
                rows = (temp - clim).reshape(-1, self.height * self.width)
                yield rows * self.sqrt_area_flat[None, :]

                target = np.asarray(y[start:stop], dtype=np.float64)
                target_clim = self.monthly_temperature_climatology[
                    target_months[start:stop] - 1
                ]
                rows = (target - target_clim).reshape(
                    -1, self.height * self.width
                )
                yield rows * self.sqrt_area_flat[None, :]

    def _iter_co2_rows(
        self, blocks: Sequence[LIMTrainingBlock]
    ) -> Iterator[Array]:
        for block in blocks:
            x, _, _ = self._validate_block(block)
            for start in range(0, len(x), self.work_batch_size):
                stop = min(start + self.work_batch_size, len(x))
                co2 = np.asarray(x[start:stop, 1], dtype=np.float64)
                # Recover the original latitude-only signal.
                yield np.mean(co2, axis=-1).reshape(-1, self.height)

    def _iter_aod_rows(
        self, blocks: Sequence[LIMTrainingBlock]
    ) -> Iterator[Array]:
        for block in blocks:
            x, _, _ = self._validate_block(block)
            for start in range(0, len(x), self.work_batch_size):
                stop = min(start + self.work_batch_size, len(x))
                aod = np.asarray(x[start:stop, 2], dtype=np.float64)
                rows = aod.reshape(-1, self.height * self.width)
                yield rows * self.sqrt_area_flat[None, :]

    def _fit_ipca(
        self,
        pca: IncrementalPCA,
        rows: Iterable[Array],
        name: str,
    ) -> None:
        pending: Optional[Array] = None
        for chunk in rows:
            chunk = np.asarray(chunk, dtype=np.float64)
            if not np.all(np.isfinite(chunk)):
                raise ValueError(f"{name} PCA rows contain non-finite values")
            pending = chunk if pending is None else np.concatenate(
                [pending, chunk], axis=0
            )
            while len(pending) >= self.pca_batch_size:
                pca.partial_fit(pending[: self.pca_batch_size])
                pending = pending[self.pca_batch_size :]

        leftover = 0 if pending is None else len(pending)
        if pending is not None and leftover >= pca.n_components:
            pca.partial_fit(pending)
            leftover = 0
        if not hasattr(pca, "components_"):
            raise RuntimeError(f"not enough rows to fit {name} PCA")
        self.discarded_pca_rows[name] = int(leftover)

    def _fit_pcas(self, blocks: Sequence[LIMTrainingBlock]) -> None:
        self.temperature_pca = IncrementalPCA(
            self.n_temperature_modes,
            batch_size=self.pca_batch_size,
        )
        self.co2_pca = IncrementalPCA(
            self.n_co2_modes,
            batch_size=self.pca_batch_size,
        )
        self.aod_pca = IncrementalPCA(
            self.n_aod_modes,
            batch_size=self.pca_batch_size,
        )
        print("Fitting temperature EOF basis...")
        self._fit_ipca(self.temperature_pca, self._iter_temp_rows(blocks), "temperature")
        print("Fitting CO2 zonal-profile PCA basis...")
        self._fit_ipca(self.co2_pca, self._iter_co2_rows(blocks), "co2")
        print("Fitting AOD EOF basis...")
        self._fit_ipca(self.aod_pca, self._iter_aod_rows(blocks), "aod")

    # ---------------- encoding/decoding ----------------
    def _encode_temperature(
        self, temperature: Array, month_matrix: Array
    ) -> Array:
        climatology = self.monthly_temperature_climatology[month_matrix - 1]
        rows = (np.asarray(temperature, dtype=np.float64) - climatology).reshape(
            -1, self.height * self.width
        )
        rows *= self.sqrt_area_flat[None, :]
        scores = self.temperature_pca.transform(rows)
        return scores.reshape(
            len(temperature), 8, self.n_temperature_modes
        )

    def _encode_forcing(self, inputs: Array) -> Tuple[Array, Array]:
        co2 = np.asarray(inputs[:, 1], dtype=np.float64)
        co2_rows = np.mean(co2, axis=-1).reshape(-1, self.height)
        co2_scores = self.co2_pca.transform(co2_rows).reshape(
            len(inputs), 8, self.n_co2_modes
        )

        aod = np.asarray(inputs[:, 2], dtype=np.float64)
        aod_rows = aod.reshape(-1, self.height * self.width)
        aod_rows *= self.sqrt_area_flat[None, :]
        aod_scores = self.aod_pca.transform(aod_rows).reshape(
            len(inputs), 8, self.n_aod_modes
        )
        return co2_scores, aod_scores

    def build_features(self, inputs: Array, target_months: Array) -> Array:
        inputs = np.asarray(inputs)
        target_months = np.asarray(target_months, dtype=np.int64)
        if inputs.ndim != 5 or inputs.shape[1:3] != (3, 8):
            raise ValueError("inputs must be [N,3,8,H,W]")
        input_months = self.input_month_numbers(target_months)
        temp_scores = self._encode_temperature(inputs[:, 0], input_months)
        co2_scores, aod_scores = self._encode_forcing(inputs)
        monthly = np.concatenate(
            [temp_scores, co2_scores, aod_scores], axis=2
        )
        features = monthly.reshape(len(inputs), -1)
        if features.shape[1] != self.feature_count:
            raise RuntimeError("unexpected feature dimension")
        return features

    def encode_target(self, labels: Array, target_months: Array) -> Array:
        labels = normalize_labels(labels)
        target_months = np.asarray(target_months, dtype=np.int64)
        climatology = self.monthly_temperature_climatology[target_months - 1]
        rows = (np.asarray(labels, dtype=np.float64) - climatology).reshape(
            len(labels), self.height * self.width
        )
        rows *= self.sqrt_area_flat[None, :]
        return self.temperature_pca.transform(rows)

    def decode_scores(self, scores: Array, target_months: Array) -> Array:
        target_months = np.asarray(target_months, dtype=np.int64)
        weighted_anomaly = self.temperature_pca.inverse_transform(scores)
        anomaly = weighted_anomaly / self.sqrt_area_flat[None, :]
        anomaly = anomaly.reshape(len(scores), self.height, self.width)
        return anomaly + self.monthly_temperature_climatology[target_months - 1]

    def _iter_xy(
        self, blocks: Sequence[LIMTrainingBlock]
    ) -> Iterator[Tuple[Array, Array]]:
        for block in blocks:
            x, y, months = self._validate_block(block)
            for start in range(0, len(x), self.work_batch_size):
                stop = min(start + self.work_batch_size, len(x))
                yield (
                    self.build_features(x[start:stop], months[start:stop]),
                    self.encode_target(y[start:stop], months[start:stop]),
                )

    # ---------------- regression and Q ----------------
    def _fit_regression(self, blocks: Sequence[LIMTrainingBlock]) -> None:
        scaler = StandardScaler()
        for features, _ in self._iter_xy(blocks):
            scaler.partial_fit(features)
        scaler.scale_ = np.where(scaler.scale_ > 0, scaler.scale_, 1.0)
        self.feature_scaler = scaler

        target_sum = np.zeros(self.n_temperature_modes, dtype=np.float64)
        count = 0
        for _, targets in self._iter_xy(blocks):
            target_sum += np.sum(targets, axis=0)
            count += len(targets)
        if count < 2:
            raise RuntimeError("too few training samples")
        self.intercept = target_sum / count

        xtx = np.zeros((self.feature_count, self.feature_count), dtype=np.float64)
        xty = np.zeros(
            (self.feature_count, self.n_temperature_modes), dtype=np.float64
        )
        for features, targets in self._iter_xy(blocks):
            xs = self.feature_scaler.transform(features)
            yc = targets - self.intercept[None, :]
            xtx += xs.T @ xs
            xty += xs.T @ yc

        regularized = xtx.copy()
        regularized.flat[:: self.feature_count + 1] += self.ridge_alpha
        try:
            self.coefficients = np.linalg.solve(regularized, xty)
        except np.linalg.LinAlgError:
            self.coefficients = np.linalg.pinv(regularized) @ xty
        self.training_sample_count = count

    def _fit_noise(self, blocks: Sequence[LIMTrainingBlock]) -> None:
        residual_sum = np.zeros(self.n_temperature_modes, dtype=np.float64)
        residual_outer = np.zeros(
            (self.n_temperature_modes, self.n_temperature_modes),
            dtype=np.float64,
        )
        count = 0
        for features, targets in self._iter_xy(blocks):
            xs = self.feature_scaler.transform(features)
            pred = xs @ self.coefficients + self.intercept[None, :]
            residual = targets - pred
            residual_sum += np.sum(residual, axis=0)
            residual_outer += residual.T @ residual
            count += len(residual)

        mean = residual_sum / count
        covariance = (
            residual_outer - count * np.outer(mean, mean)
        ) / (count - 1)
        covariance = 0.5 * (covariance + covariance.T)
        diagonal = np.diag(np.diag(covariance))
        covariance = (
            (1 - self.noise_shrinkage) * covariance
            + self.noise_shrinkage * diagonal
        )
        values, vectors = np.linalg.eigh(covariance)
        floor = max(float(np.max(values)), 1.0) * 1e-10
        values = np.clip(values, floor, None)
        self.noise_covariance = vectors @ np.diag(values) @ vectors.T
        self.noise_transform = vectors @ np.diag(np.sqrt(values))

    # ---------------- public interface ----------------
    def fit(
        self, training_blocks: Sequence[LIMTrainingBlock]
    ) -> "ForcingConditionedLag8LIM":
        blocks = list(training_blocks)
        if not blocks:
            raise ValueError("no training blocks")
        self._validate_block(blocks[0])
        self.training_block_names = [block.name for block in blocks]

        print("Computing strict training monthly climatology...")
        self._fit_monthly_climatology(blocks)
        self._fit_pcas(blocks)
        print("Fitting standardized lag-8 ridge operator...")
        self._fit_regression(blocks)
        print("Estimating residual noise covariance Q...")
        self._fit_noise(blocks)
        self.is_fitted = True
        print(self.summary())
        return self

    def predict_scores(
        self,
        inputs: Array,
        target_months: Array,
        stochastic: bool = False,
        random_state: Optional[int] = None,
    ) -> Array:
        self._require_fitted()
        features = self.build_features(inputs, target_months)
        xs = self.feature_scaler.transform(features)
        scores = xs @ self.coefficients + self.intercept[None, :]
        if stochastic:
            rng = np.random.default_rng(
                self.random_state if random_state is None else random_state
            )
            noise = rng.standard_normal(scores.shape) @ self.noise_transform.T
            scores = scores + noise
        return scores

    def predict(self, inputs: Array, target_months: Array) -> Array:
        scores = self.predict_scores(inputs, target_months)
        return self.decode_scores(scores, target_months).astype(np.float32)

    def predict_ensemble(
        self,
        inputs: Array,
        target_months: Array,
        ensemble_size: int = 100,
        random_state: Optional[int] = None,
    ) -> Array:
        self._require_fitted()
        if ensemble_size < 1:
            raise ValueError("ensemble_size must be positive")
        mean_scores = self.predict_scores(inputs, target_months)
        rng = np.random.default_rng(
            self.random_state if random_state is None else random_state
        )
        noise = rng.standard_normal(
            (ensemble_size, len(inputs), self.n_temperature_modes)
        ) @ self.noise_transform.T
        all_scores = mean_scores[None, :, :] + noise
        return np.stack(
            [
                self.decode_scores(all_scores[m], target_months)
                for m in range(ensemble_size)
            ],
            axis=0,
        ).astype(np.float32)

    def rollout(
        self,
        test_inputs: Array,
        target_months: Array,
        start_indices: Array,
        max_lead_months: int,
        ensemble_size: int = 0,
        random_state: Optional[int] = None,
    ) -> Dict[str, Array]:
        """FCM-matched rollout with autoregressive temperature and true forcing."""
        self._require_fitted()
        test_inputs = np.asarray(test_inputs)
        target_months = np.asarray(target_months, dtype=np.int64)
        start_indices = np.asarray(start_indices, dtype=np.int64)
        if np.any(start_indices + max_lead_months > len(test_inputs)):
            raise ValueError("rollout exceeds test array")

        det_windows = np.array(
            test_inputs[start_indices, 0], dtype=np.float32, copy=True
        )
        det_outputs = []
        index_outputs = []

        rng = np.random.default_rng(
            self.random_state if random_state is None else random_state
        )
        ens_windows = None
        ens_outputs = []
        if ensemble_size > 0:
            ens_windows = np.repeat(det_windows[None, ...], ensemble_size, axis=0)

        for lead in range(1, max_lead_months + 1):
            indices = start_indices + lead - 1
            months = target_months[indices]
            current = np.array(test_inputs[indices], dtype=np.float32, copy=True)
            current[:, 0] = det_windows
            prediction = self.predict(current, months)
            det_outputs.append(prediction)
            index_outputs.append(indices)
            det_windows = np.concatenate(
                [det_windows[:, 1:], prediction[:, None]], axis=1
            ).astype(np.float32, copy=False)

            if ensemble_size > 0:
                member_outputs = []
                for member in range(ensemble_size):
                    member_input = np.array(
                        test_inputs[indices], dtype=np.float32, copy=True
                    )
                    member_input[:, 0] = ens_windows[member]
                    scores = self.predict_scores(member_input, months)
                    scores += (
                        rng.standard_normal(scores.shape) @ self.noise_transform.T
                    )
                    member_prediction = self.decode_scores(
                        scores, months
                    ).astype(np.float32)
                    member_outputs.append(member_prediction)
                    ens_windows[member] = np.concatenate(
                        [
                            ens_windows[member, :, 1:],
                            member_prediction[:, None],
                        ],
                        axis=1,
                    )
                ens_outputs.append(np.stack(member_outputs, axis=0))

        result = {
            "deterministic": np.stack(det_outputs, axis=0),
            "sample_indices": np.stack(index_outputs, axis=0),
        }
        if ensemble_size > 0:
            result["ensemble"] = np.stack(ens_outputs, axis=1)
        return result

    def companion_spectral_radius(self) -> float:
        """Temperature-only lag companion spectral radius."""
        self._require_fitted()
        k = self.n_temperature_modes
        per_month = self.features_per_month
        blocks = []
        for lag in range(8):
            start = lag * per_month
            stop = start + k
            block = self.coefficients[start:stop] / self.feature_scaler.scale_[
                start:stop, None
            ]
            blocks.append(block.T)
        companion = np.zeros((8 * k, 8 * k), dtype=np.float64)
        companion[: 7 * k, k:] = np.eye(7 * k)
        companion[7 * k :, :] = np.concatenate(blocks, axis=1)
        return float(np.max(np.abs(np.linalg.eigvals(companion))))

    def summary(self) -> Dict[str, object]:
        result: Dict[str, object] = {
            "model": "ForcingConditionedLag8LIM",
            "is_fitted": self.is_fitted,
            "temperature_modes": self.n_temperature_modes,
            "co2_modes": self.n_co2_modes,
            "aod_modes": self.n_aod_modes,
            "ridge_alpha": self.ridge_alpha,
            "noise_shrinkage": self.noise_shrinkage,
            "lag_months": 8,
            "feature_count": self.feature_count,
            "training_sample_count": self.training_sample_count,
            "training_blocks": list(self.training_block_names),
            "discarded_pca_rows": dict(self.discarded_pca_rows),
            "grid_shape": None if self.height is None else (self.height, self.width),
        }
        if self.temperature_pca is not None:
            result["temperature_explained_variance"] = float(
                np.sum(self.temperature_pca.explained_variance_ratio_)
            )
        if self.co2_pca is not None:
            result["co2_explained_variance"] = float(
                np.sum(self.co2_pca.explained_variance_ratio_)
            )
        if self.aod_pca is not None:
            result["aod_explained_variance"] = float(
                np.sum(self.aod_pca.explained_variance_ratio_)
            )
        if self.is_fitted:
            result["companion_spectral_radius"] = self.companion_spectral_radius()
        return result

    def save(self, path: str | Path) -> None:
        self._require_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            pickle.dump(self, file, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> "ForcingConditionedLag8LIM":
        with Path(path).open("rb") as file:
            model = pickle.load(file)
        if not isinstance(model, cls):
            raise TypeError(f"saved object is {type(model)}, not {cls.__name__}")
        model._require_fitted()
        return model


if __name__ == "__main__":
    print(
        "ForcingConditionedLag8LIM model module. "
        "Use a separate FCM-matched training/validation script."
    )
