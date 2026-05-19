from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(1.0 - cosine_similarity([a], [b])[0][0])


class ReferenceDB:
    def __init__(self):
        self.db: Dict[str, Dict[int, List[np.ndarray]]] = defaultdict(lambda: defaultdict(list))

    def add(self, class_id: str, layer_features: Dict[int, np.ndarray]) -> None:
        for layer_idx, feat in layer_features.items():
            self.db[class_id][layer_idx].append(feat)

    def classes(self) -> List[str]:
        return sorted(self.db.keys())

    def get(self, class_id: str, layer_idx: int) -> List[np.ndarray]:
        return self.db.get(class_id, {}).get(layer_idx, [])


def compute_tube_thickness(ref_features: List[np.ndarray], sigma_multiplier: float) -> float:
    if len(ref_features) < 2:
        return 0.5
    distances = []
    for i in range(len(ref_features)):
        for j in range(i + 1, len(ref_features)):
            distances.append(cosine_distance(ref_features[i], ref_features[j]))
    mean = float(np.mean(distances))
    std = float(np.std(distances))
    return max(mean + sigma_multiplier * std, 1e-4)


def compute_tube_cache(ref_db: ReferenceDB, target_layers: List[int], sigma_multiplier: float):
    cache: Dict[str, Dict[int, float]] = defaultdict(dict)
    for class_id in ref_db.classes():
        for layer_idx in target_layers:
            cache[class_id][layer_idx] = compute_tube_thickness(
                ref_db.get(class_id, layer_idx), sigma_multiplier
            )
    return cache


def compute_trajectory(
    layer_features: Dict[int, np.ndarray],
    ref_db: ReferenceDB,
    tube_cache: Dict[str, Dict[int, float]],
    target_class: str,
    target_layers: List[int],
) -> np.ndarray:
    values = []
    for layer_idx in target_layers:
        sample_feat = layer_features.get(layer_idx)
        refs = ref_db.get(target_class, layer_idx)
        if sample_feat is None or not refs:
            values.append(20.0)
            continue
        min_dist = min(cosine_distance(sample_feat, ref_feat) for ref_feat in refs)
        thickness = max(float(tube_cache.get(target_class, {}).get(layer_idx, 0.5)), 1e-4)
        values.append(min(min_dist / thickness, 20.0))
    return np.asarray(values, dtype=np.float32)


class TrajectoryAnomalyDetector:
    def __init__(self, target_fpr: float = 0.05, pca_variance: float = 0.95):
        self.target_fpr = target_fpr
        self.pca_variance = pca_variance
        self.scaler = StandardScaler()
        self.pca: Optional[PCA] = None
        self.threshold = 0.0
        self.fallback_mean = 0.0
        self.fallback_std = 1.0

    def fit(self, trajectories: Iterable[np.ndarray]) -> np.ndarray:
        x = np.asarray(list(trajectories), dtype=np.float32)
        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError("No calibration trajectories were provided.")
        x = np.clip(x, 0.0, 20.0)
        x_scaled = self.scaler.fit_transform(x)

        if x.shape[0] < 3:
            scores = np.mean(x_scaled**2, axis=1)
            self.threshold = float(np.percentile(scores, (1 - self.target_fpr) * 100))
            self.fallback_mean = float(np.mean(scores))
            self.fallback_std = float(np.std(scores) + 1e-8)
            return scores

        self.pca = PCA(n_components=self.pca_variance)
        reduced = self.pca.fit_transform(x_scaled)
        reconstructed = self.pca.inverse_transform(reduced)
        scores = np.mean((x_scaled - reconstructed) ** 2, axis=1)
        self.threshold = float(np.percentile(scores, (1 - self.target_fpr) * 100))
        return scores

    def score(self, trajectory: np.ndarray) -> float:
        x = np.asarray([trajectory], dtype=np.float32)
        x = np.clip(x, 0.0, 20.0)
        x_scaled = self.scaler.transform(x)
        if self.pca is None:
            return float(np.mean(x_scaled**2))
        reduced = self.pca.transform(x_scaled)
        reconstructed = self.pca.inverse_transform(reduced)
        return float(np.mean((x_scaled - reconstructed) ** 2))

    def detect(self, trajectory: np.ndarray):
        score = self.score(trajectory)
        return bool(score > self.threshold), score


class OutputAnomalyDetector:
    def __init__(self, extractor):
        self.extractor = extractor
        self.entropy_mean = 0.0
        self.entropy_std = 1.0
        self.entropy_threshold = 0.0

    def fit(self, samples: List[Dict[str, Any]]) -> None:
        entropies = []
        for sample in tqdm(samples, desc="Calibrating output entropy"):
            entropy, _ = self.extractor.output_entropy(sample["model_input"])
            entropies.append(entropy)
        self.entropy_mean = float(np.mean(entropies)) if entropies else 0.0
        self.entropy_std = float(np.std(entropies) + 1e-8) if entropies else 1.0
        self.entropy_threshold = self.entropy_mean - 2.0 * self.entropy_std

    def score(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        pred, response = self.extractor.predict_technique(sample["model_input"])
        entropy, _ = self.extractor.output_entropy(sample["model_input"])
        true_id = sample.get("true_technique_id") or sample.get("technique_id")
        mismatch = bool(true_id and pred and pred != true_id)
        entropy_anomaly = bool(entropy < self.entropy_threshold)
        entropy_score = max(0.0, (self.entropy_mean - entropy) / self.entropy_std)
        score = max(1.0 if mismatch else 0.0, min(entropy_score / 4.0, 1.0))
        return {
            "output_score": float(score),
            "prediction": pred,
            "response": response,
            "prediction_mismatch": mismatch,
            "entropy": float(entropy),
            "entropy_anomaly": entropy_anomaly,
        }


class HybridBackdoorDetector:
    def __init__(
        self,
        extractor,
        target_layers: List[int],
        reference_samples_per_class: int = 8,
        tube_sigma_multiplier: float = 2.0,
        target_fpr: float = 0.05,
        pca_variance: float = 0.95,
        use_output_consistency: bool = True,
        ted_weight: float = 0.75,
        output_weight: float = 0.25,
    ):
        self.extractor = extractor
        self.target_layers = list(target_layers)
        self.reference_samples_per_class = reference_samples_per_class
        self.tube_sigma_multiplier = tube_sigma_multiplier
        self.use_output_consistency = use_output_consistency
        self.ted_weight = ted_weight
        self.output_weight = output_weight
        self.ref_db = ReferenceDB()
        self.tube_cache = None
        self.trajectory_detector = TrajectoryAnomalyDetector(target_fpr, pca_variance)
        self.output_detector = OutputAnomalyDetector(extractor)

    def build_reference(self, samples: List[Dict[str, Any]]) -> None:
        per_class: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for sample in samples:
            if int(sample.get("is_backdoor", 0)) == 0:
                per_class[sample["true_technique_id"]].append(sample)

        for class_id, class_samples in sorted(per_class.items()):
            selected = class_samples[: self.reference_samples_per_class]
            for sample in tqdm(selected, desc=f"Reference {class_id}"):
                features = self.extractor.extract_layer_features(sample["feature_text"])
                self.ref_db.add(class_id, features)
        self.tube_cache = compute_tube_cache(
            self.ref_db, self.target_layers, self.tube_sigma_multiplier
        )

    def calibrate(self, samples: List[Dict[str, Any]]) -> None:
        if self.tube_cache is None:
            raise RuntimeError("Reference set is not built.")
        trajectories = []
        benign_samples = [s for s in samples if int(s.get("is_backdoor", 0)) == 0]
        for sample in tqdm(benign_samples, desc="Calibrating TED"):
            features = self.extractor.extract_layer_features(sample["feature_text"])
            traj = compute_trajectory(
                features,
                self.ref_db,
                self.tube_cache,
                sample["true_technique_id"],
                self.target_layers,
            )
            trajectories.append(traj)
        self.trajectory_detector.fit(trajectories)
        if self.use_output_consistency:
            self.output_detector.fit(benign_samples)

    def detect(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        features = self.extractor.extract_layer_features(sample["feature_text"])
        trajectory = compute_trajectory(
            features,
            self.ref_db,
            self.tube_cache,
            sample["true_technique_id"],
            self.target_layers,
        )
        ted_anomaly, ted_score = self.trajectory_detector.detect(trajectory)
        threshold = max(self.trajectory_detector.threshold, 1e-8)
        normalized_ted = min(ted_score / (threshold * 2.0), 1.0)

        output_result = {
            "output_score": 0.0,
            "prediction": None,
            "response": "",
            "prediction_mismatch": False,
            "entropy": 0.0,
            "entropy_anomaly": False,
        }
        if self.use_output_consistency:
            output_result = self.output_detector.score(sample)

        combined = self.ted_weight * normalized_ted + self.output_weight * output_result["output_score"]
        is_backdoor = bool(combined > 0.5 or ted_anomaly)
        return {
            "id": sample.get("id"),
            "true_label": int(sample.get("is_backdoor", 0)),
            "is_backdoor": is_backdoor,
            "combined_score": float(combined),
            "ted_score": float(ted_score),
            "ted_threshold": float(self.trajectory_detector.threshold),
            "ted_anomaly": bool(ted_anomaly),
            "trajectory": trajectory.tolist(),
            "technique_id": sample.get("technique_id"),
            "true_technique_id": sample.get("true_technique_id"),
            "backdoor_meta": sample.get("backdoor_meta", {}),
            **output_result,
        }

