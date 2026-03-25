import numpy as np
from collections import deque
from dataclasses import dataclass
from typing import Optional
import config


#  Result structure
@dataclass
class AnomalyResult:
    step: int
    similarity: float       # 0 → 1 (higher = more normal)
    anomaly_score: float    # 0 → 1 (higher = more abnormal)
    is_anomaly: bool
    spike: bool
    confidence: float
    reason: str

    # Sensor values (for display/debug)
    temperature: float = 0.0
    humidity: float = 0.0
    vibration: float = 0.0

    # Ground truth (optional)
    ground_truth: bool = False
    gt_label: Optional[str] = None


class AnomalyDetector:

    def __init__(self, engine):
        self._engine = engine
        self._step = 0
        self._history = deque(maxlen=config.BASELINE_WINDOW)

    #  Spike detection using Z-score
    def _spike_check(self, score: float):
        if len(self._history) < 10:
            return False, 0.0

        arr = np.array(self._history)
        mean = arr.mean()
        std = arr.std()

        if std < 1e-6:
            return False, 0.0

        z = (score - mean) / std

        return z > config.SPIKE_Z_SCORE, min(1.0, z / (config.SPIKE_Z_SCORE * 2))

    #  Main processing function
    def process(self, vector: np.ndarray, reading):

        self._step += 1

        # --- similarity from Qdrant ---
        similarity = self._engine.search(vector)
        anomaly_score = 1.0 - similarity

        # --- spike detection ---
        spike, spike_conf = self._spike_check(anomaly_score)
        self._history.append(anomaly_score)

        # --- extract values safely ---
        temperature = float(getattr(reading, "temperature", 0.0))
        humidity    = float(getattr(reading, "humidity", 0.0))
        vibration   = float(getattr(reading, "vibration", 0.0))

        ground_truth = getattr(reading, "ground_truth_anomaly", False)
        gt_label     = getattr(reading, "anomaly_label", None)

        # =========================
        #  WARMUP PHASE
        # =========================
        if self._step <= config.WARMUP_STEPS:
            self._engine.store(vector)

            return AnomalyResult(
                step=self._step,
                similarity=similarity,
                anomaly_score=anomaly_score,
                is_anomaly=False,
                spike=False,
                confidence=0.0,
                reason=f"WARMUP {self._step}/{config.WARMUP_STEPS}",
                temperature=temperature,
                humidity=humidity,
                vibration=vibration,
                ground_truth=ground_truth,
                gt_label=gt_label,
            )

        # =========================
        #  DETECTION LOGIC
        # =========================
        low_similarity = similarity > 0 and similarity < config.ANOMALY_THRESHOLD
        is_anomaly = low_similarity or spike

        if is_anomaly:

            # Identify dominant issue
            if temperature > 60:
                reason = f"High Temperature ({temperature:.2f})"
            elif humidity < 30:
                reason = f"Low Humidity ({humidity:.2f})"
            elif vibration > 2:
                reason = f"High Vibration ({vibration:.2f})"
            else:
                reason = f"Unusual pattern (similarity={similarity:.3f})"

            confidence = max(
                (config.ANOMALY_THRESHOLD - similarity) / config.ANOMALY_THRESHOLD if low_similarity else 0.0,
                spike_conf,
            )

        else:
            # Learn normal pattern
            self._engine.store(vector)

            reason = f"NORMAL (sim={similarity:.3f})"
            confidence = 0.0

        return AnomalyResult(
            step=self._step,
            similarity=similarity,
            anomaly_score=anomaly_score,
            is_anomaly=is_anomaly,
            spike=spike,
            confidence=round(confidence, 3),
            reason=reason,
            temperature=temperature,
            humidity=humidity,
            vibration=vibration,
            ground_truth=ground_truth,
            gt_label=gt_label,
        )
