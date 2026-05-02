from dataclasses import dataclass, field


@dataclass
class ScoreBreakdown:
    """Individual and aggregated quality scores for a photo."""
    sharpness: float = 0.0
    composition: float = 0.0
    brisque: float = 0.0
    exposure: float = 0.0
    final_score: float = 0.0

    def to_dict(self) -> dict:
        return {
            "sharpness": round(self.sharpness, 4),
            "composition": round(self.composition, 4),
            "brisque": round(self.brisque, 4),
            "exposure": round(self.exposure, 4),
            "final_score": round(self.final_score, 4),
        }
