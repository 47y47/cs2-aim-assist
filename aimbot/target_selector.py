"""Target selection strategies."""
import math


class TargetSelector:
    STRATEGIES = ("closest", "largest", "highest_conf")

    def __init__(self, fov_radius=300, strategy="closest"):
        self.fov_radius = fov_radius
        self.strategy = strategy
        if strategy not in self.STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy}")

    def select(self, detections: list, crosshair: tuple[int, int]) -> dict | None:
        """
        Select best target from detections within FOV of crosshair.
        crosshair is (x, y) pixel coordinates in the cropped frame.
        Returns the selected detection dict or None.
        """
        # Filter by FOV
        in_fov = []
        for d in detections:
            dx = d["center"][0] - crosshair[0]
            dy = d["center"][1] - crosshair[1]
            dist = math.sqrt(dx * dx + dy * dy)
            if dist <= self.fov_radius:
                d["_distance"] = dist
                d["_area"] = (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1])
                in_fov.append(d)

        if not in_fov:
            return None

        if self.strategy == "closest":
            return min(in_fov, key=lambda d: d["_distance"])
        elif self.strategy == "largest":
            return max(in_fov, key=lambda d: d["_area"])
        elif self.strategy == "highest_conf":
            return max(in_fov, key=lambda d: d["confidence"])

        return None
