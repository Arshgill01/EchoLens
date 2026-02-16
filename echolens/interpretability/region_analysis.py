"""
EchoLens — Anatomical Region Analysis
=======================================
Divides echocardiogram frames into anatomical quadrants and interprets
Grad-CAM activation patterns to generate natural language explanations.

Uses a simplified 4-region model approximating the AHA 17-segment system:
    - Septal-Basal    (top-left)
    - Lateral-Basal   (top-right)
    - Septal-Apical   (bottom-left)
    - Lateral-Apical   (bottom-right)
"""

import numpy as np
from typing import Dict, List, Tuple


# Anatomical region definitions
REGIONS = {
    "Septal-Basal": {"row": (0.0, 0.5), "col": (0.0, 0.5)},
    "Lateral-Basal": {"row": (0.0, 0.5), "col": (0.5, 1.0)},
    "Septal-Apical": {"row": (0.5, 1.0), "col": (0.0, 0.5)},
    "Lateral-Apical": {"row": (0.5, 1.0), "col": (0.5, 1.0)},
}

# Clinical interpretation templates
TEMPLATES = {
    "high_activation": (
        "Significant activation detected in the {region} region, "
        "indicating this area is a primary contributor to the EF prediction."
    ),
    "reduced_motion": (
        "The model identified reduced contractile motion in the {region} wall, "
        "suggesting possible hypokinesis in this segment."
    ),
    "normal_function": (
        "The {region} region shows normal activation patterns, "
        "consistent with adequate wall motion."
    ),
    "global_dysfunction": (
        "Diffuse activation across all segments suggests global ventricular dysfunction, "
        "consistent with dilated cardiomyopathy."
    ),
    "focal_dysfunction": (
        "Focal activation concentrated in the {region} region may indicate "
        "regional wall motion abnormality, warranting further clinical evaluation."
    ),
}


def analyze_regions(
    cam: np.ndarray,
    activation_threshold: float = 0.4,
) -> Dict[str, Dict]:
    """
    Analyze Grad-CAM heatmap by anatomical regions.

    Args:
        cam: Grad-CAM array (T, H, W) with values in [0, 1]
        activation_threshold: Threshold above which activation is "significant"

    Returns:
        Dict mapping region names to their analysis:
            - mean_intensity: Average CAM value in this region
            - max_intensity: Peak CAM value
            - is_significant: Whether mean exceeds threshold
            - temporal_variance: How much activation changes over time
    """
    # Average CAM across time for spatial analysis
    cam_avg = cam.mean(axis=0)  # (H, W)
    h, w = cam_avg.shape

    results = {}
    for region_name, bounds in REGIONS.items():
        r_start = int(bounds["row"][0] * h)
        r_end = int(bounds["row"][1] * h)
        c_start = int(bounds["col"][0] * w)
        c_end = int(bounds["col"][1] * w)

        region_cam = cam_avg[r_start:r_end, c_start:c_end]
        region_temporal = cam[:, r_start:r_end, c_start:c_end]

        results[region_name] = {
            "mean_intensity": float(region_cam.mean()),
            "max_intensity": float(region_cam.max()),
            "is_significant": bool(region_cam.mean() > activation_threshold),
            "temporal_variance": float(region_temporal.mean(axis=(1, 2)).var()),
        }

    return results


def generate_explanation(
    region_analysis: Dict[str, Dict],
    ef_value: float,
    ef_threshold: float = 50.0,
) -> str:
    """
    Generate a natural language clinical interpretation.

    Args:
        region_analysis: Output of analyze_regions()
        ef_value: Predicted ejection fraction
        ef_threshold: EF cutoff for normal vs abnormal

    Returns:
        Multi-sentence clinical interpretation string
    """
    explanations = []

    # Count significant regions
    significant_regions = [
        name for name, data in region_analysis.items()
        if data["is_significant"]
    ]

    # Sort regions by intensity for ranking
    ranked = sorted(
        region_analysis.items(),
        key=lambda x: x[1]["mean_intensity"],
        reverse=True,
    )

    # --- Generate interpretation based on EF and activation pattern ---

    if ef_value >= ef_threshold:
        # Normal EF
        explanations.append(
            f"Ejection Fraction of {ef_value:.1f}% falls within the normal range "
            f"(≥{ef_threshold:.0f}%), indicating preserved systolic function."
        )
        if significant_regions:
            top_region = ranked[0][0]
            explanations.append(
                TEMPLATES["normal_function"].format(region=top_region)
            )
    else:
        # Reduced EF
        if ef_value < 30:
            severity = "severely reduced"
        elif ef_value < 40:
            severity = "moderately reduced"
        else:
            severity = "mildly reduced"

        explanations.append(
            f"Ejection Fraction of {ef_value:.1f}% indicates {severity} "
            f"systolic function (threshold: {ef_threshold:.0f}%)."
        )

        # Check for global vs focal dysfunction
        if len(significant_regions) >= 3:
            explanations.append(TEMPLATES["global_dysfunction"])
        elif len(significant_regions) >= 1:
            top_region = ranked[0][0]
            explanations.append(
                TEMPLATES["focal_dysfunction"].format(region=top_region)
            )
            # Add specific motion findings
            explanations.append(
                TEMPLATES["reduced_motion"].format(region=top_region)
            )

    # Add temporal dynamics insight
    max_temporal_var = max(
        region_analysis.items(),
        key=lambda x: x[1]["temporal_variance"],
    )
    if max_temporal_var[1]["temporal_variance"] > 0.01:
        explanations.append(
            f"Notable temporal variation in the {max_temporal_var[0]} region "
            f"suggests dynamic changes in wall motion across the cardiac cycle."
        )

    return " ".join(explanations)


def get_region_chart_data(
    region_analysis: Dict[str, Dict],
) -> Tuple[List[str], List[float]]:
    """
    Format region analysis for bar chart visualization.

    Returns:
        (region_names, intensities) — for plotting
    """
    names = list(region_analysis.keys())
    intensities = [region_analysis[n]["mean_intensity"] for n in names]
    return names, intensities
