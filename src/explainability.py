import numpy as np


def explain_pca_decision(
    sample_row,
    feature_importances,
    feature_names,
    top_n=3
):
    """
    Generates human-readable explanations
    for the model prediction.
    """

    # Calculate contribution of each feature
    contributions = (
        np.abs(sample_row.values)
        * feature_importances
    )

    # Get top contributing features
    top_indices = np.argsort(
        contributions
    )[::-1][:top_n]

    reasons = []

    for index in top_indices:

        feature_name = feature_names[index]
        feature_value = sample_row[feature_name]

        reasons.append(
            f"Significant variance in {feature_name} "
            f"(standardized value: {feature_value:.2f})"
        )

    # Check transaction amount
    if "Amount" in sample_row:

        if sample_row["Amount"] > 2.0:

            reasons.append(
                "Unusually high transaction amount detected"
            )

    return reasons