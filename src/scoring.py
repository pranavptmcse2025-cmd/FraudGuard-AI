def calculate_dynamic_risk_score(fraud_probability, anomaly_flag):
    """
    Converts the fraud probability into a FraudGuard AI risk score
    between 0 and 1000.
    """

    # Convert probability to score
    base_score = fraud_probability * 1000

    # Add anomaly detection boost
    if anomaly_flag == 1:
        base_score = min(1000, base_score + 150)

    risk_score = round(base_score)

    # FraudGuard decision tiers
    if risk_score >= 750:
        decision = "BLOCK / HIGH RISK ALERT"

    elif risk_score >= 400:
        decision = "MANUAL REVIEW / MFA REQUIRED"

    else:
        decision = "APPROVE"

    return risk_score, decision