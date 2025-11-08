# src/ml/recommendation_engine.py
"""
Simple recommendation engine that converts risk + vitals + blockage_info
into human-readable treatment suggestions for demo/prototype use.
"""

def recommend(patient_profile: dict, final_risk: int, blockage_info: dict):
    """
    patient_profile: dict with keys age, heart_rate, bp_sys, spo2, cholesterol, meds(optional)
    final_risk: integer risk label (0 low,1 medium,2 high)
    blockage_info: dict returned from blockage predictor (region, risk_score, description)
    """
    suggestions = []
    # Highest-priority immediate actions
    if patient_profile.get("spo2", 100) < 92:
        suggestions.append("Administer oxygen and repeat SpO₂ measurement. Consider urgent assessment.")
    if patient_profile.get("bp_sys", 0) > 160:
        suggestions.append("Elevated systolic BP — consider antihypertensive review and urgent monitoring.")
    if patient_profile.get("heart_rate", 0) > 120:
        suggestions.append("Tachycardia detected — evaluate for arrhythmia and consider beta-blocker if appropriate.")

    # Risk-based suggestions
    if final_risk == 2:
        suggestions.append("High predicted cardiac risk — schedule immediate cardiology consult and consider angiography.")
    elif final_risk == 1:
        suggestions.append("Moderate risk — increase monitoring frequency and run confirmatory ECG and labs.")

    # Blockage specific
    if blockage_info and blockage_info.get("blockage_label", 0) > 0:
        region = blockage_info.get("region", "Unknown")
        suggestions.append(f"Possible coronary blockage in {region}. Recommend diagnostic imaging (angiography/CTCA).")

    # Preventive and chronic suggestions
    chol = patient_profile.get("cholesterol", None)
    if chol and chol > 240:
        suggestions.append("High cholesterol — lipid-lowering therapy review (statin) and dietary counseling.")

    # Default low-risk suggestion
    if not suggestions:
        suggestions.append("No immediate interventions required. Continue routine monitoring and lifestyle advice.")

    return suggestions
