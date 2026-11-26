
import pandas as pd
import numpy as np


def engineer_features(data):

    data = data.copy()

    data["Temperature Difference [K]"] = (
        data["Process temperature [K]"]
        - data["Air temperature [K]"]
    )

    data["Mechanical Power [W]"] = (
        data["Torque [Nm]"]
        * data["Rotational speed [rpm]"]
        * 2 * np.pi / 60
    )

    data["Wear Torque Interaction"] = (
        data["Tool wear [min]"]
        * data["Torque [Nm]"]
    )

    return data


def predict_failure(model, data):

    engineered_data = engineer_features(data)

    risk_scores = model.predict_proba(
        engineered_data
    )[:, 1]

    return risk_scores, engineered_data
