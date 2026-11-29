"""Leak-free feature definitions and deterministic feature engineering."""
import numpy as np

NUMERIC = [
    'age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures',
    'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health',
    'absences', 'G1', 'G2',
    'Previous_Failure_Flag', 'Parent_Edu_Avg', 'Support_Count',
    'Internet_Flag', 'Grade_Trajectory', 'Total_Alcohol',
]

CATEGORICAL = [
    'school', 'sex', 'address', 'famsize', 'Pstatus', 'Mjob', 'Fjob',
    'reason', 'guardian', 'schoolsup', 'famsup', 'paid', 'activities',
    'nursery', 'higher', 'internet', 'romantic',
    'Age_Group', 'Absence_Level',
]

FEATURES = NUMERIC + CATEGORICAL
TARGET = 'at_risk'
LEAKAGE_COLUMNS = ['G3', 'Pass_Fail', 'Pass_Flag', 'Risk_Tier', 'at_risk']


def _age_group(age):
    if age <= 16:
        return '15-16'
    if age <= 18:
        return '17-18'
    return '19+'


def _absence_level(absences):
    if absences <= 0:
        return 'No Absences'
    if absences <= 4:
        return 'Low'
    if absences <= 12:
        return 'Moderate'
    return 'High'


def add_features(frame, config=None):
    """Ensure all engineered features exist without leaking target columns."""
    df = frame.copy()
    if 'Previous_Failure_Flag' not in df.columns:
        df['Previous_Failure_Flag'] = (df['failures'] > 0).astype(int)
    if 'Parent_Edu_Avg' not in df.columns:
        df['Parent_Edu_Avg'] = (df['Medu'] + df['Fedu']) / 2.0
    if 'Support_Count' not in df.columns:
        df['Support_Count'] = (
            (df['schoolsup'].astype(str).str.lower() == 'yes').astype(int)
            + (df['famsup'].astype(str).str.lower() == 'yes').astype(int)
        )
    if 'Internet_Flag' not in df.columns:
        df['Internet_Flag'] = (df['internet'].astype(str).str.lower() == 'yes').astype(int)
    if 'Grade_Trajectory' not in df.columns:
        df['Grade_Trajectory'] = df['G2'] - df['G1']
    if 'Total_Alcohol' not in df.columns:
        df['Total_Alcohol'] = df['Dalc'] + df['Walc']
    if 'Age_Group' not in df.columns:
        df['Age_Group'] = df['age'].apply(_age_group)
    if 'Absence_Level' not in df.columns:
        df['Absence_Level'] = np.where(
            df['absences'] <= 0,
            'No Absences',
            np.where(
                df['absences'] <= 4,
                'Low',
                np.where(df['absences'] <= 12, 'Moderate', 'High'),
            ),
        )
    return df
