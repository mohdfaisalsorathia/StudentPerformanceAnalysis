"""Deterministic data cleaning and stratified train/validation/test splitting."""
import pandas as pd
from sklearn.model_selection import train_test_split


def clean_data(frame):
    """Strip whitespace from headers and string values, coerce types, and add at_risk target."""
    df = frame.copy()
    df.columns = [str(col).strip() for col in df.columns]
    for col in df.select_dtypes(include=['object', 'string']).columns:
        df[col] = df[col].astype(str).str.strip()
        df.loc[df[col].isin(['', 'nan', 'None', 'NA']), col] = pd.NA

    numeric_cols = [
        'age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures',
        'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health',
        'absences', 'G1', 'G2', 'G3', 'Pass_Flag',
        'Previous_Failure_Flag', 'Parent_Edu_Avg', 'Support_Count',
        'Internet_Flag', 'Grade_Trajectory', 'Total_Alcohol',
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.drop_duplicates().reset_index(drop=True)

    if 'Pass_Flag' in df.columns:
        df['at_risk'] = (1 - df['Pass_Flag'].astype(int)).astype(int)
    elif 'G3' in df.columns:
        df['at_risk'] = (df['G3'] < 10).astype(int)
    elif 'Pass_Fail' in df.columns:
        df['at_risk'] = (df['Pass_Fail'].str.lower() == 'fail').astype(int)

    return df


def stratified_split(frame, config):
    """Split cleaned dataset into deterministic stratified train, validation, and test sets."""
    if 'at_risk' not in frame.columns:
        raise ValueError('Target column "at_risk" is required for stratified_split.')

    seed = config['seed']
    val_frac = config['data']['val_fraction']
    test_frac = config['data']['test_fraction']
    holdout_frac = val_frac + test_frac

    train, holdout = train_test_split(
        frame,
        test_size=holdout_frac,
        stratify=frame['at_risk'],
        random_state=seed,
    )
    rel_test = test_frac / holdout_frac
    validation, test = train_test_split(
        holdout,
        test_size=rel_test,
        stratify=holdout['at_risk'],
        random_state=seed,
    )
    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )
