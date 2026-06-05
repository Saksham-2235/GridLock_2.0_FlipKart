import os
import pandas as pd


def test_submission_format():
    """Validates the final submission file against competition schema requirements.

    This sanity check ensures the file structure, dimensions, column names, and
    data integrity match the platform's strict grading pipeline to prevent
    costly submission errors.
    """
    submission_path = "submission.csv"

    # Rule 1: File Existence
    # Verify if the pipeline actually exported the file to the expected root directory
    assert os.path.exists(submission_path), (
        f"Oops! I couldn't find '{submission_path}' in the root directory. "
        "Double-check that your inference pipeline finished running and successfully saved the file."
    )

    # Load the submission file for structural validation
    sub_df = pd.read_csv(submission_path)

    # Rule 2: Shape & Dimensions
    # The platform expects an exact row/column count. Deviations means that rows were dropped or duplicated.
    expected_shape = (41778, 2)
    assert sub_df.shape == expected_shape, (
        f"The file size is not quite right. We need exactly {expected_shape} (rows, columns), "
        f"but found {sub_df.shape} instead. Did some rows get dropped or duplicated during a join?"
    )

    # Rule 3: Column Header Schema
    # Headers are case-sensitive and must perfectly match the competition standard for the evaluator to parse them.
    assert "Index" in sub_df.columns, (
        "It looks like the 'Index' column is missing. "
        f"Right now, the file only has these columns: {list(sub_df.columns)}. Let us make sure it is named correctly!"
    )

    assert "demand" in sub_df.columns, (
        "The target 'demand' column is missing. "
        f"Right now, the file only has these columns: {list(sub_df.columns)}. Note that capitalization matters!"
    )

    # Rule 4: Data Integrity (Null Checks)
    # The evaluation metric will throw a failure or default to 0 score if NaN values are submitted.
    null_count = sub_df["demand"].isnull().sum()
    assert null_count == 0, (
        f"I found {null_count} missing (NaN) value(s) in the 'demand' column. "
        "The platform will reject this, so try patching them with a baseline strategy (like the historical median) first."
    )

    print(
        "Success! 'submission.csv' passed all checks and is officially ready to upload. Good luck!"
    )