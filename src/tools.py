from typing import Any

import pandas as pd
from smolagents import tool


@tool
def describe_dataset(data: Any) -> str:
    """
    Summarize a pandas DataFrame: shape, column names and dtypes, missing values,
    a few sample rows, and summary statistics for numeric columns.

    Args:
        data: The pandas DataFrame to describe (e.g. the `data` variable available in the environment).

    Returns:
        str: A text summary of the dataset.
    """
    if not isinstance(data, pd.DataFrame):
        return f"Expected a pandas DataFrame, got {type(data).__name__}."

    parts = [
        f"Shape: {data.shape[0]} rows x {data.shape[1]} columns",
        "Columns and dtypes:\n" + data.dtypes.to_string(),
        "Missing values per column:\n" + data.isna().sum().to_string(),
        "Sample rows:\n" + data.head(5).to_string(),
        "Numeric summary:\n" + data.describe().T.to_string(),
    ]
    return "\n\n".join(parts)

@tool
def group_mean(data: pd.DataFrame, column: str, by: str) -> str:
    """Calculates the average of a numeric column grouped by a categorical column.
    
    Args:
        data (pd.DataFrame): The DataFrame containing the data.
        column (str): The name of the numeric column to average.
        by (str): The name of the categorical column to group by.
    Returns:
        str: A string representation of the resulting grouped means.
    """
    if column not in data.columns or by not in data.columns:
        return f"Error: Column '{column}' or '{by}' not found."

    result = data.groupby(by)[column].mean().to_dict()
    return str(result)


def make_tools(df: pd.DataFrame):
    """
    Tools for a ToolCallingAgent, bound to `df`.

    A tool-calling model can only send JSON arguments, so it can't pass a DataFrame.
    These tools use `df` directly, and the model only chooses column names.
    """

    @tool
    def describe_data() -> str:
        """
        Summarize the retail dataset: shape, column names and dtypes, missing values,
        a few sample rows, and summary statistics for numeric columns.

        Returns:
            str: A text summary of the dataset.
        """
        return describe_dataset.forward(df)

    @tool
    def group_mean_by(column: str, by: str) -> str:
        """
        Average of a numeric column of the retail dataset, grouped by another column.

        Args:
            column: Numeric column to average, e.g. 'Weekly_Sales'.
            by: Column to group by, e.g. 'IsHoliday' or 'Type'.

        Returns:
            str: The mean of `column` for each value of `by`.
        """
        return group_mean.forward(df, column, by)

    return [describe_data, group_mean_by]
