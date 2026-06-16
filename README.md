# Titanic Exploratory Data Analysis (EDA)

## Project Overview
This project performs Exploratory Data Analysis (EDA) on the Titanic dataset using Python and Seaborn's built-in dataset.

The objective is to uncover patterns, identify correlations, and derive meaningful insights using statistical summaries and visualizations.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn

## Features
- Dataset exploration
- Missing value analysis
- Descriptive statistics
- Distribution analysis
- Outlier detection
- Correlation analysis
- Survival analysis
- Visualization generation

## Visualizations
The project generates and saves the following plots:
- Survival Count
- Gender Distribution
- Passenger Class Distribution
- Age Distribution
- Fare Distribution
- Boxplots
- Survival by Gender
- Survival by Passenger Class
- Age vs Fare Scatter Plot
- Correlation Heatmap
- Pair Plot

## Key Insights
- Female passengers had a higher survival rate.
- First-class passengers were more likely to survive.
- Most passengers were adults between 20–40 years old.
- Fare and passenger class influenced survival outcomes.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python eda_titanic.py
```

Generated graphs will be saved in the `output` folder.

## Dataset
Titanic dataset provided by Seaborn.

```python
sns.load_dataset("titanic")
```