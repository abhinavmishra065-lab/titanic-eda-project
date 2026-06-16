import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------------
# Create Output Folder
# -----------------------------------
os.makedirs("output", exist_ok=True)

# -----------------------------------
# Load Titanic Dataset
# -----------------------------------
print("\nLoading Titanic Dataset...")

df = sns.load_dataset("titanic")

# -----------------------------------
# Basic Information
# -----------------------------------
print("\nFIRST 5 ROWS")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nDATA TYPES")
print(df.dtypes)

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# -----------------------------------
# Descriptive Statistics
# -----------------------------------
print("\nNUMERICAL STATISTICS")
print(df.describe())

print("\nCATEGORICAL STATISTICS")
print(df.describe(include='object'))

# -----------------------------------
# Survival Count
# -----------------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='survived', data=df)
plt.title('Survival Count')
plt.xlabel('Survived (0 = No, 1 = Yes)')
plt.ylabel('Count')
plt.savefig("output/survival_count.png")
plt.show()

# -----------------------------------
# Gender Distribution
# -----------------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='sex', data=df)
plt.title('Gender Distribution')
plt.savefig("output/gender_distribution.png")
plt.show()

# -----------------------------------
# Passenger Class Distribution
# -----------------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='class', data=df)
plt.title('Passenger Class Distribution')
plt.savefig("output/passenger_class.png")
plt.show()

# -----------------------------------
# Age Distribution
# -----------------------------------
plt.figure(figsize=(8,5))
sns.histplot(df['age'].dropna(), bins=30, kde=True)
plt.title('Age Distribution')
plt.xlabel('Age')
plt.savefig("output/age_distribution.png")
plt.show()

# -----------------------------------
# Fare Distribution
# -----------------------------------
plt.figure(figsize=(8,5))
sns.histplot(df['fare'], bins=30, kde=True)
plt.title('Fare Distribution')
plt.xlabel('Fare')
plt.savefig("output/fare_distribution.png")
plt.show()

# -----------------------------------
# Age Boxplot
# -----------------------------------
plt.figure(figsize=(8,4))
sns.boxplot(x=df['age'])
plt.title('Age Boxplot')
plt.savefig("output/age_boxplot.png")
plt.show()

# -----------------------------------
# Fare Boxplot
# -----------------------------------
plt.figure(figsize=(8,4))
sns.boxplot(x=df['fare'])
plt.title('Fare Boxplot')
plt.savefig("output/fare_boxplot.png")
plt.show()

# -----------------------------------
# Survival by Gender
# -----------------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='sex', hue='survived', data=df)
plt.title('Survival by Gender')
plt.savefig("output/survival_by_gender.png")
plt.show()

# -----------------------------------
# Survival by Passenger Class
# -----------------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='class', hue='survived', data=df)
plt.title('Survival by Passenger Class')
plt.savefig("output/survival_by_class.png")
plt.show()

# -----------------------------------
# Age vs Fare Scatter Plot
# -----------------------------------
plt.figure(figsize=(8,5))
sns.scatterplot(
    x='age',
    y='fare',
    hue='survived',
    data=df
)
plt.title('Age vs Fare')
plt.savefig("output/age_vs_fare.png")
plt.show()

# -----------------------------------
# Correlation Matrix
# -----------------------------------
numeric_df = df.select_dtypes(include=np.number)

corr = numeric_df.corr()

print("\nCORRELATION MATRIX")
print(corr)

plt.figure(figsize=(10,8))
sns.heatmap(
    corr,
    annot=True,
    cmap='coolwarm',
    linewidths=0.5
)
plt.title('Correlation Heatmap')
plt.savefig("output/correlation_heatmap.png")
plt.show()

# -----------------------------------
# Pair Plot
# -----------------------------------
pairplot_data = numeric_df[
    ['survived', 'age', 'fare', 'sibsp', 'parch', 'pclass']
].dropna()

sns.pairplot(
    pairplot_data,
    hue='survived'
)

plt.savefig("output/pairplot.png")
plt.show()

# -----------------------------------
# Key Insights
# -----------------------------------
print("\n========== KEY INSIGHTS ==========")

print("\nSurvival Rate by Gender:")
print(
    df.groupby('sex')['survived']
      .mean()
      .mul(100)
      .round(2)
)

print("\nSurvival Rate by Passenger Class:")
print(
    df.groupby('class')['survived']
      .mean()
      .mul(100)
      .round(2)
)

print("\nAverage Age:")
print(round(df['age'].mean(), 2))

print("\nAverage Fare:")
print(round(df['fare'].mean(), 2))

print("\nCorrelation with Survival:")
print(
    corr['survived']
    .sort_values(ascending=False)
)

print("\nEDA COMPLETED SUCCESSFULLY!")
print("\nGraphs saved inside the 'output' folder.")