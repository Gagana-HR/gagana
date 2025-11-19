# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("Titanic.csv")


# Summary statistics
print("\n🔹 Summary Statistics:")
print(df.describe(include='all'))

# Check for missing values
print("\n🔹 Missing Values:")
print(df.isnull().sum())

# Categorical distributions
print("\n🔹 Value Counts:")
print("Gender:\n", df["Gender"].value_counts())
print("Embarked:\n", df["Embarked"].value_counts())
print("Pclass:\n", df["Pclass"].value_counts())

# Visualizations
sns.set(style="whitegrid")

# Survival count
plt.figure(figsize=(6, 4))
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.show()

# Survival by Gender
plt.figure(figsize=(6, 4))
sns.countplot(x="Gender", hue="Survived", data=df)
plt.title("Survival by Gender")
plt.show()

# Survival by Class
plt.figure(figsize=(6, 4))
sns.countplot(x="Pclass", hue="Survived", data=df)
plt.title("Survival by Passenger Class")
plt.show()

# Age Distribution
plt.figure(figsize=(8, 4))
sns.histplot(df["Age"].dropna(), bins=30, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Feature Correlation")
plt.show()