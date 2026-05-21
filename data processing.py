import numpy as np
import pandas as pd

# ===============================
# LOAD DATA
# ===============================
df = pd.read_csv(r"C:\Users\Administrator\Desktop\aiml second task\student_scores.csv")

print("===== DATA LOADED =====")

# ===============================
# PART 1 — NUMPY OPERATIONS
# ===============================

print("\n===== PART 1 — NUMPY =====")

math_array = np.array(df["math_score"])

print("\nMath Score Array:")
print(math_array)

print("\nMean:", np.mean(math_array))
print("Median:", np.median(math_array))
print("Max:", np.max(math_array))
print("Min:", np.min(math_array))

# Normalization
normalized_scores = (math_array - np.min(math_array)) / (np.max(math_array) - np.min(math_array))

print("\nNormalized Scores:")
print(normalized_scores)


# ===============================
# PART 2 — PANDAS EXPLORATION
# ===============================

print("\n===== PART 2 — PANDAS =====")

print("\nFirst 5 rows:")
print(df.head())

print("\nData types:")
print(df.dtypes)

print("\nMissing values per column:")
print(df.isnull().sum())

print("\nTotal missing values:")
print(df.isnull().sum().sum())

print("\nStudents with attendance < 70:")
print(df[df["attendance"] < 70])


# ===============================
# PART 3 — DATA PREPROCESSING
# ===============================

print("\n===== PART 3 — PREPROCESSING =====")

# Convert incorrect formats safely
df["math_score"] = pd.to_numeric(df["math_score"], errors="coerce")
df["science_score"] = pd.to_numeric(df["science_score"], errors="coerce")
df["attendance"] = pd.to_numeric(df["attendance"], errors="coerce")

# Handle missing values
df["science_score"] = df["science_score"].replace(999, np.nan)
df["science_score"] = df["science_score"].fillna(df["science_score"].mean())

df["math_score"] = df["math_score"].fillna(df["math_score"].mean())
df["attendance"] = df["attendance"].fillna(df["attendance"].mean())

# Convert date column
df["exam_date"] = pd.to_datetime(df["exam_date"], errors="coerce")

# OUTLIER HANDLING — math_score
Q1 = df["math_score"].quantile(0.25)
Q3 = df["math_score"].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

median = df["math_score"].median()

df.loc[(df["math_score"] < lower) | (df["math_score"] > upper), "math_score"] = median

# OUTLIER HANDLING — science_score (IMPORTANT FIX)
Q1 = df["science_score"].quantile(0.25)
Q3 = df["science_score"].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

median = df["science_score"].median()

df.loc[(df["science_score"] < lower) | (df["science_score"] > upper), "science_score"] = median

# Remove duplicates
print("\nDuplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()


# ===============================
# PART 4 — DATA ANALYSIS
# ===============================

print("\n===== PART 4 — ANALYSIS =====")

# Average score
df["average_score"] = (df["math_score"] + df["science_score"]) / 2

print("\nAverage Scores:")
print(df[["name", "average_score"]])

# Top 5 students
top5 = df.sort_values(by="average_score", ascending=False).head(5)

print("\nTop 5 Students:")
print(top5[["name", "average_score"]])

# Correlation (safe version)
corr = df[["attendance", "average_score"]].dropna().corr()

print("\nCorrelation matrix:")
print(corr)

# Group by gender
grouped = df.groupby("gender")[["math_score", "science_score", "average_score"]].mean()

print("\nAverage marks by gender:")
print(grouped)
