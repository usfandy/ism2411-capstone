# ISM2411 capstone Small-Business Loan Portfolio
# Author: Andy Cuellar
# December 1st, 2026

# AI: I used AI to verify my code, where the mistake was and why it was wrong

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. LOAD
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

print(" \nIndustry categories:")
print(df["Industry"].value_counts())

print("\nRegion categories:")
print(df["Region"].value_counts())

print("\nLoan Statuses:")
print(df["Loan Status"].value_counts())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nInconsistent data formats:")
print(df[df["Application Date"].str.contains("/", na=False)]["Application Date"].head())

parsed_dates = pd.to_datetime(df["Application Date"], format="mixed", errors="coerce")

print("\nInvalid or missing dates:", parsed_dates.isna().sum())

# Data quality issues and cleaning plans:
# 1. Column names contain capital letters and spaces
# 2. Application dates are stored as text and have inconsistent formats
# 3.There are 50 invaled or missing application dates
# 4.Region has 128 missing values
# 5. Crediot score has 91 missing values
# 6.  Loan amount and profit are stored as text with currency formatting
# 7. Negative profits represent financial losses and should be kept
# 8. Industry contains inconsistent capitalization and extra spaces
# 9. Industry contains two misspellings, which are Resturants and constrction
# 10. Employes contains an invalid placeholder value of 9999
# 11. There are 40 exact duplicate rows

# 2. CLEAN

# Standardize column names so they are consistent and easier to reference.
df.columns = df.columns.str.lower().str.replace(" ", "_")

print("\nStandardized columns:")
print(df.columns)

#Convert application dates to a consistent date format.
df["application_date"] = pd.to_datetime(df["application_date"], format="mixed", errors="coerce")

# Remove invalid and missing dates because we can't determine
# When these loans were issued or applied
df = df.dropna(subset=["application_date"])

print("\nShape after cleaning dates:", df.shape)

# Remove currency formatting so monetary values can be used in calculations.
df["loan_amount"] = df["loan_amount"].str.replace("$", "", regex=False)
df["loan_amount"] = df["loan_amount"].str.replace(",", "", regex=False).astype(float)

df["profit"] = df["profit"].str.replace("$", "", regex=False)
df["profit"] = df["profit"].str.replace(",", "", regex=False).astype(float)

print("\nCleaned monetary columns:")
print(df[["loan_amount", "profit"]].head())

# Keep negative profits because they show real financial losses,
# So removing them would overestimate the bank's profitability
print("\nLoans with negative profit:", (df["profit"] < 0).sum())

# Remove rows with 9999 employees since its an invalid placeholder that messes with statistics
df = df[df["employees"] != 9999]

print("\nMaximum employee count:", df["employees"].max())
print("Shape after removing impossible values:", df.shape)

# Fill missing regions with "Unknown" to avoid misassignment
df["region"] = df["region"].fillna("Unknown")

# Record with credit scores were originally mnissing
df["credit_score_missing"] = df["credit_score"].isna()

# Fill missing credit scores with the median
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

print("\nMissing regions:", df["region"].isna().sum())
print("Missing credit scores:", df["credit_score"].isna().sum())
print("Median credit score:", df["credit_score"].median())

# Standardize industry names for preventing incorrect grouping
df["industry"] = df["industry"].str.strip().str.title()

# Correct the remaining industry misspellings
df["industry"] = df["industry"].replace({
    "Resturants": "Restaurants",
    "Constrction": "Construction"
})

print("\nCleaned industry categories:")
print(df["industry"].value_counts())

# Remoce duplicate rows to avoid couning the same loan twice
print("\nDuplicates before removal:", df.duplicated().sum())

df = df.drop_duplicates()

print("Duplicates remaining:", df.duplicated().sum())
print("Clean shape:", df.shape)

#Check that the datset is properly cleaned
print("\nFinal Data quality check:")
print(df.isnull().sum())

print("\nCleaned data types:")
df.info()

print("\nCleaned descriptive statistics:")
print(df.describe())

print("\nDuplicate loan IDs:", df["loan_id"].duplicated().sum())

# 3.DERIVED COLUMNS

# Identify defaulted loans to calculate default rates.
df["is_default"] = (df["loan_status"] == "Default").astype(int)

# Calculate profit as percentage of loan amount
df["profit_pct"] = (df["profit"] / df["loan_amount"]) * 100

# Extract month and quarter for time based analysis
df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter

print("\nDerived columns:")
print(df[["is_default", "profit_pct", "month", "quarter"]].head())

# 4. DESCRIPTIVE SUMMARY

print("\nDescriptive stats (clean):")
print(df.describe())

print("\nTotal loan amount:", df["loan_amount"].sum())
print("Total net profit:", df["profit"].sum())
print("Overall default rate (%):", df["is_default"].mean() * 100)

print("\nProfit by region:")
print(df.groupby("region")["profit"].sum().sort_values(ascending=False))

# 5. BUSINESS QUESTION 1
# Which industry has the highest default rate compared to all the other industries in the portfolio?

industry_defaults = df.groupby("industry")["is_default"].mean() *100
industry_defaults = industry_defaults.sort_values(ascending=False)

print("\nDefault rate by industry (%):")
print(industry_defaults.round(2))

plt.figure(figsize=(10, 6))
industry_defaults.plot(kind="bar", color="steelblue")

plt.title("Loan Default Rate by Industry")
plt.xlabel("Industry")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("charts/q1_industry_defaults.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Restaurants had the highest default rate at 19.88%,
# compared to the overall portfolio default rate, which was at 10.43%,

# 6. BUSINESS QUESTION 2
# How does the default rate vary across each borrowers credit score ranges?

# excluded estimated credit scores inorder to avoid results that would be misleading
credit_data = df[df["credit_score_missing"] == False].copy()

credit_data["credit_score_range"] = pd.cut(
    credit_data["credit_score"],
    bins= [0, 599, 669, 739, 850],
    labels=["Below 600", "600-669", "670-739", "740-850"]
)

credit_defaults = credit_data.groupby("credit_score_range", observed=True)["is_default"].mean() *100

print("\nDefault rate by credit score range (%):")
print(credit_defaults.round(2))

plt.figure(figsize=(10, 6))
credit_defaults.plot(kind="bar", color="steelblue")

plt.title("Loan Default Rate by Credit Score Range")
plt.xlabel("Credit Score Range")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("charts/q2_credit_defaults.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Borrowers with a creditscore below 600 had a default
# rate of 27.86%, compared to 3.39% for borrowers who had a score 740-850, which is about 8.2 times as high

# 7. BUSINESS QUESTION 3
# Which Florida region generate the highest net profit?

region_profit = df.groupby("region")["profit"].sum()
region_profit = region_profit.sort_values(ascending=False)

print("\nNet profit by region ($):")
print(region_profit.round(2))

plt.figure(figsize=(10, 6))
colors = ["green" if value >= 0 else "red" for value in region_profit]
region_profit.plot(kind="bar", color=colors)
plt.title("Net Profit by Florida Region")
plt.xlabel("Region")
plt.ylabel("Net Profit ($)")
plt.axhline(0, color="black")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("charts/q3_region_profit.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Tampa Bay generated the highest net profit at $228,775.61,
# while Central Florida had the greatest net loss at $761,108.08

# 8. SAVE CLEAN DATA

# Export the cleaned dataset
df.to_csv("data/clean_data.csv", index=False)

print("\nCapstone Complete. Clean data saved to data/clean_data.csv")