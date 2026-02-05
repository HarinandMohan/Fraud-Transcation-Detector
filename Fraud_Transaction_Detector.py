"""
Fraud Detection System
----------------------
Detects suspicious transactions using:
1. High-value transactions (user-adaptive)
2. Multiple transactions in a short time window
3. Unusual transaction locations

This implementation is modular, explainable, and scalable.
"""

# =========================
# 1. IMPORTS
# =========================
import pandas as pd
import numpy as np


# =========================
# 2. BASE RULE INTERFACE
# =========================
class FraudRule:
    """
    Base class for all fraud detection rules.
    Every rule must implement the apply() method.
    """
    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError("Each rule must implement apply()")


# =========================
# 3. HIGH-VALUE TRANSACTION RULE
# =========================
class HighValueRule(FraudRule):
    """
    Flags transactions that are unusually high compared
    to the user's average spending.
    """
    def __init__(self, multiplier=5):
        self.multiplier = multiplier

    def apply(self, df):
        avg_amount = df.groupby("user_id")["amount"].transform("mean")

        df["high_value_score"] = np.where(
            df["amount"] > self.multiplier * avg_amount,
            40,
            0
        )

        df["high_value_reason"] = np.where(
            df["high_value_score"] > 0,
            "Amount far above user's normal spending",
            ""
        )

        return df


# =========================
# 4. TRANSACTION VELOCITY RULE
# =========================
class VelocityRule(FraudRule):
    """
    Flags users making multiple transactions within
    a short rolling time window.
    """
    def __init__(self, window="5min", threshold=3):
        self.window = window
        self.threshold = threshold

    def apply(self, df):
        df = df.sort_values("timestamp")

        txn_count = (
            df.groupby("user_id")
              .rolling(self.window, on="timestamp")["transaction_id"]
              .count()
              .reset_index(level=0, drop=True)
        )

        df["velocity_score"] = np.where(
            txn_count >= self.threshold,
            35,
            0
        )

        df["velocity_reason"] = np.where(
            df["velocity_score"] > 0,
            "Multiple transactions in a short time window",
            ""
        )

        return df


# =========================
# 5. UNUSUAL LOCATION RULE
# =========================
class LocationRule(FraudRule):
    """
    Flags transactions occurring in locations
    uncommon for the user.
    """
    def apply(self, df):
        usual_location = (
            df.groupby("user_id")["location"]
              .agg(lambda x: x.value_counts().idxmax())
        )

        df["usual_location"] = df["user_id"].map(usual_location)

        df["location_score"] = np.where(
            df["location"] != df["usual_location"],
            25,
            0
        )

        df["location_reason"] = np.where(
            df["location_score"] > 0,
            "Transaction from an unusual location",
            ""
        )

        return df


# =========================
# 6. FRAUD ENGINE
# =========================
class FraudEngine:
    """
    Applies all rules, calculates final fraud score,
    and flags suspicious transactions.
    """
    def __init__(self, rules):
        self.rules = rules

    def run(self, df):
        df = df.copy()

        for rule in self.rules:
            df = rule.apply(df)

        score_cols = [c for c in df.columns if c.endswith("_score")]
        reason_cols = [c for c in df.columns if c.endswith("_reason")]

        df["fraud_score"] = df[score_cols].sum(axis=1)

        df["fraud_reasons"] = df[reason_cols].apply(
            lambda x: "; ".join(r for r in x if r),
            axis=1
        )

        df["is_suspicious"] = df["fraud_score"] >= 50

        return df


# =========================
# 7. MAIN EXECUTION
# =========================
def main():
    """
    Entry point of the program.
    Creates sample data, runs fraud detection,
    and prints results.
    """

    # Sample transaction data
    data = [
        [1, "U1", "2025-02-01 10:00:00", 2000, "Chennai"],
        [2, "U1", "2025-02-01 10:02:00", 2100, "Chennai"],
        [3, "U1", "2025-02-01 10:03:00", 90000, "Mumbai"],
        [4, "U2", "2025-02-01 11:00:00", 1500, "Delhi"],
        [5, "U2", "2025-02-01 12:30:00", 1600, "Delhi"],
    ]

    df = pd.DataFrame(
        data,
        columns=["transaction_id", "user_id", "timestamp", "amount", "location"]
    )

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Initialize rules
    rules = [
        HighValueRule(multiplier=5),
        VelocityRule(window="5min", threshold=3),
        LocationRule()
    ]

    # Run fraud detection
    engine = FraudEngine(rules)
    result = engine.run(df)

    # Display results
    print("\nFraud Detection Results:\n")
    print(result[[
        "transaction_id",
        "user_id",
        "amount",
        "location",
        "fraud_score",
        "is_suspicious",
        "fraud_reasons"
    ]])

    # Optional: save output
    # result.to_csv("fraud_detection_output.csv", index=False)


# =========================
# 8. SCRIPT ENTRY POINT
# =========================
if __name__ == "__main__":
    main()