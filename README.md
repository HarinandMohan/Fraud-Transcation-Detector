# Rule-Based Fraud Detection System

## 📌 Overview
This project implements a rule-based fraud detection system to identify suspicious financial transactions.  
Instead of using machine learning, the system relies on explainable rules that mimic real-world banking fraud checks.

The system flags transactions based on:
- Unusually high transaction amounts
- Multiple transactions within a short time window
- Transactions from unusual locations

---

## 🧠 Why Rule-Based?
- Fraud labels are often unavailable or unreliable
- Rules are explainable and auditable
- Easier to deploy in regulated environments (banking, finance)

---

## 📂 Dataset
The dataset (`transactions.csv`) contains the following fields:

| Column | Description |
|------|-------------|
| transaction_id | Unique transaction identifier |
| user_id | Customer identifier |
| timestamp | Date and time of transaction |
| amount | Transaction amount |
| location | Transaction location |

The dataset includes both normal and fraudulent transaction patterns.

---

## ⚙️ Fraud Detection Rules

### 1. High-Value Transaction Rule
Flags transactions significantly higher than a user's average spending.

### 2. Transaction Velocity Rule
Flags users making multiple transactions within a short rolling time window.

### 3. Unusual Location Rule
Flags transactions occurring in locations not commonly used by the user.

Each rule contributes to a fraud score.

---

## 📊 Fraud Scoring Logic
- Each rule adds a weighted score
- Final fraud score is the sum of all rule scores
- Transactions with a fraud score ≥ 50 are flagged as suspicious

---

## ▶️ How to Run

### 1. Install dependencies
```bash
pip install pandas numpy
