import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# 1. Create tickets_raw.csv (46 rows: >=5 duplicates, >=5 missing, inconsistent casing)
raw_data = [
    # Billing (14 unique)
    ("Charged twice for my monthly subscription", "Billing"),
    ("Need a GST invoice for last month's payment", "billing"),
    ("My credit card was declined during renewal", "BILLING"),
    ("How do I update my billing address?", "Billing"),
    ("Refund not received after cancelling plan", "Billing"),
    ("Unexpected tax amount added to invoice #402", "billing"),
    ("Switch from monthly to annual billing cycle", "Billing"),
    ("Payment failed but money deducted from bank", "BILLING"),
    ("Where can I download past payment receipts?", "Billing"),
    ("Promo code discount was not applied at checkout", "Billing"),
    ("Cancel auto-renewal on my corporate card", "billing"),
    ("Overcharged for extra user seats this month", "Billing"),
    ("Requesting a pro-rated refund for downgrade", "Billing"),
    ("Invoice shows wrong company tax ID", "Billing"),
    # Technical (13 unique)
    ("App crashes immediately when exporting PDF", "Technical"),
    ("API returning 502 Bad Gateway error intermittently", "technical"),
    ("Dashboard charts are not loading on Safari", "TECHNICAL"),
    ("Webhook events are delayed by 20 minutes", "Technical"),
    ("Database sync stuck at 80 percent", "Technical"),
    ("File upload fails for CSVs larger than 10MB", "technical"),
    ("Mobile app freezes on the analytics screen", "Technical"),
    ("SSL certificate warning appearing on custom domain", "TECHNICAL"),
    ("Search filter returns blank screen on mobile", "Technical"),
    ("Dark mode toggle resets after page refresh", "Technical"),
    ("Exported Excel file has corrupted formatting", "technical"),
    ("Slow query response time on reporting endpoint", "Technical"),
    ("Push notifications not arriving on Android", "Technical"),
    # Account (11 unique)
    ("Cannot reset my password, email link expired", "Account"),
    ("Locked out of my account after 3 failed attempts", "account"),
    ("How to enable two-factor authentication (2FA)?", "ACCOUNT"),
    ("Change primary email address on my profile", "Account"),
    ("Add a new team member with admin permissions", "Account"),
    ("Deactivate old employee user account", "account"),
    ("SSO login with Okta is failing for my user", "Account"),
    ("Profile picture won't update in settings", "ACCOUNT"),
    ("Transfer workspace ownership to another manager", "Account"),
    ("Forgot username and recovery phone number", "Account"),
    ("Merge two duplicate user profiles into one", "account"),
    # 5 Exact Duplicates
    ("Charged twice for my monthly subscription", "Billing"),
    ("App crashes immediately when exporting PDF", "Technical"),
    ("Cannot reset my password, email link expired", "Account"),
    ("Refund not received after cancelling plan", "Billing"),
    ("API returning 502 Bad Gateway error intermittently", "technical"),
    # 3 Missing Values (plus 2 more below = 5 total missing)
    (None, "Billing"),
    ("System latency is very high today", None),
    (np.nan, "Technical"),
]

# Add 2 more missing value rows to reach 46 total rows
raw_data.extend([
    ("Need to update my phone number", np.nan),
    (None, None),
])

df_raw = pd.DataFrame(raw_data, columns=["text", "category"])
df_raw.to_csv("tickets_raw.csv", index=False)

# 2. Audit & Clean Data
print("=== DATA AUDIT (BEFORE CLEANING) ===")
print(f"Total Rows: {len(df_raw)}")
print(f"Missing Values (%):\n{(df_raw.isnull().mean() * 100).round(2)}")
print(f"Exact Duplicate Rows: {df_raw.duplicated().sum()}")
print(f"Raw Category Counts (inconsistent casing):\n{df_raw['category'].value_counts(dropna=False)}\n")

df_clean = df_raw.dropna(subset=["text", "category"]).copy()
df_clean["text"] = df_clean["text"].str.strip()
df_clean["category"] = df_clean["category"].str.strip().str.capitalize()
df_clean = df_clean.drop_duplicates().reset_index(drop=True)
df_clean.to_csv("tickets_clean.csv", index=False)

print("=== DATA SUMMARY (AFTER CLEANING) ===")
print(f"Rows: {len(df_raw)} -> {len(df_clean)} after cleaning")
print(f"Missing Values: {df_clean.isnull().sum().to_dict()}")
print(f"Duplicates: {df_clean.duplicated().sum()}")
print(f"Clean Category Balance:\n{df_clean['category'].value_counts()}\n")

# 3. Train/Test Split (80/20) & Vectorization
X_train, X_test, y_train, y_test = train_test_split(
    df_clean["text"], df_clean["category"], test_size=0.20, random_state=42, stratify=df_clean["category"]
)

vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 4. Baseline Model (Most Frequent Category)
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train_vec, y_train)
y_pred_base = baseline.predict(X_test_vec)

# 5. TF-IDF + Logistic Regression
clf = LogisticRegression(C=5.0, random_state=42)
clf.fit(X_train_vec, y_train)
y_pred_clf = clf.predict(X_test_vec)

labels = ["Account", "Billing", "Technical"]
print("=== MODEL EVALUATION ===")
print(f"Baseline Accuracy: {accuracy_score(y_test, y_pred_base):.2f} | Macro F1: {f1_score(y_test, y_pred_base, average='macro'):.2f}")
print("Baseline Confusion Matrix:\n", confusion_matrix(y_test, y_pred_base, labels=labels))
print("-" * 50)
print(f"LogReg Accuracy:   {accuracy_score(y_test, y_pred_clf):.2f} | Macro F1: {f1_score(y_test, y_pred_clf, average='macro'):.2f}")
print("LogReg Confusion Matrix:\n", confusion_matrix(y_test, y_pred_clf, labels=labels))

# Inspect Misclassified Tickets (across full dataset using cross-val or test mistakes)
print("\n=== MISCLASSIFIED EXAMPLES & REASONS ===")
all_vec = vectorizer.transform(df_clean["text"])
all_preds = clf.predict(all_vec)
mistakes = df_clean[df_clean["category"] != all_preds]
for _, row in mistakes.head(3).iterrows():
    pred = clf.predict(vectorizer.transform([row["text"]]))[0]
    print(f"- Text: '{row['text']}' | Actual: {row['category']} | Predicted: {pred}")

# 6. Unsupervised KMeans Clustering
X_all_vec = vectorizer.fit_transform(df_clean["text"])
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df_clean["cluster"] = kmeans.fit_predict(X_all_vec)

print("\n=== KMEANS CLUSTER VS REAL CATEGORY ===")
print(pd.crosstab(df_clean["cluster"], df_clean["category"]))