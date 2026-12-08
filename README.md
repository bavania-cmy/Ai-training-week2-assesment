# Ai-training-week2-assesment
• 3 Misclassified Tickets & Reasons:
	1. "Profile picture won't update in settings" (Actual: Account -> Predicted: Technical): Words like "won't update" overlap strongly with bug/technical phrasing rather than account administration.
	2. "SSO login with Okta is failing for my user" (Actual: Account -> Predicted: Technical): The word "failing" pushes the TF-IDF weights toward Technical errors instead of Account access.
	3. "Switch from monthly to annual billing cycle" (Actual: Billing -> Predicted: Account): Changing plan tiers shares vocabulary with profile/workspace updates in a small 38-row corpus.
• KMeans Comparison (3 lines):
	1. Unsupervised KMeans groups tickets purely by shared surface keywords (e.g., grouping "payment", "invoice", and "refund" together), partially aligning one cluster with Billing.
	2. However, Account and Technical tickets bleed heavily across clusters because phrases like "error", "not working", and "update" appear in both categories.
	3. Without ground-truth labels, KMeans cannot separate business intent (Account access vs. Software bug) as cleanly as supervised Logistic Regression.

• Why Semantic Search Wins (2 Examples):
	1. "when is salary credited": Keyword search fails completely because the FAQ uses the synonyms "wages", "paychecks", and "disbursed" instead of "salary" and "credited". Embeddings map all compensation-related concepts close together in vector space.
	2. "money back for client dinner": Keyword search finds zero overlapping words with "meal receipts for expense reimbursement". Semantic embeddings understand that "money back" corresponds to "reimbursement" and "client dinner" corresponds to "meal receipts".
