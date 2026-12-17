from sklearn.tree import DecisionTreeClassifier

# 1. Past labeled data
# Features (X): [CIBIL Score, Property (Lakhs), Bank Balance (Lakhs)]
X = [
    [812, 120, 6.4],   # Aarav  -> Approved
    [545,   0, 0.38],  # Priya  -> Rejected
    [760,  85, 4.8],   # Rahul  -> Approved
    [698,  40, 2.1],   # Sneha  -> Approved
    [512,  12, 0.22],  # Vikram -> Rejected
    [790, 200, 9.5],   # Ananya -> Approved
    [601,   0, 0.65],  # Karan  -> Rejected
]
# Labels (y): 1 = Approved, 0 = Rejected
y = [1, 0, 1, 1, 0, 1, 0]

# 2. Training: the model learns the pattern from the data
model = DecisionTreeClassifier(random_state=42) #It's a seed for the random number generator that the model uses internally. It makes your results repeatable
model.fit(X, y)

# 3. Inference: predict for brand-new, unseen applicants
rohan = [[780, 85, 4.8]]   # Good CIBIL, 85L property, 4.8L balance
risky = [[520, 0, 0.25]]   # Low CIBIL, no property, 25k balance

print("Rohan Loan Status:", "Approved" if model.predict(rohan)[0] == 1 else "Rejected")
print("Risky Loan Status:", "Approved" if model.predict(risky)[0] == 1 else "Rejected")