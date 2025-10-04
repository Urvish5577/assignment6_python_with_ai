import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

# 1) Load the dataset
df = pd.read_csv("bank.csv", delimiter=";")
"""
Step 1: We successfully loaded the dataset! 
Let's peek at it to see how it looks and check the number of rows and columns.
"""

# 2) Keep only the columns we care about
df2 = df[['y', 'job', 'marital', 'default', 'housing', 'poutcome']]
"""
Step 2: We picked just the columns that matter for our analysis: 
the target 'y' and some key categorical features.
"""

# 3) Convert categorical columns into numbers
df3 = pd.get_dummies(df2, columns=['job','marital','default','housing','poutcome'])
"""
Step 3: Turned categories like 'job' and 'marital' into dummy variables. 
Now our model can understand them as numbers.
"""

# 4) Show a heatmap of correlations
plt.figure(figsize=(10,6))
sns.heatmap(df3.corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()
"""
Step 4: Here’s a heatmap showing how features relate to each other. 
We can spot which features might influence the target more.
"""

# 5) Separate features and target
y = df3['y'].apply(lambda x: 1 if x == 'yes' else 0)  # convert yes/no to 1/0
X = df3.drop(columns=['y'])
"""
Step 5: Converted our target 'y' to numbers (1 for yes, 0 for no) 
and separated the features into X. Ready for modeling!
"""

# 6) Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
"""
Step 6: Split the data so we can train the model on one part 
and test it on unseen data to see how well it performs.
"""

# 7) Train a Logistic Regression model
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
y_pred_log = log_model.predict(X_test)
"""
Step 7: Logistic Regression is trained! 
Now let's see how it performs on the test data.
"""

# 8) Check Logistic Regression results
print("Logistic Regression Confusion Matrix:\n", confusion_matrix(y_test, y_pred_log))
print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_log))
"""
Step 8: Here’s how Logistic Regression did:
- The confusion matrix shows how many predictions were correct or wrong.
- Accuracy tells us the overall success rate. 
Pretty good for a first look!
"""

# 9) Train a KNN model with k=3
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)

print("\nKNN Confusion Matrix:\n", confusion_matrix(y_test, y_pred_knn))
print("KNN Accuracy:", accuracy_score(y_test, y_pred_knn))
"""
Step 9: We also tried KNN with 3 neighbors.
- Confusion matrix and accuracy give a quick look at performance.
- Comparing it with Logistic Regression will help us decide which model works better.
"""

# 10) Compare models
"""
Step 10: Time to compare!
Observation: Depending on results, one model might generalize better. 
This helps us decide which approach to trust for new data.
"""