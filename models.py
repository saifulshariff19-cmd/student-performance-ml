import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import pickle

# cleaned data
df = pd.read_csv('data/cleaned_data.csv')

# NAIVE BAYES
# Features and target
X = df.drop(columns=['FinalGrade'])
y = df['FinalGrade']

# 80/20 split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
nb_model = GaussianNB()
nb_model.fit(X_train, y_train)

# Predict
y_pred = nb_model.predict(X_test)

# Result
print("=== NAIVE BAYES RESULTS ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save model
pickle.dump(nb_model, open('data/nb_model.pkl', 'wb'))


# K-MEANS 
# Use all features except target
X_cluster = df.drop(columns=['FinalGrade'])

# Elbow method
inertia = []
k_range = range(1, 11)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_cluster)
    inertia.append(km.inertia_)

# Plot elbow curve
plt.figure(figsize=(8, 5))
plt.plot(k_range, inertia, marker='o')
plt.title('Elbow Method - Finding Best K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.savefig('plots/elbow_curve.png')
plt.show()
print("Elbow curve saved!")

# Train K-Means with K=3
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_cluster)

#untuk save clustered data
df.to_csv('data/clustered_data.csv', index=False)
print("K-Means done! Cluster counts:")
print(df['Cluster'].value_counts())