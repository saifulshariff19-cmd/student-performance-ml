import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.decomposition import PCA

# naive bayes confusion matrix
df = pd.read_csv('data/cleaned_data.csv')

X = df.drop(columns=['FinalGrade'])
y = df['FinalGrade']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

nb_model = pickle.load(open('data/nb_model.pkl', 'rb'))
y_pred = nb_model.predict(X_test)

# confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Grade A', 'Grade B', 'Grade C', 'Grade D'],
            yticklabels=['Grade A', 'Grade B', 'Grade C', 'Grade D'])
plt.title('Naive Bayes - Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('plots/confusion_matrix.png')
plt.show()
print("Confusion matrix saved!")


# scatter plot
df_clustered = pd.read_csv('data/clustered_data.csv')

# guna PCA untuk reduce 2d
X_cluster = df_clustered.drop(columns=['FinalGrade', 'Cluster'])
pca = PCA(n_components=2)
components = pca.fit_transform(X_cluster)

df_clustered['PCA1'] = components[:, 0]
df_clustered['PCA2'] = components[:, 1]

# untuk plot cluster
plt.figure(figsize=(9, 6))
colors = ['#e74c3c', '#2ecc71', '#3498db']
labels = ['Cluster 0', 'Cluster 1', 'Cluster 2']

for i in range(3):
    subset = df_clustered[df_clustered['Cluster'] == i]
    plt.scatter(subset['PCA1'], subset['PCA2'],
                c=colors[i], label=labels[i], alpha=0.5, s=10)

plt.title('K-Means Clustering - Student Segments')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.legend()
plt.savefig('plots/kmeans_clusters.png')
plt.show()
print("Cluster scatter plot saved!")


# summary
print("\n=== CLUSTER SUMMARY ===")
summary = df_clustered.groupby('Cluster')[['StudyHours', 'Attendance',
                                            'ExamScore', 'StressLevel']].mean()
print(summary)