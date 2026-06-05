import kagglehub
import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler

# dataset
path = kagglehub.dataset_download("adilshamim8/student-performance-and-learning-style")
csv_file = [f for f in os.listdir(path) if f.endswith('.csv')][0]
df = pd.read_csv(os.path.join(path, csv_file))

print("Original shape:", df.shape)

# Handle missing values
df.dropna(inplace=True)
print("After dropping nulls:", df.shape)

# Encode categorical columns
le = LabelEncoder()
categorical_cols = ['LearningStyle', 'Gender', 'Internet', 'EduTech',
                    'Extracurricular', 'OnlineCourses', 'Discussions']

for col in categorical_cols:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col])

# Scale numerical columns
scaler = StandardScaler()
numerical_cols = ['StudyHours', 'Attendance', 'Resources', 'Age',
                  'AssignmentCompletion', 'ExamScore', 'StressLevel', 'Motivation']

df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

# Save cleaned data
df.to_csv('data/cleaned_data.csv', index=False)
print("Cleaned data saved!")
print(df.head())