import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
import seaborn as sns

df= pd.read_csv('data/train.csv')

x=df.drop('label',axis=1).values
y=df['label'].values

x= x/255.0
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

print("Training samples: ", x_train.shape[0])
print("Testing samples: ", x_test.shape[0])
print("\nModel Training........")

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(x_train, y_train)

y_pred= model.predict(x_test)
accuracy= accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(10), yticklabels=range(10))
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('Actual Label')
plt.show()
plt.figure(figsize=(12,5))

for i in range(10):
    plt.subplot(2, 5, i+1)
    plt.imshow(x_test[i].reshape(28,28), cmap='gray')
    plt.title(f"Real: {y_test[i]}, \nPredicted: {y_pred[i]}")
    plt.axis('off')
plt.suptitle('Sample Predictions: ', fontsize=14)
plt.tight_layout()
plt.show()

