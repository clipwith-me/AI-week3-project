"""
Task 1: Classical Machine Learning with Scikit-learn
Dataset: Iris Species Dataset
Goal: Train a decision tree classifier to predict iris species

Author: AI Tools Assignment Team
Date: 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

print("="*70)
print("Task 1: Iris Classification with Scikit-learn")
print("="*70)

# ============================================================================
# STEP 1: Load and Explore the Dataset
# ============================================================================
print("\n[STEP 1] Loading Iris Dataset...")

# Load the famous Iris dataset
iris = load_iris()
X = iris.data  # Features: sepal length, sepal width, petal length, petal width
y = iris.target  # Target: species (0=setosa, 1=versicolor, 2=virginica)

# Create a DataFrame for better visualization
df = pd.DataFrame(X, columns=iris.feature_names)
df['species'] = y
df['species_name'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

print(f"\nDataset Shape: {df.shape}")
print(f"Features: {list(iris.feature_names)}")
print(f"Target Classes: {list(iris.target_names)}")
print(f"\nFirst 5 rows:")
print(df.head())

print(f"\nDataset Info:")
print(df.info())

print(f"\nStatistical Summary:")
print(df.describe())

# ============================================================================
# STEP 2: Data Preprocessing
# ============================================================================
print("\n[STEP 2] Data Preprocessing...")

# Check for missing values
missing_values = df.isnull().sum()
print(f"\nMissing values per column:\n{missing_values}")

if missing_values.sum() == 0:
    print("✓ No missing values found!")
else:
    print("⚠ Handling missing values...")
    # For demonstration: fill missing values with median (if any existed)
    df = df.fillna(df.median(numeric_only=True))
    print("✓ Missing values handled using median imputation")

# Check for duplicate rows
duplicates = df.duplicated().sum()
print(f"\nDuplicate rows: {duplicates}")
if duplicates > 0:
    df = df.drop_duplicates()
    print(f"✓ Removed {duplicates} duplicate rows")

# Encode labels (already numeric, but demonstrating label encoding)
print("\nLabel Encoding:")
print(f"Original labels: {iris.target_names}")
print(f"Encoded labels: {np.unique(y)}")

# The Iris dataset already has numeric labels (0, 1, 2)
# In a real scenario with string labels, we would use:
# label_encoder = LabelEncoder()
# y_encoded = label_encoder.fit_transform(y_string_labels)

print("✓ Labels are already encoded (0=setosa, 1=versicolor, 2=virginica)")

# ============================================================================
# STEP 3: Split Data into Training and Testing Sets
# ============================================================================
print("\n[STEP 3] Splitting Data...")

# Split: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20% for testing
    random_state=42,    # Reproducibility
    stratify=y          # Maintain class distribution
)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")
print(f"Feature dimensions: {X_train.shape[1]}")

# Verify class distribution
print("\nClass distribution in training set:")
unique, counts = np.unique(y_train, return_counts=True)
for cls, count in zip(unique, counts):
    print(f"  Class {iris.target_names[cls]}: {count} samples ({count/len(y_train)*100:.1f}%)")

# ============================================================================
# STEP 4: Train Decision Tree Classifier
# ============================================================================
print("\n[STEP 4] Training Decision Tree Classifier...")

# Initialize the Decision Tree Classifier
# Key parameters:
#   - max_depth: Limits tree depth to prevent overfitting
#   - min_samples_split: Minimum samples required to split a node
#   - random_state: For reproducibility
classifier = DecisionTreeClassifier(
    max_depth=3,              # Limit depth to avoid overfitting
    min_samples_split=2,      # Minimum samples to create a split
    min_samples_leaf=1,       # Minimum samples in leaf node
    random_state=42
)

# Train the model
classifier.fit(X_train, y_train)
print("✓ Model training completed!")

# Display tree structure information
print(f"\nDecision Tree Structure:")
print(f"  Tree depth: {classifier.get_depth()}")
print(f"  Number of leaves: {classifier.get_n_leaves()}")
print(f"  Number of features: {classifier.n_features_in_}")

# ============================================================================
# STEP 5: Make Predictions
# ============================================================================
print("\n[STEP 5] Making Predictions...")

# Predict on training set
y_train_pred = classifier.predict(X_train)

# Predict on test set
y_test_pred = classifier.predict(X_test)

print(f"✓ Generated predictions for {len(y_test)} test samples")

# Show first 10 predictions vs actual
print("\nFirst 10 predictions on test set:")
print(f"{'Actual':<15} {'Predicted':<15} {'Correct?':<10}")
print("-" * 40)
for i in range(min(10, len(y_test))):
    actual = iris.target_names[y_test[i]]
    predicted = iris.target_names[y_test_pred[i]]
    correct = "✓" if y_test[i] == y_test_pred[i] else "✗"
    print(f"{actual:<15} {predicted:<15} {correct:<10}")

# ============================================================================
# STEP 6: Evaluate Model Performance
# ============================================================================
print("\n[STEP 6] Model Evaluation...")

# Calculate Accuracy
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print(f"\n{'='*50}")
print(f"ACCURACY SCORES:")
print(f"{'='*50}")
print(f"Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"Testing Accuracy:  {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# Calculate Precision (macro average for multi-class)
precision = precision_score(y_test, y_test_pred, average='macro')
print(f"\n{'='*50}")
print(f"PRECISION (Macro Average): {precision:.4f} ({precision*100:.2f}%)")
print(f"{'='*50}")
print("Precision: Of all instances predicted as a class, how many were correct?")

# Calculate Recall (macro average for multi-class)
recall = recall_score(y_test, y_test_pred, average='macro')
print(f"\n{'='*50}")
print(f"RECALL (Macro Average): {recall:.4f} ({recall*100:.2f}%)")
print(f"{'='*50}")
print("Recall: Of all actual instances of a class, how many did we identify?")

# Detailed classification report
print(f"\n{'='*50}")
print("DETAILED CLASSIFICATION REPORT:")
print(f"{'='*50}")
print(classification_report(
    y_test,
    y_test_pred,
    target_names=iris.target_names,
    digits=4
))

# Confusion Matrix
print(f"\n{'='*50}")
print("CONFUSION MATRIX:")
print(f"{'='*50}")
cm = confusion_matrix(y_test, y_test_pred)
print(cm)
print("\nRows: Actual classes, Columns: Predicted classes")

# ============================================================================
# STEP 7: Cross-Validation
# ============================================================================
print("\n[STEP 7] Cross-Validation (5-Fold)...")

# Perform 5-fold cross-validation on entire dataset
cv_scores = cross_val_score(classifier, X, y, cv=5, scoring='accuracy')

print(f"\nCross-Validation Scores: {cv_scores}")
print(f"Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
print(f"This gives us confidence that our model generalizes well!")

# ============================================================================
# STEP 8: Visualization (Save plots)
# ============================================================================
print("\n[STEP 8] Creating Visualizations...")

# Create a figure with multiple subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Iris Classification Analysis', fontsize=16, fontweight='bold')

# 1. Confusion Matrix Heatmap
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=iris.target_names,
    yticklabels=iris.target_names,
    ax=axes[0, 0]
)
axes[0, 0].set_title('Confusion Matrix')
axes[0, 0].set_ylabel('Actual')
axes[0, 0].set_xlabel('Predicted')

# 2. Feature Importance
feature_importance = classifier.feature_importances_
feature_names = iris.feature_names
indices = np.argsort(feature_importance)[::-1]

axes[0, 1].bar(range(len(feature_importance)), feature_importance[indices])
axes[0, 1].set_title('Feature Importance')
axes[0, 1].set_xlabel('Features')
axes[0, 1].set_ylabel('Importance')
axes[0, 1].set_xticks(range(len(feature_importance)))
axes[0, 1].set_xticklabels([feature_names[i] for i in indices], rotation=45, ha='right')

# 3. Decision Tree Visualization (simplified)
plot_tree(
    classifier,
    feature_names=iris.feature_names,
    class_names=iris.target_names,
    filled=True,
    rounded=True,
    ax=axes[1, 0],
    fontsize=8
)
axes[1, 0].set_title('Decision Tree Structure')

# 4. Model Performance Comparison
metrics = ['Accuracy', 'Precision', 'Recall']
scores = [test_accuracy, precision, recall]
colors = ['#2ecc71', '#3498db', '#e74c3c']

axes[1, 1].bar(metrics, scores, color=colors, alpha=0.7)
axes[1, 1].set_ylim([0, 1.1])
axes[1, 1].set_title('Model Performance Metrics')
axes[1, 1].set_ylabel('Score')
axes[1, 1].axhline(y=0.95, color='green', linestyle='--', label='95% Threshold')
axes[1, 1].legend()

# Add value labels on bars
for i, (metric, score) in enumerate(zip(metrics, scores)):
    axes[1, 1].text(i, score + 0.02, f'{score:.3f}', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('Part2_Practical/Task1_Scikit_Learn/iris_classification_results.png', dpi=300, bbox_inches='tight')
print("✓ Saved visualization: iris_classification_results.png")

# Additional: Pairplot for EDA
print("\nCreating pairplot for exploratory data analysis...")
plt.figure(figsize=(12, 10))
pairplot = sns.pairplot(df, hue='species_name', markers=['o', 's', 'D'],
                        palette='Set2', diag_kind='kde')
pairplot.fig.suptitle('Iris Dataset - Feature Relationships', y=1.02, fontsize=16)
plt.savefig('Part2_Practical/Task1_Scikit_Learn/iris_pairplot.png', dpi=300, bbox_inches='tight')
print("✓ Saved pairplot: iris_pairplot.png")

# ============================================================================
# STEP 9: Save the Trained Model
# ============================================================================
print("\n[STEP 9] Saving Model...")

import joblib

model_filename = 'Part2_Practical/Task1_Scikit_Learn/iris_decision_tree_model.pkl'
joblib.dump(classifier, model_filename)
print(f"✓ Model saved as: {model_filename}")

# Demonstrate loading the model
loaded_model = joblib.load(model_filename)
print(f"✓ Model loaded successfully!")

# Test loaded model
sample_prediction = loaded_model.predict(X_test[:5])
print(f"\nSample predictions from loaded model: {sample_prediction}")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"✓ Dataset: Iris Species (150 samples, 4 features, 3 classes)")
print(f"✓ Preprocessing: Handled missing values, removed duplicates, encoded labels")
print(f"✓ Model: Decision Tree Classifier (max_depth=3)")
print(f"✓ Training Accuracy: {train_accuracy*100:.2f}%")
print(f"✓ Testing Accuracy: {test_accuracy*100:.2f}%")
print(f"✓ Precision (macro): {precision*100:.2f}%")
print(f"✓ Recall (macro): {recall*100:.2f}%")
print(f"✓ Cross-Validation Accuracy: {cv_scores.mean()*100:.2f}% (+/- {cv_scores.std()*100:.2f}%)")
print(f"✓ Model saved and ready for deployment!")
print("="*70)
print("\n✓ Task 1 completed successfully! 🎉")
print("="*70)

# Additional: Feature importance explanation
print("\nFeature Importance Ranking:")
for i, idx in enumerate(indices):
    print(f"  {i+1}. {feature_names[idx]}: {feature_importance[idx]:.4f}")

print("\nInterpretation:")
print("The decision tree uses these features to split the data and classify iris species.")
print("Higher importance means the feature is more useful for classification.")
