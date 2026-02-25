# ============================================================
# Logistic Regression for Flood Occurrence Prediction
# ============================================================

# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ============================================================
# Step 1: Load the Dataset
# ============================================================
# For Google Colab, you can upload your file using:
# from google.colab import files
# uploaded = files.upload()

# Load the CSV file into a pandas DataFrame
df = pd.read_csv('your_dataset.csv')  # Replace with your actual file path

# Display basic information about the dataset
print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Shape: {df.shape}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nData Types:")
print(df.dtypes)

# ============================================================
# Step 2: Check for Missing Values and Handle Them
# ============================================================
print("\n" + "=" * 60)
print("MISSING VALUES ANALYSIS")
print("=" * 60)
print(df.isnull().sum())

# Handle missing values:
# - For numerical columns: fill with median (robust to outliers)
# - For categorical columns: fill with mode (most frequent value)
numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

# Fill numerical missing values with median
for col in numerical_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].median(), inplace=True)
        print(f"Filled missing values in '{col}' with median: {df[col].median():.2f}")

# Fill categorical missing values with mode
for col in categorical_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].mode()[0], inplace=True)
        print(f"Filled missing values in '{col}' with mode: {df[col].mode()[0]}")

print("\nMissing values after handling:")
print(df.isnull().sum())

# ============================================================
# Step 3: Encode Categorical Variables
# ============================================================
print("\n" + "=" * 60)
print("ENCODING CATEGORICAL VARIABLES")
print("=" * 60)

# Encode 'Disaster Type' column using Label Encoding
# since it's a categorical feature
le = LabelEncoder()
if 'Disaster Type' in df.columns:
    df['Disaster Type'] = le.fit_transform(df['Disaster Type'].astype(str))
    print(f"'Disaster Type' encoded. Classes: {le.classes_}")

# ============================================================
# Step 4: Separate Features (X) and Target (y)
# ============================================================
print("\n" + "=" * 60)
print("FEATURE AND TARGET SEPARATION")
print("=" * 60)

# Define the target variable
target_column = 'occured'

# Separate features and target
X = df.drop(columns=[target_column])
y = df[target_column]

print(f"Features (X) shape: {X.shape}")
print(f"Target (y) shape: {y.shape}")
print(f"\nFeature columns: {list(X.columns)}")
print(f"\nTarget distribution:")
print(y.value_counts())
print(f"\nTarget distribution (%):")
print(y.value_counts(normalize=True) * 100)

# ============================================================
# Step 5: Split Data into Train and Test Sets (80-20 Split)
# ============================================================
print("\n" + "=" * 60)
print("TRAIN-TEST SPLIT")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20% for testing
    random_state=42,    # For reproducibility
    stratify=y          # Maintain class distribution in splits
)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples")

# ============================================================
# Step 6: Scale Features Using StandardScaler
# ============================================================
print("\n" + "=" * 60)
print("FEATURE SCALING")
print("=" * 60)

# Initialize the StandardScaler
scaler = StandardScaler()

# Fit on training data and transform both train and test sets
# Important: Only fit on training data to prevent data leakage
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Features scaled using StandardScaler")
print(f"Mean of scaled training features (should be ~0): {X_train_scaled.mean():.6f}")
print(f"Std of scaled training features (should be ~1): {X_train_scaled.std():.6f}")

# ============================================================
# Step 7: Train the Logistic Regression Model
# ============================================================
print("\n" + "=" * 60)
print("MODEL TRAINING")
print("=" * 60)

# Initialize Logistic Regression with key parameters
model = LogisticRegression(
    max_iter=1000,      # Maximum iterations for convergence
    random_state=42,    # For reproducibility
    solver='lbfgs',     # Efficient solver for small-medium datasets
    C=1.0               # Regularization strength (inverse)
)

# Train the model on scaled training data
model.fit(X_train_scaled, y_train)
print("Logistic Regression model trained successfully!")

# ============================================================
# Step 8: Make Predictions
# ============================================================
print("\n" + "=" * 60)
print("PREDICTIONS")
print("=" * 60)

# Predict on test set
y_pred = model.predict(X_test_scaled)

# Predict probabilities for additional analysis
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

print(f"Sample predictions (first 10): {y_pred[:10]}")
print(f"Sample actual values (first 10): {y_test.values[:10]}")

# ============================================================
# Step 9: Evaluate the Model
# ============================================================
print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

# Calculate accuracy score
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy Score: {accuracy:.4f} ({accuracy * 100:.2f}%)")

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)
print(f"\nConfusion Matrix:")
print(cm)
print(f"\nInterpretation:")
print(f"  True Negatives (TN):  {cm[0][0]} - Correctly predicted NO flood")
print(f"  False Positives (FP): {cm[0][1]} - Incorrectly predicted FLOOD")
print(f"  False Negatives (FN): {cm[1][0]} - Incorrectly predicted NO flood")
print(f"  True Positives (TP):  {cm[1][1]} - Correctly predicted FLOOD")

# Generate classification report
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No Flood (0)', 'Flood (1)']))

# ============================================================
# Step 10: Plot Confusion Matrix Heatmap
# ============================================================
print("\n" + "=" * 60)
print("PLOTTING CONFUSION MATRIX")
print("=" * 60)

# Create figure for confusion matrix heatmap
plt.figure(figsize=(8, 6))

# Plot heatmap with annotations
sns.heatmap(
    cm,
    annot=True,           # Show numbers in cells
    fmt='d',              # Integer format
    cmap='Blues',         # Color scheme
    xticklabels=['No Flood (0)', 'Flood (1)'],
    yticklabels=['No Flood (0)', 'Flood (1)'],
    linewidths=0.5,
    linecolor='gray'
)

# Add labels and title
plt.title('Confusion Matrix - Logistic Regression\nFlood Occurrence Prediction',
          fontsize=14, fontweight='bold', pad=20)
plt.ylabel('Actual Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()

# Save the plot
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()
print("Confusion matrix heatmap saved as 'confusion_matrix.png'")

# ============================================================
# Step 11: Additional Analysis - Feature Coefficients
# ============================================================
print("\n" + "=" * 60)
print("FEATURE IMPORTANCE (COEFFICIENTS)")
print("=" * 60)

# Extract and display feature coefficients
feature_names = X.columns.tolist()
coefficients = model.coef_[0]

# Create a DataFrame for better visualization
coef_df = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': coefficients,
    'Abs_Coefficient': np.abs(coefficients)
}).sort_values('Abs_Coefficient', ascending=False)

print(coef_df.to_string(index=False))

# Plot feature coefficients
plt.figure(figsize=(10, 6))
colors = ['green' if c > 0 else 'red' for c in coef_df['Coefficient']]
plt.barh(coef_df['Feature'], coef_df['Coefficient'], color=colors, alpha=0.7, edgecolor='black')
plt.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
plt.title('Logistic Regression Coefficients\n(Green: Positive Impact, Red: Negative Impact)',
          fontsize=13, fontweight='bold')
plt.xlabel('Coefficient Value', fontsize=11)
plt.ylabel('Features', fontsize=11)
plt.tight_layout()
plt.savefig('feature_coefficients.png', dpi=150, bbox_inches='tight')
plt.show()
print("Feature coefficients plot saved as 'feature_coefficients.png'")

# ============================================================
# Step 12: Model Summary
# ============================================================
print("\n" + "=" * 60)
print("MODEL SUMMARY")
print("=" * 60)
print(f"Model: Logistic Regression")
print(f"Solver: {model.solver}")
print(f"Regularization (C): {model.C}")
print(f"Max Iterations: {model.max_iter}")
print(f"Converged in {model.n_iter_[0]} iterations")
print(f"\nFinal Accuracy: {accuracy * 100:.2f}%")
print(f"Intercept: {model.intercept_[0]:.4f}")
print("=" * 60)
print("Training Complete!")