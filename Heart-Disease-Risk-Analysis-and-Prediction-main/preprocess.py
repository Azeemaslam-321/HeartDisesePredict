import pandas as pd

# Load dataset
df = pd.read_csv("heart_disease.csv")

print("✅ Original Data Loaded Successfully")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nMissing Values per Column:")
print(df.isnull().sum())

# --- Step 1: Handle Missing Values ---
df = df.dropna()   # or you can use df.fillna(df.mean()) if needed

# --- Step 2: Rename Columns (if they contain spaces or symbols) ---
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

# --- Step 3: Encode Categorical Variables ---
# Identify and convert object columns
for col in df.select_dtypes(include=['object']).columns:
    df[col] = df[col].astype('category').cat.codes

print("\n✅ Cleaned Data Sample:")
print(df.head())

# --- Step 4: Save Preprocessed Dataset ---
df.to_csv("heart.csv", index=False)
print("\n💾 Saved cleaned file as 'heart.csv' (ready for Streamlit app).")