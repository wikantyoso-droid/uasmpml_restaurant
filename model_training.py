import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pickle

# =========================================
# Tahap 1: Load Dataset
# =========================================
df = pd.read_csv("restaurant_menu_optimization_data.csv")
print("Dataset Shape:", df.shape)

# =========================================
# Tahap 2: Preprocessing
# =========================================
# Hapus missing values
df = df.dropna()

# Encode target Profitability (ordinal: Low < Medium < High)
ordinal_enc = OrdinalEncoder(categories=[['Low', 'Medium', 'High']])
df['Profitability'] = ordinal_enc.fit_transform(df[['Profitability']])

# One-Hot Encoding untuk MenuCategory
ohe = OneHotEncoder(drop='first', sparse_output=False)
menu_cat_encoded = ohe.fit_transform(df[['MenuCategory']])
menu_cat_df = pd.DataFrame(menu_cat_encoded, columns=ohe.get_feature_names_out(['MenuCategory']))

# Gabungkan fitur Price + MenuCategory
X = pd.concat([df[['Price']].reset_index(drop=True), menu_cat_df.reset_index(drop=True)], axis=1)
y = df['Profitability']

# Standarisasi Price
scaler = StandardScaler()
X[['Price']] = scaler.fit_transform(X[['Price']])

# Split data 80:20
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# =========================================
# Tahap 3: Training & Evaluasi Model
# =========================================
models = {
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "DecisionTree": DecisionTreeClassifier(),
    "RandomForest": RandomForestClassifier()
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, average='weighted', zero_division=0)
    rec = recall_score(y_test, preds, average='weighted', zero_division=0)
    f1 = f1_score(y_test, preds, average='weighted', zero_division=0)
    results.append([name, acc, prec, rec, f1])

    print(f"\nModel: {name}")
    print("Accuracy:", acc)
    print("Precision:", prec)
    print("Recall:", rec)
    print("F1-Score:", f1)
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))

results_df = pd.DataFrame(results, columns=['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score'])
print("\nHasil Perbandingan Model:\n", results_df)

# =========================================
# Tahap 4: Simpan Model Terbaik
# =========================================
best_model = RandomForestClassifier()
best_model.fit(X_train, y_train)

pickle.dump(best_model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(ohe, open("ohe.pkl", "wb"))
pickle.dump(ordinal_enc, open("ordinal_enc.pkl", "wb"))

print("\nModel terbaik berhasil disimpan!")