from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
# Tahap 1: Import library & load data
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset (pastikan nama file sesuai)
df = pd.read_csv("restaurant_menu_optimization_data.csv")

# Cek data awal
print(df.head())
print(df.info())

df = df.dropna()

# 2.2 Encoding Target (Profitability)
ordinal_enc = OrdinalEncoder(categories=[['Low', 'Medium', 'High']])
df['Profitability'] = ordinal_enc.fit_transform(df[['Profitability']])

# 2.3 One-Hot Encoding untuk MenuCategory (pakai sparse_output untuk sklearn terbaru)
ohe = OneHotEncoder(drop='first', sparse_output=False)
menu_cat_encoded = ohe.fit_transform(df[['MenuCategory']])
menu_cat_df = pd.DataFrame(menu_cat_encoded, columns=ohe.get_feature_names_out(['MenuCategory']))

# 2.4 Gabungkan fitur
X = pd.concat([df[['Price']].reset_index(drop=True), menu_cat_df.reset_index(drop=True)], axis=1)
y = df['Profitability']

# 2.5 Standardisasi fitur numerik
scaler = StandardScaler()
X[['Price']] = scaler.fit_transform(X[['Price']])

# 2.6 Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print("Train Shape:", X_train.shape)
print("Test Shape:", X_test.shape)