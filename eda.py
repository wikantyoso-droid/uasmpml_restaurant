import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("restaurant_menu_optimization_data.csv")

# Info awal dataset
print(df.head())
print(df.info())
print(df.describe())

# Histogram harga
sns.histplot(df['Price'], kde=True)
plt.title('Distribusi Harga Menu')
plt.show()

# Boxplot harga
sns.boxplot(x='MenuCategory', y='Price', data=df)
plt.xticks(rotation=45)
plt.title('Harga Berdasarkan Kategori Menu')
plt.show()

# Distribusi target Profitability
sns.countplot(x='Profitability', data=df)
plt.title('Distribusi Profitability')
plt.show()
