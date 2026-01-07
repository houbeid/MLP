import pandas as pd
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv("data.csv", header=None)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
split_index = int(0.8 * len(df))
train_df = df[:split_index]
x = train_df.drop(1, axis=1)
corr = x.corr()

plt.figure(figsize=(14, 10))
sns.heatmap(corr, cmap="coolwarm", center=0)
plt.title("Matrice de corrélation des features")
plt.show()
# scaler = StandardScaler()
# y = train_df[1]
# x = train_df.drop(1, axis=1)
# x = scaler.fit_transform(x)
# y = pd.get_dummies(y, drop_first=True)
# print(x)
