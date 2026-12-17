import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("cleaned_steel.csv")

print(df[["YS", "UTS"]].describe())

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

sns.histplot(df["YS"], bins=30, kde=True, ax=ax[0])
ax[0].set_title("Yield Strength Distribution")
ax[0].set_xlabel("Yield Strength (MPa)")

sns.histplot(df["UTS"], bins=30, kde=True, ax=ax[1])
ax[1].set_title("Tensile Strength Distribution")
ax[1].set_xlabel("Tensile Strength (MPa)")

plt.tight_layout()
plt.savefig("strength_distribution.png", dpi=300)
plt.show()

features = [
    "Al", "Cu", "Mn", "N", "Ni", "Ti",
    "S", "Fe", "Zr", "P", "Si", "V",
    "Mo", "Co", "C", "Nb", "B", "Cr"
]

correlation = df[features + ["YS", "UTS"]].corr()

plt.figure(figsize=(16, 12))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    center=0
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=300)
plt.show()