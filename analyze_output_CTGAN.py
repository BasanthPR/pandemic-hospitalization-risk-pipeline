import pandas as pd
import json
from pathlib import Path
import matplotlib.pyplot as plt


files = list(Path("stream_outputs_ctgan_categorical_1000").rglob("*.json"))
print(f"Found {len(files)} batch files.")

dfs = []
for file in files:
    try:
        df = pd.read_json(file, lines=True)
        dfs.append(df)
    except Exception as e:
        print(f"Error reading {file}: {e}")

if not dfs:
    raise ValueError("No valid data found in stream_outputs.")


df_all = pd.concat(dfs, ignore_index=True)

print(f"Loaded {len(df_all)} records.")

print(df_all)
parsed = df_all['value'].apply(json.loads)
df_parsed = pd.json_normalize(parsed)
df_combined = pd.concat([df_parsed, df_all['prediction']], axis=1)

print("\nPrediction Counts:")
print(df_combined['prediction'].value_counts())

# Step 5: Plot prediction imbalance
plt.figure(figsize=(6,4))
df_combined['prediction'].value_counts().sort_index().plot(kind='bar', color=['skyblue', 'orange'])
plt.title("Prediction Distribution (0 = No Risk, 1 = High Risk)")
plt.xlabel("Prediction")
plt.ylabel("Count")
plt.xticks([0, 1], ["No Risk", "High Risk"], rotation=0)
plt.grid(axis='y')
plt.tight_layout()
plt.savefig("prediction_distribution_CTGAN_1000.png")
plt.show()

