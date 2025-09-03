import pandas as pd
from pybloom_live import BloomFilter
import joblib
import pickle

# Load dataset
df = pd.read_csv('cdc_covid_data.csv')

# Keep only positively labeled (hospitalized) rows with complete info
df = df[df['hosp_yn'] == 'Yes']
df = df[
    df['sex'].notna() &
    df['age_group'].notna() &
    df['race_ethnicity_combined'].notna() &
    df['medcond_yn'].isin(['Yes', 'No'])
]

# Select relevant columns
df = df[['sex', 'age_group', 'race_ethnicity_combined', 'medcond_yn']]

# Load encoders
encoders = joblib.load('label_encoders.pkl')

# Apply label encoding
for col in df.columns:
    if col in encoders:
        df[col] = encoders[col].transform(df[col])
    else:
        raise ValueError(f"Encoder for column {col} not found!")

# Initialize Bloom filter
bloomfilter = BloomFilter(capacity=1300000, error_rate=0.01)

# Create key from encoded values and add to Bloom filter
def generate_key(row):
    return f"{row['sex']}_{row['age_group']}_{row['race_ethnicity_combined']}_{row['medcond_yn']}"

for _, row in df.iterrows():
    bloomfilter.add(generate_key(row))

# Save trained Bloom filter
with open("covid_bloom_filter_encoded.pkl", "wb") as f:
    pickle.dump(bloomfilter, f)

print("✅ Bloom filter trained with label-encoded data and saved as covid_bloom_filter_encoded.pkl!")
