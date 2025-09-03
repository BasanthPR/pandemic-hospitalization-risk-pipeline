import pandas as pd
from pybloom_live import BloomFilter
import pickle

# Load dataset
df = pd.read_csv('cdc_covid_data.csv')

# Filter only known hospitalized cases
df = df[df['hosp_yn'] == "Yes"]
df = df[
    df['sex'].notna() &
    df['age_group'].notna() &
    df['race_ethnicity_combined'].notna() &
    df['medcond_yn'].isin(['Yes', 'No'])  # Remove Unknown
]

# Initialize Bloom filter
bloomfilter = BloomFilter(capacity=13000000, error_rate=0.01)

# Generate consistent key
def generate_key(row):
    return f"{row['sex']}_{row['age_group']}_{row['race_ethnicity_combined']}_{row['medcond_yn']}"

# Add to Bloom
for _, row in df.iterrows():
    key = generate_key(row)
    bloomfilter.add(key)

# Save Bloom filter
with open("covid_bloom_filter.pkl", "wb") as f:
    pickle.dump(bloomfilter, f)

print("✅ Bloom filter trained and saved!")
