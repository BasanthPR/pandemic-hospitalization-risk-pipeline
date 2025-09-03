import pandas as pd
from matplotlib import pyplot as plt

df= pd.read_csv('cdc_covid_data.csv')

plt.figure(figsize=(6,4))

#BAr plot with all the values of hosp_yn
df['hosp_yn'].value_counts().plot(kind='bar')
plt.title('Hospitalization Status Distribution')
plt.xlabel('Hospitalization Status')
plt.ylabel('Count')
plt.show()

#Bar plot with yes and no values of hosp_yn
df['hosp_yn'].isin(['Yes','No']).value_counts().plot(kind='bar')
plt.title('Hospitalization Status Distribution')
plt.xlabel('Hospitalization Status')
plt.ylabel('Count')
plt.xticks(ticks=[0, 1], labels=['No', 'Yes'], rotation=0)
plt.show()
plt.savefig('hospitalization_status_distribution_with_yes_no_values.png')



