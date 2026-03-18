import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# 1. Load the dataset 
# Tip: Keep the Movies.csv in the same folder as this script
try:
    df = pd.read_csv('Movies.csv')
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print("Please ensure 'Movies.csv' is in the project folder.")

# 2. Data Cleaning - Converting 'Adjusted costs' to numeric [cite: 150]
df["Adjusted costs"] = df["Adjusted costs"].replace('[\$, ]', '', regex=True).astype(float)
df['Year'] = df['Year'].astype(int)

# 3. Visualization - Line of Best Fit [cite: 150]
plt.figure(figsize=(10, 6))
sb.lmplot(x='Year', y='Adjusted costs', data=df)
plt.title("Movie Production Costs Over Time with Line of Best Fit")
plt.savefig('cost_trend_chart.png') # Saves the chart for your README
plt.show()

# 4. Linear Regression Model [cite: 151, 152]
X = df[['Year']] 
y = df['Adjusted costs']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

# Predict for the next 5 years [cite: 152]
years_to_predict = pd.DataFrame([2023, 2024, 2025, 2026, 2027], columns=['Year'])
predictions = model.predict(years_to_predict)

print("\nPredicted Average Costs:")
for year, cost in zip(years_to_predict['Year'], predictions):
    print(f"Year {year}: ${cost:,.2f}")
