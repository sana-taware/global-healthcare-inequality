import pandas as pd

#load datasets
gini = pd.read_csv("gini.csv", skiprows=4)
healthcare = pd.read_csv("healthcare.csv", skiprows=4)
countries = pd.read_csv("countries.csv")

#check dataset sizes
print("Gini dataset:", gini.shape)
print("Healthcare dataset:", healthcare.shape)
print("Countries dataset:", countries.shape)

#check country classification columns
print(countries.head())

#check data availability by year
for year in ["2019", "2020", "2021", "2022", "2023"]:
    print(
        year,
        "Gini:", gini[year].count(),
        "Healthcare:", healthcare[year].count()
    )

#select relevant columns for 2021
gini_clean = gini[["Country Name", "Country Code", "2021"]].copy()

healthcare_clean = healthcare[["Country Code", "2021"]].copy()

countries_clean = countries[["Country Code", "IncomeGroup"]].copy()

#rename columns
gini_clean = gini_clean.rename(columns={"2021": "Gini"})

healthcare_clean = healthcare_clean.rename(columns={"2021": "UHC"})

#look at cleaned datasets
print(gini_clean.head())
print(healthcare_clean.head())
print(countries_clean.head())

#verify the healthcare indicator
print(healthcare["Indicator Name"].unique())
print(healthcare["Indicator Code"].unique())
print(healthcare_clean["UHC"].describe())

#combine the income inequality and healthcare datas
datanew = pd.merge(gini_clean, healthcare_clean, on="Country Code")

print(datanew.head())

#add country income classifications
datanew = pd.merge(datanew, countries_clean, on="Country Code")

print(datanew.head())

#remove rows with missing data
datanew = datanew.dropna()

print(datanew.head())
print("Number of countries:", len(datanew))

#combine middle income categories
datanew["IncomeGroup"] = datanew["IncomeGroup"].replace("Upper middle income", "Middle income")

datanew["IncomeGroup"] = datanew["IncomeGroup"].replace("Lower middle income", "Middle income")

#count countries in each income group
print(datanew["IncomeGroup"].value_counts())

#calculate average healthcare coverage by income group
print(datanew.groupby("IncomeGroup")["UHC"].mean())

#calculate average income inequality by income group
print(datanew.groupby("IncomeGroup")["Gini"].mean())

#calculate correlation between Gini and UHC
correlation = datanew["Gini"].corr(datanew["UHC"])

print("Correlation:", correlation)

#separate countries by income group
high = datanew[datanew["IncomeGroup"] == "High income"]

middle = datanew[datanew["IncomeGroup"] == "Middle income"]

low = datanew[datanew["IncomeGroup"] == "Low income"]

print(high.head())
print(middle.head())
print(low.head())

#calculate correlation for each income group
high_corr = high["Gini"].corr(high["UHC"])

middle_corr = middle["Gini"].corr(middle["UHC"])

low_corr = low["Gini"].corr(low["UHC"])

#display results
print("High income correlation:", high_corr)
print("Middle income correlation:", middle_corr)
print("Low income correlation:", low_corr)

import matplotlib.pyplot as plt

#create scatter plot by income group
plt.scatter(high["Gini"], high["UHC"], color="blue", label="High income")

plt.scatter(middle["Gini"], middle["UHC"], color="green", label="Middle income")

plt.scatter(low["Gini"], low["UHC"], color="red", label="Low income")

#label the graph
plt.xlabel("Income Inequality (Gini)")
plt.ylabel("Healthcare Coverage (UHC)")
plt.title("Income Inequality vs Healthcare Coverage")

plt.legend()

#save the graph
plt.savefig("scatterplot.png")

from sklearn.linear_model import LinearRegression

#set input and output variables
X = datanew[["Gini"]]
y = datanew["UHC"]

print(X.head())
print(y.head())

from sklearn.model_selection import train_test_split

#split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training countries:", len(X_train))
print("Testing countries:", len(X_test))

#create the linear regression model
model = LinearRegression()

#train the model
model.fit(X_train, y_train)

print("Slope:", model.coef_)
print("Intercept:", model.intercept_)

#predict healthcare coverage
predictions = model.predict(X_test)

print("Predicted UHC:")
print(predictions)

print("Actual UHC:")
print(y_test)

from sklearn.metrics import mean_absolute_error, r2_score

#evaluate model performance
mae = mean_absolute_error(y_test, predictions)

r2 = r2_score(y_test, predictions)

print("Mean Absolute Error:", mae)
print("R-squared:", r2)

#convert income groups into numerical columns
income_data = pd.get_dummies(datanew["IncomeGroup"], dtype=int)

print(income_data.head())

#combine Gini and income classification
X2 = pd.concat([X, income_data], axis=1)

print(X2.head())

#split data for the second model
X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y, test_size=0.2, random_state=42
)

print("Model 2 training countries:", len(X2_train))
print("Model 2 testing countries:", len(X2_test))

#create the second model
model2 = LinearRegression()

#train the second model
model2.fit(X2_train, y2_train)

#predict healthcare coverage
predictions2 = model2.predict(X2_test)

print("Model 2 predictions:")
print(predictions2)

#evaluate the second model
mae2 = mean_absolute_error(y2_test, predictions2)

r2_2 = r2_score(y2_test, predictions2)

print("Model 2 Mean Absolute Error:", mae2)
print("Model 2 R-squared:", r2_2)

#export cleaned dataset to Tableau
datanew.to_csv("cleaned_data.csv", index=False)

# Create model comparison dataset
results = pd.DataFrame({
    "Model": ["Gini Only", "Gini + Income Group"],
    "MAE": [mae, mae2],
    "R2": [r2, r2_2]
})

#export results to Tableau
results.to_csv("model_results.csv", index=False)

print(results)