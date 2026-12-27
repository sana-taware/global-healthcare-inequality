
# Beyond Income
### Modeling Global Healthcare Accessibility Through Economic Inequality

**Author:** Sana Taware  
**Project Type:** Independent Economic Research

## Project Overview

This project examines the relationship between income inequality and healthcare service coverage across 80 countries. Using economic data analysis, machine learning, and interactive data visualization, this study explores whether national income classification improves healthcare coverage predictions beyond income inequality alone.

## Research Question

How does the relationship between income inequality and healthcare service coverage vary across national income groups, and does incorporating national income classification improve predictive accuracy?

## Methodology

- Collected Gini index, UHC Service Coverage Index, and national income classification data from the World Bank.
- Cleaned and merged datasets using Python and Pandas.
- Conducted Pearson correlation analysis across three income groups.
- Developed two linear regression models using an 80/20 train-test split.
- Evaluated model performance using Mean Absolute Error and R-squared.
- Developed an interactive Tableau dashboard to show research findings.

## Key Findings

| Income Group | Average Gini | Average UHC | Correlation |
|---|---:|---:|---:|
| High Income | 32.84 | 82.54 | -0.084 |
| Middle Income | 36.88 | 69.69 | 0.144 |
| Low Income | 35.76 | 37.57 | 0.030 |

Income inequality demonstrated a weak linear relationship with healthcare service coverage across all three income groups.

## Machine Learning Results

| Model | MAE | R-squared |
|---|---:|---:|
| Gini Only | 12.81 | -0.013 |
| Gini + Income Group | 6.50 | 0.712 |

Incorporating national income classification reduced prediction error by **49.31%** on the held-out test set of 16 countries.

## Interactive Dashboard

[View the Tableau Dashboard](https://public.tableau.com/app/profile/sana.taware/viz/BeyondIncomeModelingGlobalHealthcareAccessibilityThroughEconomicInequality/BeyondIncome)

The dashboard includes five visualizations examining economic inequality, healthcare coverage, geographical disparities, and predictive model performance.

## Technical Skills

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Tableau
- Git and GitHub
- Statistical Analysis
- Predictive Modeling
- Data Visualization

## Research Limitations

This study is limited by its sample size and data based off a single year. National income classifications may be different from their historical 2021 classifications. National healthcare coverage also doesn't directly measure individual healthcare accessibility or affordability. The findings demonstrate associations rather than causation.

## Conclusion

The findings highlight the limitations of relying on income inequality alone to predict national healthcare coverage and establish a foundation for a multidimensional approach to understanding global healthcare disparities.

## Data Sources

- [World Bank — Gini Index](https://data.worldbank.org/indicator/SI.POV.GINI)
- [World Bank — UHC Service Coverage Index](https://data.worldbank.org/indicator/SH.UHC.SCI)
- [World Bank — Country and Lending Groups](https://datahelpdesk.worldbank.org/knowledgebase/articles/906519)
