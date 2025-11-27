# PCR vs MLR Final Project

## Data Generation
We create a synthetic dataset with explicit multicollinearity:
- Feature2 = 2×Feature1 + noise
- Feature3 = 2×Feature1 + noise

## PCA Component Selection
k is chosen as the smallest number of components whose cumulative explained variance ≥ 95%.

Example justification:
'We selected k=2 because the first two components captured over 95% of total variance.'

## Model Comparison
MLR is trained on original X.
PCR is trained on X_k.

You must discuss:
- PCR vs MLR R² values
- PCR vs MLR MSE
