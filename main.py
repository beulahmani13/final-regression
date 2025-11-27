import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

def run_models(df, target='y', threshold=0.95):
    X=df.drop(columns=[target]); y=df[target]

    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

    mlr=LinearRegression().fit(X_train,y_train)
    mlr_pred=mlr.predict(X_test)

    scaler=StandardScaler()
    X_train_s=scaler.fit_transform(X_train)
    X_test_s=scaler.transform(X_test)

    pca=PCA().fit(X_train_s)
    cum=pca.explained_variance_ratio_.cumsum()
    k=next(i+1 for i,v in enumerate(cum) if v>=threshold)

    X_train_k=pca.transform(X_train_s)[:,:k]
    X_test_k=pca.transform(X_test_s)[:,:k]

    pcr=LinearRegression().fit(X_train_k,y_train)
    pcr_pred=pcr.predict(X_test_k)

    return {
        "k":k,
        "cumulative_variance":cum.tolist(),
        "MLR_R2":r2_score(y_test,mlr_pred),
        "MLR_MSE":mean_squared_error(y_test,mlr_pred),
        "PCR_R2":r2_score(y_test,pcr_pred),
        "PCR_MSE":mean_squared_error(y_test,pcr_pred)
    }
