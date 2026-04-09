import pandas as pd
import numpy as np
from scipy.optimize import linprog
import statsmodels.api as sm
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import time
from concurrent.futures import as_completed
import os



### find factors ###
def find_factors(train, delta):
    X = train.drop(columns=['Diagnosis']).values
    y1 = train['Diagnosis'].values

    # remove variables with zero standard deviation
    stds = X.std(axis=0)
    nonzero_std_mask = stds > 0
    X = X[:, nonzero_std_mask]

    # convert to DataFrame for better readability
    X = pd.DataFrame(X, columns=train.columns[train.columns != 'Diagnosis'])
    y1 = pd.Series(y1, name='Diagnosis')

    # standardize X and y
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    y = (y1 - y1.mean()) 

    # linear programming setup

    k = X.shape[1]
    c = pd.Series([1]*k + [0]*k)
    # Objective function coefficients
    mat_1 = pd.concat([X.T @ X, - X.T @ X],axis=1, ignore_index=True)
    diag = pd.concat([pd.DataFrame(np.eye(k)) * 2 , -pd.DataFrame(np.eye(k))], axis=1, ignore_index=True)
    mat_2 = pd.DataFrame(np.eye( 2 * k ))
    # Concatenate matrices to form the final matrix A
    A = pd.concat([mat_1, -mat_1, diag, mat_2], axis=0, ignore_index=True)
    b = pd.concat([
        -X.T @ y - delta,
        X.T @ y - delta,
        pd.Series([0]*k),
        pd.Series([0]*2*k)
        
    ], axis=0, ignore_index=True)

    x_bounds = [(None,None) for i in range(2*k)]  
    res = linprog(c, A_ub=-A, b_ub=-b,bounds=x_bounds, method='highs')
    sol = pd.Series(res.x, name='Solution')
    #print(sol)
    beta = sol[(k):(2*k)].values - sol[0:k].values
    #print(beta)
    factors = X.columns[beta != 0]
    
    if len(factors) == 0:
        factors = None
    else:
        factors = factors.tolist()
    plot_frame = pd.DataFrame({
        "factor": X.columns,
        "beta": beta,
        "delta": delta})
    
    return {"factors":factors, "plot_frame" : plot_frame,'beta':beta}




## model to performance evaluation
### input : train , test, factors_list
def model_performance(train, test, factors_list):
    train1 = train[["Diagnosis"] + factors_list]
    test1 = test[["Diagnosis"] + factors_list]

    train_y = pd.Series(train1['Diagnosis'].values, name='Diagnosis').to_numpy()
    train_X = train1.drop(columns="Diagnosis").to_numpy()- np.mean(train1.drop(columns="Diagnosis").to_numpy(), axis=0)
    test_y = pd.Series(test1['Diagnosis'].values, name='Diagnosis').to_numpy()
    test_X = test1.drop(columns="Diagnosis").to_numpy()- np.mean(test1.drop(columns="Diagnosis").to_numpy(), axis=0)
    pca = PCA()
    X_pca = pca.fit_transform(train_X)
    explained_var_ratio = pca.explained_variance_ratio_
    cum_var_ratio = np.cumsum(explained_var_ratio)
    n_components_80 = np.argmax(cum_var_ratio >= 0.8) + 1
    X_train_pca_selected = X_pca[:, :n_components_80]
    model = sm.GLM( train_y , sm.add_constant(X_train_pca_selected) , family=sm.families.Binomial()).fit()
    #model = LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', max_iter=1000).fit(sm.add_constant(X_train_pca_selected), train_y)
    X_test_pca_selected = pca.transform(test_X)[:, :n_components_80]
    y_pred = model.predict(sm.add_constant(X_test_pca_selected ))
    auc = roc_auc_score(test_y, y_pred)
    return auc

def compute_auc_for_one_fold_delta(train, fold, i, delta):
    train_idx, test_idx = fold
    train_fold = train.iloc[train_idx]
    test_fold = train.iloc[test_idx]
    
    factor_list = find_factors(train_fold, delta)["factors"]
    
    if factor_list is not None:
        auc = model_performance(train_fold, test_fold, factor_list)
    else:
        auc = 0.5
    return (i, delta, auc)


### main ###
def main(data):
    train = data

    delta0 = max(abs((((train.iloc[:, 1:] - train.iloc[:, 1:].mean())/train.iloc[:, 1:].std(axis=0)).T) @ (train.iloc[:, 0] - train.iloc[:, 0].mean())))
    deltas = np.linspace(0, delta0, 15)

    #creat cross-validation folds
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=22)
    folds = []
    for train_index, test_index in skf.split(train.iloc[:,1:], train['Diagnosis']):
        folds.append((train_index, test_index))
    k = train.iloc[:, 1:].shape[1]
    
    
     
    results = []
    with ProcessPoolExecutor() as executor:
        futures = []
        for i, fold in enumerate(folds):
            for delta in deltas:
                futures.append(executor.submit(compute_auc_for_one_fold_delta, train, fold, i, delta))

        for future in futures:
            results.append(future.result())
    auc_df = pd.DataFrame(index=deltas, columns=range(len(folds)))

    for i, delta, auc in results:
        auc_df.loc[delta, i] = auc

    auc_df = auc_df.astype(float)

    k = train.shape[1]
    #max_auc_index = auc_df.mean(axis=1).idxmax()
    max_auc_index = auc_df.mean(axis=1).values.argmax()
    delta_star = deltas[max_auc_index]
    while len(find_factors(train, delta_star)["factors"]) > k/4:
        max_auc_index += 1
        if max_auc_index >= len(deltas):
            break
        delta_star = deltas[max_auc_index]

    plot_df = pd.DataFrame()
    factors_for_each_delta = []
    
    plot_df = pd.DataFrame()
    factors_for_each_delta = []

    with ProcessPoolExecutor() as executor:
        future_to_delta = {executor.submit(find_factors, train, delta): delta for delta in deltas}
        
        for future in as_completed(future_to_delta):
            delta = future_to_delta[future]
            result = future.result()
            
            if result["plot_frame"] is not None and not result["plot_frame"].empty:
                plot_df = pd.concat([plot_df, result["plot_frame"]], ignore_index=True)
            
            factors_for_each_delta.append(result["factors"])



    if max_auc_index >=2 :
        plot_df_selected = plot_df[plot_df['factor'].isin(find_factors(train, deltas[max_auc_index-2])["factors"])]
    return {"factors": find_factors(train, delta_star)["factors"],
            "auc_df": auc_df,
            "plot_df": plot_df,
            "plot_df_selected": plot_df_selected,
            "final_delta_location": max_auc_index,
            "delta_star": delta_star,
            "factors_for_each_delta": factors_for_each_delta}

if __name__ == '__main__':
    import time
    start = time.time()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(base_dir, "test_A.csv")
    train = pd.read_csv(file_path)    
    res = main(train)
    end = time.time()
    print(res['factors'])
    print("執行時間：", end - start, "秒")