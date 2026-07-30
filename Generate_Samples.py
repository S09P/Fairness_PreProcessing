import numpy as np
import random
import pandas as pd

# Learner
from sklearn.neighbors import NearestNeighbors as NN



import numpy as np
import random
import scipy.stats as stats

def mahalanobis_distance(x, data):
    import numpy as np

    # If data is a DataFrame, keep only numeric columns
    if hasattr(data, "select_dtypes"):
        data_num = data.select_dtypes(include=[np.number])
        x = np.array(x[data_num.columns], dtype=float)
        data = data_num.values
    else:
        data = np.array(data, dtype=float)
        x = np.array(x, dtype=float)

    mu = np.mean(data, axis=0)
    cov = np.cov(data, rowvar=False)

    # regularize covariance to avoid singularity
    cov += np.eye(cov.shape[0]) * 1e-6

    inv_cov = np.linalg.pinv(cov)   # safe inverse
    diff = x - mu
    md = np.sqrt(diff.T @ inv_cov @ diff)
    return md



def get_ngbr(df, knn):
    # threshold for outlier detection
    df_dim = df.shape[1]
    chi_sq_threshold = stats.chi2.ppf(0.95, df_dim)  # 95% confidence

    while True:
        # pick random parent
        rand_sample_idx = random.randint(0, df.shape[0] - 1)
        parent_candidate = df.iloc[rand_sample_idx]

        # mahalanobis distance check
        md = mahalanobis_distance(parent_candidate.values, df.values)

        if md**2 <= chi_sq_threshold:
            # not an outlier → accept this parent
            break
        # else: keep looping until we find a good parent

    # KNN neighbours (after parent is validated)
    distance, ngbr = knn.kneighbors(parent_candidate.values.reshape(1,-1),3,return_distance=True)
    candidate_1 = df.iloc[ngbr[0][1]]
    candidate_2 = df.iloc[ngbr[0][2]]

    return distance, parent_candidate, candidate_1, candidate_2

def generate_samples(no_of_samples,df,df_name,protected_attribute):

    #--------------------------------------------------------------------------------------------------
    #Calling function to find the KNN
    total_data = df.values.tolist()
    knn = NN(n_neighbors=5,algorithm='auto').fit(df)

    column_name=df.columns.tolist()
    #added by own
    #new_candidate_df=pd.DataFrame(columns=column_name)
    #added by own  end

    #--------------------------------------------------------------------------------------------------------------
    #Logic to create synthetic data

    for _ in range(no_of_samples):


        distance,parent_candidate, child_candidate_1, child_candidate_2 = get_ngbr(df, knn)
        mutant = []
        for key,value in parent_candidate.items():
            #x1=distance[0][0]
            x1=distance[0][1]
            x2=distance[0][2]
            x3=abs(x2-x1)

            if isinstance(parent_candidate[key], (bool, str)):
                if x1 <=x3:
                    mutant.append(np.random.choice([parent_candidate[key], child_candidate_1[key]]))
                else:
                    mutant.append(np.random.choice([child_candidate_1[key], child_candidate_2[key]]))
            else:
                if x1 <= x3:
                    mutant.append(0.6*parent_candidate[key] + 0.25 * child_candidate_1[key] + 0.15*child_candidate_2[key])
                else:
                     mutant.append((x3*parent_candidate[key])/(x1+x3) + (x1*child_candidate_1[key])/(x1+x3))
        total_data.append(mutant)

    final_df = pd.DataFrame(total_data)
    #--------------------------------------------------------------------------------------------------------------
    #Rename dataframe columns
    final_df=final_df.set_axis(column_name, axis=1)

    return final_df
