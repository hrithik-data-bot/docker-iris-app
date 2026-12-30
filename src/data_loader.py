"""loads iris dataset from scikit learn"""

import pandas as pd
from sklearn.datasets import load_iris


IRIS = load_iris()


def data_loader() -> pd.DataFrame:
    """method to load iris data"""

    feature_names = IRIS['feature_names']
    print(f"Features Name:- {feature_names}\n")
    data = IRIS['data']
    
    target = IRIS['target']
    print(f"Target Names:- {target}\n")
    
    df = pd.DataFrame(data=data, columns=feature_names)
    df['target'] = target
    df['target'] = df['target'].replace({0:'setosa', 1:'versicolor', 2:'virginica'})
    print(f"Complete Data:- \n{df}")
    return df
