"""loads iris dataset from scikit learn"""

import pandas as pd
from sklearn.datasets import load_iris


IRIS = load_iris()


def data_loader() -> pd.DataFrame:
    """method to load iris data"""

    feature_names = IRIS['feature_names']
    data = IRIS['data']
    target = IRIS['target']
    df = pd.DataFrame(data=data, columns=feature_names)
    df['target'] = target
    df['target'] = df['target'].replace({0:'setosa', 1:'versicolor', 2:'virginica'})
    return df
