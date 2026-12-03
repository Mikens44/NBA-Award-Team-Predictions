import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class DropCorrelatedFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.90):
        self.threshold = threshold
        self.cols_to_drop_ = []

    def fit(self, X, y=None):
        self.cols_to_drop_ = []
        corr_matrix = X.corr().abs()
        upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

        self.cols_to_drop_ = [column for column in upper_tri.columns if any(upper_tri[column] > self.threshold)]
        return self

    def transform(self, X):
        return X.drop(columns=self.cols_to_drop_)
