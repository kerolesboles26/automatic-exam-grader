"""
classifiers.py — المصنفات الإضافية القابلة للحفظ والتحميل عبر joblib
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA


class GaussianBayesClassifier(BaseEstimator, ClassifierMixin):
    """
    Full-Covariance Multivariate Gaussian Bayes Classifier (MAP).
    يختلف رياضيًا عن Naive Bayes (مصفوفة تباين قطرية مستقلة) وعن LDA (مصفوفة تباين مشتركة)،
    حيث يقدّر مصفوفة تباين كاملة خاصة بكل فئة مع انتظام (Shrinkage Regularization) داخل فضاء PCA.
    """

    def __init__(self, n_components=64, reg=0.05):
        self.n_components = n_components
        self.reg = reg

    def fit(self, X, y):
        n_comp = min(self.n_components, X.shape[0], X.shape[1])
        self.pca_ = PCA(n_components=n_comp, random_state=42)
        Z = self.pca_.fit_transform(X)
        self.classes_ = np.unique(y)
        d = Z.shape[1]
        self.means_ = []
        self.inv_covs_ = []
        self.log_dets_ = []
        self.log_priors_ = []
        for c in self.classes_:
            Zc = Z[y == c]
            self.log_priors_.append(float(np.log(len(Zc) / len(Z))))
            mu = Zc.mean(axis=0)
            cov = np.cov(Zc, rowvar=False)
            tr = float(np.trace(cov)) / d
            cov_reg = (1.0 - self.reg) * cov + self.reg * tr * np.eye(d)
            _, logdet = np.linalg.slogdet(cov_reg)
            self.means_.append(mu)
            self.inv_covs_.append(np.linalg.inv(cov_reg))
            self.log_dets_.append(float(logdet))
        return self

    def _log_posteriors(self, X):
        Z = self.pca_.transform(X)
        scores = []
        for lp, mu, icov, ld in zip(self.log_priors_, self.means_, self.inv_covs_, self.log_dets_):
            diff = Z - mu
            maha = np.sum((diff @ icov) * diff, axis=1)
            scores.append(lp - 0.5 * (ld + maha))
        return np.column_stack(scores)

    def predict_proba(self, X):
        lp = self._log_posteriors(X)
        lp = lp - lp.max(axis=1, keepdims=True)
        exp_lp = np.exp(lp)
        return exp_lp / exp_lp.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self._log_posteriors(X).argmax(axis=1)]
