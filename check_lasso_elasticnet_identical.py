"""Compare LASSO-Cox and elastic-net coefficients on the same training data.

The archived CPTAC C-index was 0.7263487099296325 for both models.
Equal concordance does not establish equal coefficients or predictions.
Use the TCGA training arrays loaded by benchmark_final.py to examine the
fitted regularization paths, coefficients and selected path endpoints.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxnetSurvivalAnalysis


def compare_lasso_elasticnet(X_train, y_train):
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)

    lasso = CoxnetSurvivalAnalysis(l1_ratio=1.0, alpha_min_ratio=0.01, max_iter=100000)
    elasticnet = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, max_iter=100000)

    lasso.fit(X_train_s, y_train)
    elasticnet.fit(X_train_s, y_train)

    lasso_coef = lasso.coef_[:, -1]
    en_coef = elasticnet.coef_[:, -1]

    print(f"LASSO alphas computed:      {len(lasso.alphas_)}")
    print(f"ElasticNet alphas computed: {len(elasticnet.alphas_)}")
    print(f"LASSO final alpha:          {lasso.alphas_[-1]:.6e}")
    print(f"ElasticNet final alpha:     {elasticnet.alphas_[-1]:.6e}")
    print()
    print(f"LASSO non-zero coefs:       {(lasso_coef != 0).sum()}")
    print(f"ElasticNet non-zero coefs:  {(en_coef != 0).sum()}")
    print()
    max_diff = np.abs(lasso_coef - en_coef).max()
    print(f"Max |coef difference|:      {max_diff:.10f}")

    if max_diff < 1e-8:
        print("\n=> COEFFICIENTS ARE IDENTICAL. LASSO and ElasticNet converged to the")
        print("   same solution -- likely because alpha_min_ratio=0.01 makes both")
        print("   paths terminate at a point where the l1_ratio difference (1.0 vs")
        print("   0.5) doesn't change which alpha is selected as 'last'. This means")
        print("   your ElasticNet result in the manuscript is NOT actually testing")
        print("   a different penalty mix right now.")
        print()
        print("   FIX: don't rely on coef_[:, -1] (last point on an auto-generated")
        print("   path) to represent 'the' ElasticNet model. Either:")
        print("   (a) explicitly fit at a fixed, matched alpha grid for both models, or")
        print("   (b) use cross-validated alpha selection so each model picks its own")
        print("       best-fitting alpha rather than an arbitrary path endpoint.")
    else:
        print("\n=> Coefficients differ -- LASSO and ElasticNet are genuinely distinct")
        print("   fits. The identical CPTAC C-index may then be coincidental (C-index")
        print("   is rank-based, so different coefficients can still produce identical")
        print("   patient rankings on a small n=93 cohort). Worth reporting but not")
        print("   necessarily a bug.")


if __name__ == "__main__":
    print("Import X_tcga, y_tcga from your loaded benchmark data and call:")
    print("  compare_lasso_elasticnet(X_tcga, y_tcga)")
