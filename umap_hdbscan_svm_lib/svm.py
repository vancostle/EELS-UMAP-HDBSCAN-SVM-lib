import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import cosine_similarity

def train_and_test_svm_model(samples, labels, kernel, C=1., gamma=None, coef0=None, test_size=0.35, cv=10, probability=True):
    """
    Train and evaluate a spectral classifier.

    This function splits the data into train/test sets, performs cross-validation on
    the training subset, fits the selected model (SVC variants or SGD), prints CV
    and test accuracy, and returns the trained estimator.

    Parameters
    ----------
    samples : np.ndarray
        Spectra matrix with shape (n_samples, n_features).
    labels : np.ndarray
        Class labels with shape (n_samples,).
    kernel : str
        One of: 'rbf', 'linear', 'sigmoid', 'sdg', 'cosine'.
    C, gamma, coef0 : float or None
        Model hyperparameters (used depending on the kernel).
    test_size : float
        Fraction reserved for the test split.
    cv : int
        Number of cross-validation folds.
    probability : bool
        Enables probability estimates for SVC models.

    Returns
    -------
    model
        Fitted classifier.
    """
    allowed_kernels = ['rbf', 'linear', 'sigmoid', 'sdg', 'cosine']
    if kernel not in allowed_kernels:
        raise ValueError(f"kernel must be one of {allowed_kernels}")
    
    x_train, x_test, y_train, y_test = train_test_split(samples, labels, test_size=test_size)
    
    if kernel == 'rbf':
        model = SVC(C=C, kernel=kernel, gamma=gamma, probability=probability, decision_function_shape='ovr', class_weight='balanced')    
    elif kernel == 'linear':
        model = SVC(C=C, kernel=kernel, probability=probability, decision_function_shape='ovr', class_weight='balanced')
    elif kernel == 'sigmoid':
        model = SVC(C=C, kernel=kernel, gamma=gamma, coef0=coef0, probability=probability, decision_function_shape='ovr', class_weight='balanced')
    elif kernel == 'sdg':
        model = SGDClassifier(class_weight='balanced')
    elif kernel == 'cosine': 
        model = SVC(C=C, kernel=cosine_similarity, probability=probability, decision_function_shape='ovr', class_weight='balanced')
    else: 
        model = SVC(C=C, kernel=kernel, probability=probability, decision_function_shape='ovr', class_weight='balanced')
    
    # Cross-validation is computed on the training split.
    cv_scores = cross_val_score(model, x_train, y_train, cv=cv)
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean cross-validation score: {np.mean(cv_scores)}")

    # Fit the selected classifier.
    model.fit(x_train, y_train)

    # Evaluate on the held-out test split.
    y_pred = model.predict(x_test)

    # Report test accuracy.
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Test-set accuracy: {accuracy}")

    return model