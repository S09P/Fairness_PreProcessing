def situation(clf, X_train, y_train, keyword):
    X_flip = X_train.copy()
    X_flip[keyword] = np.where(X_flip[keyword] == 1, 0, 1)

    a = np.array(clf.predict(X_train))
    b = np.array(clf.predict(X_flip))

    same = (a == b)
    same = [1 if each else 0 for each in same]

    X_train["same"] = same
    X_train["y"] = y_train

    X_rest = X_train[X_train["same"] == 1]
    y_rest = X_rest["y"]
    X_rest = X_rest.drop(columns=["same", "y"])

    point_removed = np.round(
        (X_train.shape[0] - X_rest.shape[0]) / X_train.shape[0] * 100,
        4,
    )

    return X_rest, y_rest, point_removed
