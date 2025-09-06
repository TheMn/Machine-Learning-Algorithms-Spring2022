import h5py
import numpy as np

def load_dataset(train_path, test_path):
    """Loads the dataset from H5 files.

    Args:
        train_path: The path to the training dataset H5 file.
        test_path: The path to the test dataset H5 file.

    Returns:
        A tuple containing:
            - train_set_x_orig: The original training set features.
            - train_set_y_orig: The original training set labels.
            - test_set_x_orig: The original test set features.
            - test_set_y_orig: The original test set labels.
            - classes: The list of classes.
    """
    train_dataset = h5py.File(train_path, "r")
    train_set_x_orig = np.array(train_dataset["train_set_x"][:])
    train_set_y_orig = np.array(train_dataset["train_set_y"][:])

    test_dataset = h5py.File(test_path, "r")
    test_set_x_orig = np.array(test_dataset["test_set_x"][:])
    test_set_y_orig = np.array(test_dataset["test_set_y"][:])

    classes = np.array(test_dataset["list_classes"][:])
    
    train_set_y_orig = train_set_y_orig.reshape((1, train_set_y_orig.shape[0]))
    test_set_y_orig = test_set_y_orig.reshape((1, test_set_y_orig.shape[0]))
    
    return train_set_x_orig, train_set_y_orig, test_set_x_orig, test_set_y_orig, classes

def sigmoid(z):
    """Computes the sigmoid of a scalar or numpy array.

    Args:
        z: A scalar or numpy array.

    Returns:
        The sigmoid of z.
    """
    return 1/(1 + np.exp(-z))

def propagate(w, b, x, y):
    """Implements the cost function and its gradient for logistic regression.

    Args:
        w: The weights, a numpy array.
        b: The bias, a scalar.
        x: The data, a numpy array.
        y: The true "label" vector.

    Returns:
        A tuple containing:
            - gradient: A dictionary containing the gradients of the weights and bias.
            - cost: The cost for logistic regression.
    """
    m = x.shape[1]
    
    # Forward Propagation:
    activation = sigmoid(np.dot(w.T, x) + b)
    cost = -(1/m)*(np.sum(y*np.log(activation) + (1-y)*np.log(1-activation)))

    # Backward Propagation
    gradient = {'dw': (1/m)*np.dot(x, (activation-y).T), 
                'db': (1/m)*np.sum(activation-y)}

    return gradient, cost

def optimize(w, b, x, y, num_iterations, lr):
    """Optimizes w and b by running a gradient descent algorithm.

    Args:
        w: The weights, a numpy array.
        b: The bias, a scalar.
        x: The data, a numpy array.
        y: The true "label" vector.
        num_iterations: The number of iterations of the optimization loop.
        lr: The learning rate of the gradient descent update rule.

    Returns:
        A tuple containing:
            - params: A dictionary containing the weights w and bias b.
            - grads: A dictionary containing the gradients of the weights and bias.
            - costs: A list of all the costs computed during the optimization.
    """
    costs = []

    for i in range(num_iterations):
        gradient, cost = propagate(w, b, x, y)

        dw, db = gradient['dw'], gradient['db']
        
        w -= lr*dw
        b -= lr*db
        
        if i % 100 == 0:
            costs.append(cost)
            print('{}th iteration cost: {}'.format(i, cost))

    return {'w': w, 'b': b},\
            {'dw': dw, 'db': db},\
            costs

def predict(w, b, x):
    """Predicts whether the label is 0 or 1 using learned logistic regression parameters.

    Args:
        w: The weights, a numpy array.
        b: The bias, a scalar.
        x: The data, a numpy array.

    Returns:
        A numpy array containing all predictions (0 or 1) for the examples in x.
    """
    m = x.shape[1]
    y_pred = np.zeros((1, m))
    w = w.reshape(x.shape[0], 1)
    activation = sigmoid(np.dot(w.T, x) + b)

    for i in range(activation.shape[1]):
        y_pred[0,i] = 1 if activation[0, i] > 0.5 else 0

    return y_pred
