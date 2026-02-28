import numpy as np

def softmax(x):
    """
    Compute the softmax of input x.
    Works for 1D or 2D NumPy arrays.
    For 2D, compute row-wise softmax.
    """
    # Write code here
    if isinstance(x[0], list):
        softmax_values = []
        for sequence in x:
            softmax_values.append(computeSoftmaxFromSequence(sequence))
    else:
        softmax_values = computeSoftmaxFromSequence(x)

    return softmax_values
            
            

def computeSoftmaxFromSequence(sequence):
    sequence = sequence - np.max(sequence)
    return np.exp(sequence) / np.sum(np.exp(sequence))
    