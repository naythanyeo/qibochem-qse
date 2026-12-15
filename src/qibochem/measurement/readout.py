"""
Helper file to implement readout hardware noise errors 

For readout errors, the noise is added after basis rotations are done 
There are millions of basis rotations to feasibily we wont be able to use 
qibo's noise model like before because the overhead will be too insane 

Instead to simulate the readout errors, we can perform them directly on the
expectation value tensor with an element wise multiplication because each 
readout noise effectively adds some attenuation to the expectation values 

Here we implement symmetric readout errors: 
Consider a one qubit system with a readout error of p,
let initial statevector be psi = a|0> + b|1> , where P(0) = abs(a)**2, P(1) = abs(b)**2
then expectation of <Z> = P(0) - P(1) --> (Z|0> = |0>, Z|1> = -|1>)
Let <Z'> denote the measured expectation of Z after readout errors 
For qubit in state 0, probability of it being measured as 1 is p (vice versa)

Hence, 
<Z'> = (1-p)P(0) + pP(1) - (1-p)(P(1)) - p(P(0))
     = (1-p-p)P(0) - (1-p-p)P(1)
     = (1-2p)(P(0)-P(1))
     = (1-2p)<Z>

For the case with two qubits, eg Z0Z1 
<Z0Z1> = P(00) - P(01) - P(10) + P(11)
P(00) --> (1-p)^2(P(00)) + p(1-p)(P(01)) + p(1-p)(P(10)) + p^2(P(11))
P(01) --> (1-p)^2(P(01)) + p(1-p)(P(00)) + p(1-p)(P(11)) + p^2(P(10))
P(10) --> (1-p)^2(P(10)) + p(1-p)(P(11)) + p(1-p)(P(00)) + p^2(P(01))
P(11) --> (1-p)^2(P(11)) + p(1-p)(P(10)) + p(1-p)(P(01)) + p^2(P(00))

<Z0Z1'> = (+(1-p)^2 - p(1-p) - p(1-p) + p^2)(P(00)) 
        + (-(1-p)^2 + p(1-p) + p(1-p) - p^2)(P(01))
        + (-(1-p)^2 + p(1-p) + p(1-p) - p^2)(P(10))
        + (+(1-p)^2 - p(1-p) - p(1-p) + p^2)(P(11))
        = (1 - 2p + p^2 - 2p + 2p^2 + p^2)(P(00) - P(01) - P(10) + P(11))
        = (1 - 4p + 4p^2)<Z0Z1>
        = (1-2p)^2 <Z0Z1>

But in the case with one identity term, then 
<Z0I1> = P(00) + P(01) - P(10) - P(11)
Probabilities transform the same, but 
<Z0I1'> = (+(1-p)^2 + p(1-p) - p(1-p) - p^2)(P(00)) 
        + (+(1-p)^2 + p(1-p) - p(1-p) - p^2)(P(01))
        + (-(1-p)^2 - p(1-p) + p(1-p) + p^2)(P(10))
        + (-(1-p)^2 - p(1-p) + p(1-p) + p^2)(P(11))
        = (1 - 2p + p^2 - p^2)(P(00) + P(01) - P(10) - P(11))
        = (1 - 2p)<Z0I1>

More generally, for a Pauli string with n non identity terms, we see that the
effect of readout noise to the expectation value is simply a multiplier to the 
original expectation value of (1-2p)^n

For simulating readout noise, we would need to multiply the expectation value 
tensor with the appropriate multipliers corresponding to the number of non identity
terms for that respecive tensor index. This will bias the expectation values, so 
that when we reconstruct the probability vectors later on, they would have the 
effects of readout errors in them. Ie it is convenient that we have the expectation
value tensor because then the values can be modified easily. 

"""

import numpy as np

def apply_readout_to_tensor(expectation_tensor_cache, readout_error):
    """
    This function applies the readout errors to the expectation tensor cache 
    The expectation tensor is a 4x4x4...x4 n dim tensor, whereby n is the number of qubits
    Each of the 4 terms represents I, X, Y, Z. For each dimension, we multiply by the
    attenuation factor if it is not I 

    To do this, we loop through all the n dimensions, and multiply the XYZ terms 
    Use moveaxis to shift each qubit's dimension to the 0th dimension each loop
    Hence all the terms will be proportionally scaled
    """
    # Validation 
    if not 0 <= readout_error <= 1:
        raise ValueError("Readout error must be between 0 and 1")
    # If no error
    if readout_error == 0:
        return expectation_tensor_cache

    # readout_error is the probability of bit flip 
    attenuation = 1 - 2*readout_error

    # Build a copy of the tensor 
    readout_error_tensor = expectation_tensor_cache.copy()

    for qubit in range(readout_error_tensor.ndim):
        values = np.moveaxis(readout_error_tensor, qubit, 0)
        # Multiply by attenuation for the second term onwards (XYZ), leave I untouched
        values[1:] *= attenuation

    return readout_error_tensor

def apply_readout_to_expectation(expectation, readout_error, term):
    """
    Applies readout to the expectation value directly based on term
    First count the number of non identiy bits
    Then apply the attenutation factor 
    """
    # Validation 
    if not 0 <= readout_error <= 1:
        raise ValueError("Readout error must be between 0 and 1")
    # If no error
    if readout_error == 0:
        return expectation

    x_mask, y_mask, z_mask = term
    non_i_bits = (x_mask | y_mask | z_mask).bit_count()

    attenuation = 1 - 2*readout_error
    # Return (1-2p)^n * original expectation
    return expectation * attenuation**non_i_bits