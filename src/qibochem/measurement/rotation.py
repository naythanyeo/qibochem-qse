"""
Rotation functions that does rotation onto states for measurement 
Before, this was done by adding circuit gates and re-evaluating them
However, more efficiently, we just use bitmasks to directly rotate the final_state 

Similar to expectations.py, but before we were applying X and Y gates which were easy to do 
just by having XOR + AND functions, and recording phase shifts
Here we need to implement instead H and S gates to rotate the original final_state 
into the Z basis entirely. 

The input of this will be a group_term, which has the same format as before, as well
as the final_state of a circuit, which will be rotated. 
So for the helper functions here will rotate 1 group term 

final_state: vector of complex coefficient amplitudes
group_term: (bitmask_x, bitmask_y, bitmask_z)

Output: Vector with rotated coefficient amplitudes 
"""

import numpy as np
from tqdm.auto import tqdm


def _iter_mask_bits(mask):
    """Yield one active qubit bit at a time: 0b101 -> 0b001, 0b100."""
    while mask:
        bit = mask & -mask # -mask flips every bit and adds 1. AND of both yields the lowest bit
        yield bit # Returns but remembers position in loop
        mask ^= bit # XOR to remove the bit


def _apply_sdg_mask(state, sdg_mask):
    """
    Apply Sdg to every qubit in sdg_mask.

    Sdg|0> = |0>
    Sdg|1> = -i|1>

    For each basis index, the total phase is (-i) raised to the number of
    occupied qubits selected by sdg_mask.
    """
    if sdg_mask == 0:
        return state

    basis_states = np.arange(state.size)
    occupied_counts = np.bitwise_count(basis_states & sdg_mask).astype(int)
    return state * ((-1j) ** occupied_counts)


def _apply_h_single_qubit(state, bit):
    """
    Applying H is problematic because it gives a superposition state for every H 
    H|0> = (|0> + |1>) / sqrt(2)
    H|1> = (|0> - |1>) / sqrt(2)

    For each pair in a "statevector slice":
        |...0...> amplitude a0
        |...1...> amplitude a1
    Those terms are consecutive numbers in final_state vector 

    The superposition of acting H on both consecutive bitstrings gives
    H|...0...> + H|...1...> = a0(|...0...> + |...1...> ) / sqrt(2) + 
                              a1(|...0...> - |...1...> ) / sqrt(2) 
    So H gives:
        new0 = (a0 + a1) / sqrt(2)
        new1 = (a0 - a1) / sqrt(2)
    """
    basis_states = np.arange(state.size)
    zero_indices = basis_states[(basis_states & bit) == 0]
    one_indices = zero_indices | bit
    # Get the zero and one amplitudes a0 and a1
    zero_amplitudes = state[zero_indices].copy()
    one_amplitudes = state[one_indices].copy()
    # Make copy so original state is not disturbed
    rotated = state.copy()
    # Vectorised form of the new amplitudes addition with numpy settling all the element operations
    rotated[zero_indices] = (zero_amplitudes + one_amplitudes) / np.sqrt(2) 
    rotated[one_indices] = (zero_amplitudes - one_amplitudes) / np.sqrt(2)
    return rotated


def _apply_h_mask(state, h_mask):
    """Apply H to every qubit selected by h_mask."""
    rotated = state
    # First split up the h_mask by bitstring then apply H gate one by one 
    for bit in _iter_mask_bits(h_mask):
        rotated = _apply_h_single_qubit(rotated, bit)
    return rotated


def rotate_basis(final_state, group_term):
    """
    Rotate final_state into the computational basis for measuring group_term.

    X terms need H.
    Y terms need Sdg then H.
    Z terms need no rotation.

    Args:
        final_state: 1D complex statevector.
        group_term: ``(x_mask, y_mask, z_mask)`` bitmask group.

    Returns:
        Rotated 1D complex statevector with the same shape as final_state.
    """
    x_mask, y_mask, _ = group_term

    sdg_mask = y_mask # Y gates need the S dagger gates
    h_mask = x_mask | y_mask # Both X and Y will need H gate 

    rotated = _apply_sdg_mask(final_state, sdg_mask)
    rotated = _apply_h_mask(rotated, h_mask)
    return rotated


"""
ROTATIONS FOR HARDWARE NOISE SIMULATIONS

Hardware noise creates a mixed state, ie cannot be trivially represented with a
pure statevector, and requires usage of density matrices. Qibo's hardware noise
models can be used to get a noisy density matrix. However, we still need to apply
basis rotations to measure along Z basis. This requires getting the probabilities
of each commuting group term, so that we can do multinomial sampling, and then
extract the expectation values from the sampled probabilitiy vectors. 

This can be done trivially by repeated calls of qibo's circuits, to get the rotated
density matrices, but that is slow. We can also repeated calcualted the matrix form of
each pauli string and mulitply the noisy density matrix with that pauli rotation matrix.

For eg if we have X0Y1X2Z3, in a 4 qubit systems, 
Density matrix rho = |psi> <psi| 
Rotated density matrix rho' = U@rho@U_dag,
whereby U is the tensor product of H, H@Sdg, H, I
This rotates the density matrix into the Z computational basis
The diagonal terms of the matrix U@rho@U_dag gives the probabilities of the rotated group X0Y1X2Z3,
ie the expectation value is calcualted by measuring Z0Z1Z2Z3 now instead. 
For another pauli string eg X0Y1I2Z3, we would instead measure Z0Z1I2I3. So the expectation values 
are being reconstructed based on the z parity matrix, currently defined in base measurement protocol.

But doing it this way is quite slow because with a density matrix, we end up needing to do huge 
matrix multiplications, and many off diagonal terms are wasted. Instead, a faster way that we can
build these probabilty vectors is by caching the expectation values of every pauli string, and 
reconstructing the probability vectors from there. Basically doing the reverse construction from 
before, from expectation values to probabilities. Eg consider a 2 qubit system, if we have the 
expectation values of I0I1, X0I1, I0X1, X0X1, then we can reconstruct the probabilities of the 
state measured along X0X1, by reversing the Z parity matrix. This is advantageous because the 
expectation value of the density matrix can be calcualted pretty quickly and then reused across
all of the different commuting groups. 

First step, we a way to build the expectation values of individual pauli strings. 
Note that if we want to find <P>, we can just take the trace of rho@P, whereby P is a
pauli string and rho is the density matrix. This is fast because of the matrix idenity 
trace(A@B) = sum (Aij*Bji), ie we take the element wise multiplication of A and its transpose,
and then sum all the terms, and that gives the trace of the original A multiplied by B. 
We further note that the pauli string matrix, eg X0Y1X2Z3, is a 2^n by 2^n sparse matrix. 
** Here we are measuring the expectaiton values of individual gates so we just apply
them directly to the statevector, compared to before where we were rotating the statevectors into
the Z computational basis so that we can simulate the statistical sampling.

We can calculate this by doing a tensor product with np.kron, but that is very inefficient. 
Instead we consider the individual operations that each Pauli term does. This is the same logic that
we applied to calcualte the statevector expectations, but a table to summarise: 

Original |0>    |1>
I:       |0>    |1>
X:       |1>    |0> (Bit flip)
Y:      i|1>  -i|0> (Bit flip)
Z:       |0>   -|1> 

By considering bit flips (X and Y) gates, we can get the positions of the non zero element
The parity of Y and Z gates then give the respective coefficient involved. 

Eg the pauli string X0Y1X2Z3 acting on |0001> will flip it to -i|1111> 
via 3 bit flips and i * -1 = i 

As such, we are able to work out all the non zero elements this way. Since we are interested in the
element wise sum, this is all we need to calculate the expectation value.
"""

def expectation_from_density_matrix(rho, bitmasks):
    """
    This first function will first take in the density matrix and a pauli string, and evaluate the
    expectation value by taking the element wise sum with the P^T. 
    Pauli string input is a bitmask, 3 terms (xmask, ymask, zmask)

    Here we do not actually construct the full density matrix, we just work out what terms must be 
    non zero. 
    Consider that the transformation will be 
    (new statevector) = (P matrix)@(old statevector)

    Every term in the old statevector, gives the column index of P, while the resulting bit after
    applying the pauli string gives the row vectors 
    """
    # This is the old statevector, 
    # We use this as the starting block to work out the non zero terms of P
    # These are effectively our column indices of P 
    basis_states = np.arange(rho.shape[0])

    x_mask, y_mask, z_mask = bitmasks
    flip_mask = x_mask | y_mask # Any x and y gates will result in bit flip 
    flipped_states = basis_states ^ flip_mask # This is effectively our row indices now

    # We now need to calculate the phase flips to get the terms of the matrix
    z_sign = (-1) ** np.bitwise_count(basis_states & z_mask).astype(int)
    y_sign = (-1) ** np.bitwise_count(basis_states & y_mask).astype(int)
    y_phase = (-1j) ** y_mask.bit_count()
    p_coeffs = z_sign*y_sign*y_phase

    # Now we do an element wise sum with the density matrix 
    # Since we want P^T, then basis_states is now our row indices while
    # flipped_states are our column indices. 
    # Use the fact that P is hermitian, so Pij = Pji_dag 
    expectation = np.sum(rho[basis_states, flipped_states] * p_coeffs.conj())

    return expectation.real

def build_expectations_cache(rho, *, progress=False):
    """
    We need a function to build the full caches from the density matrix. 
    We store these in a n dimensional tensor, each dim having 4 elements, representing one qubit each
    Each of the 4 elements are the I, X, Y, Z gates respectively 
    """
    # rho is a 2^n matrix
    n_qubits = int(np.log2(rho.shape[0]))
    cache = np.zeros((4,) * n_qubits, dtype=float) # 4 element, n dimensional tensor

    # Enumerate all the possible pauli strings with this 
    for position in tqdm(np.ndindex(cache.shape), total=cache.size, unit="strings",
                         desc="Pauli expectations", disable=not progress):
        # positions here is a tuple eg (1, 2, 0, 3) represents X0, Y1, I2, Z3
        # First convert into the bitmasks 
        bitmasks = _position2bitmasks(position)
        cache[position] = expectation_from_density_matrix(rho, bitmasks)

    return cache

def _position2bitmasks(position):
    """
    Helper function to convert position into bitmasks 
    """
    nqubits = len(position)
    x_mask = y_mask = z_mask = 0

    for q, pauli in enumerate(position):
        # Count the left most qubit as qubit 0 
        # q represents the qubit, pauli is the XYZ (I is 0 an ignored)
        bit = 1 << (nqubits - 1 - q)
        if pauli == 1:
            x_mask |= bit
        elif pauli == 2:
            y_mask |= bit
        elif pauli == 3:
            z_mask |= bit

    return (x_mask, y_mask, z_mask)


def _bitmasks2position(bitmasks, nqubits):
    """
    Helper function to covert bitmakss into the I/X/Y/Z tensor index
    Requires nqubits as inputs because leading terms might be identity and do not appear in xyz bitmasks
    """
    x_mask, y_mask, z_mask = bitmasks
    position = []
    for shift in reversed(range(nqubits)):
        bit = 1 << shift
        if x_mask & bit:
            position.append(1)
        elif y_mask & bit:
            position.append(2)
        elif z_mask & bit:
            position.append(3)
        else:
            position.append(0)
    return tuple(position)


"""
After getting the expectation values in cache, we need to reconstruct the 
actual probabilities. Here we see why the expectation values can be reused

Consider a simple 2 qubit pauli string X0Z1 
Lets say we calculated the probability vectors 00 01 10 11 in the Z basis
to be p00, p01, p10, p11
We know that <X0Z1> would be equal to p00 - p01 - p10 + p11 based on the
z parity vectors (measuring in Z gives -1 if occupied, 1 if unoccupied)
This is what we do normally to reconstruct the expectations from samples 

But consider the following expectation values from the same commuting group
<I0I1> = p00 + p01 + p10 + p11
<I0Z1> = p00 - p01 + p10 - p11
<X0I1> = p00 + p01 - p10 - p11
<X0Z1> = p00 - p01 - p10 + p11

In general, e = Ap, whereby 
e is a vector corresponding to the expectation values 
p is a vector corresponding to the probabilities of this commuting group
A is the Z parity matrix

Notice that since A is symmetric -> A^2 = AA^T
Also all the parity vectors are orthogonal to each other 
Hence A^2 = A^T = (Pvec dot Pvec) * I = 2^n * I 
Hence we get that A^-1 = 1/2^n A 
To find the probability vectors, we just need to do 
p = 1/2^n A@e 
This parity matrix is the same for all the pauli strings

Note that some of the commuting groups terms will have identiy terms 
Eg if we want to measure the probability vector of X0Y1I2Z3. 
However, to the probability vectors of those are identical to that of
X0Y1Z2Z3 for eg. Hence we normalise all of them to "full" pauli strings
with Z gates. Slightly less efficicient but simplifies calculations a lot. 
"""

def get_parity_matrix(n_qubits):
    """
    For each row in the parity matrix, it represents the coefficients of
    the probability vectors. Eg row 1 would be the coefficient of I0I1 
    
    We start by building parity vectors for every basis state 
    """
    n_states = 2 ** n_qubits
    basis_states = np.arange(n_states)
    rows = []

    for mask in range(n_states):
        # The mask in binary form is like 0001 
        # Here we check if the basis state is occupied by that mask
        # occupied_counts is a vector of counts 
        # Same function as the z_parity_vector in the base measurement protocol
        occupied_counts = np.bitwise_count(basis_states & mask).astype(int)
        rows.append((-1)**occupied_counts)

    return np.stack(rows)
