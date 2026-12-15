"""
Measurement protocols for bitmask observables.

All protocol classes in this module evaluate ``BitmaskObservable`` objects.
The sampled protocols group all observable terms globally, rotate the final
state once per commuting group, sample probability vectors, then reconstruct
each observable from the sampled group data.

The input of the "circuit" can also refer to final states
the get_final_state function checks if its a final_state or circuit object so 
both of it are acceptable as inputs. 
"""

from collections import defaultdict
from dataclasses import dataclass
from functools import reduce
from math import ceil, gcd

import numpy as np
from scipy.stats import multinomial
from scipy.sparse import csr_matrix

from qibochem.measurement.expectation import bitmask_expectation
from qibochem.measurement.grouping import group_bitmask_terms
from qibochem.measurement.rotation import (
    _bitmasks2position,
    rotate_basis, build_expectations_cache, expectation_from_density_matrix, get_parity_matrix,
)
from qibochem.measurement.utils import (
    collect_global_unique_terms,
    format_output,
    get_final_state,
    normalise_observables
)
from qibochem.measurement.readout import apply_readout_to_tensor, apply_readout_to_expectation


@dataclass
class StateVectorProtocol:
    """Direct statevector expectation protocol for bitmask observables."""

    def _get_final_state(self, circuit):
        return get_final_state(circuit)

    def _term_expectation(self, final_state, term):
        return bitmask_expectation(final_state, term)

    def evaluate(self, circuit, observables):
        if observables is None:
            raise ValueError("Specify observables to evaluate.")

        final_state = self._get_final_state(circuit)
        observables = normalise_observables(observables)

        term_expectations = {}
        full_observables_data = defaultdict(dict)

        for observable_key, observable in observables.items():
            value = observable.constant
            for term, coeff in observable.terms.items():
                if term not in term_expectations:
                    term_expectations[term] = self._term_expectation(final_state, term)

                value += coeff * term_expectations[term]

            full_observables_data["SV"][observable_key] = value

        return format_output(full_observables_data)

    def evaluate_with_external_cache(self, circuit, observables, expectation_cache):
        """
        Secondary evaluation function to share the expectation term cache externally 
        This is mainly used for the qse light function --> can evaluate many matrices
        terms individually while sharing caches, good tradeoff with RAM and speed
        """
        if observables is None:
            raise ValueError("Specify observables to evaluate.")
    
        final_state = self._get_final_state(circuit)
        observables = normalise_observables(observables)
    
        full_observables_data = defaultdict(dict)
    
        for observable_key, observable in observables.items():
            value = observable.constant
            for term, coeff in observable.terms.items():
                if term not in expectation_cache:
                    expectation_cache[term] = self._term_expectation(final_state, term)
    
                value += coeff * expectation_cache[term]
    
            full_observables_data["SV"][observable_key] = value
    
        return format_output(full_observables_data), expectation_cache


@dataclass
class HardwareExactProtocol(StateVectorProtocol):
    """
    Evaluate exact noisy expectations directly, or read them from a cached tensor
    The cached tensor contains the expectation values for all possible pauli strings
    If the expectation tensor is parsed, then final_state is a tensor not density matrix
    
    Note: readout errors only applied uner _term_expectations
    """

    noise_model: object
    expectation_tensor: np.ndarray | None = None
    readout_error: float | None = None 

    def _get_final_state(self, circuit):
        # First check that circuit uses density matrix 
        if not getattr(circuit, "density_matrix", False):
            raise ValueError("HardwareExactProtocol requires a density-matrix circuit.")
        if self.expectation_tensor is not None:
            # Check the Tensor shape if provided
            if self.expectation_tensor.shape != (4,) * circuit.nqubits:
                raise ValueError(f"Expected a Pauli expectation tensor of shape {(4,) * circuit.nqubits}," +
                                 f"got {self.expectation_tensor.shape}")
            # Final state is the cached tensor if provided 
            return self.expectation_tensor

        # If there is no expectation tensor provided, then just execute circuit
        # and return the state 
        noisy_circuit = self.noise_model.apply(circuit)
        return noisy_circuit().state()

    def _term_expectation(self, final_state, term):
        # If the expectation tensor is provided, get the expectation by indexing the tensor
        if self.expectation_tensor is not None:
            expectation = final_state[_bitmasks2position(term, final_state.ndim)]
        # Without cache, the expectation will be evaluated directly from density matrix
        else:
            expectation =  expectation_from_density_matrix(final_state, term)

        # Apply readout errors if needed
        if self.readout_error is not None:
            expectation = apply_readout_to_expectation(
                expectation, 
                self.readout_error, 
                term
        )
        return expectation


@dataclass
class BaseMeasurementProtocol:
    """
    Base class for sampled bitmask measurement protocols.
    The current bitmask implementation uses qwc_fast grouping.
    This base protocol mainly handles the grouping of commuting terms and sampling 
    The sampling method must be defined at a subclass level 
    
    The only key function sample_probabilities defined at the subclass level reads in the exact
    probabilities vector, and outputs a dictionary of {sample_key: sampled_probability}

    This base protocol is also made to subclass to simulate hardware noise. Hardware noise requires mixed states, 
    which requires averaging of probabilities. This is done by using a circuit with density matrix=True. 
    The details of rotations for density matrices are documented under rotation.py. It avoids the use of 
    repeated qibo circuit re runs and rotates them with matrix operations. 
    """

    largest_first: bool = True
    low_ram: bool = False 

    def evaluate(self, circuit, observables):
        if observables is None:
            raise ValueError("Specify observables to evaluate.")

        # First get the final state for the circuit, typically this is just the statevector
        # For hardware noise simulations, this returns the density matrix
        final_state = self._get_final_state(circuit)
        observables = normalise_observables(observables)
        # Get unique terms from all global observables 
        global_unique_terms = collect_global_unique_terms(observables)
        self.groups = group_bitmask_terms(global_unique_terms, largest_first=self.largest_first)
        # self.groups is {group_mask: [term1, term2...]}
        # Parity vectors is for caching each evaluated term in Z basis
        self._parity_vectors = {}
        # Get term index based on global unique terms 
        term_index = {term: index for index, term in enumerate(global_unique_terms)}
        del global_unique_terms

        # First build a dense term expectations matrix, containing all the expectations of 
        # every global commuting group across n_samples 
        term_expectations = np.zeros((len(term_index), self.n_samples))
        for group_mask, terms in self.groups.items():
            """
            Each group mask is one commuting group 
            For noiseless hardware simulations, we take in the final statevector and rotate it with bitmasks
            The expectation values of each pauli string is calculated using that rotated statevector and a 
            z parity matrix. Since Z eigenvalues are 1 and -1, we just need to count the rotated qubits occupation,
            if it is unoccupied, then multiply measured expecation by 1, if not -1. So at the end,
            the parity is calcualted by the even or oddness of the number of occupied qubits. 
            """
            exact_probabilities = self._rotate_and_get_probabilities(final_state, group_mask)
            self._probability_vector_size = exact_probabilities.size

            # Sample_probabilities is a subclass defined function that takes samples of exact probabilities 
            # sample_probabilities is of the form {sample_key: sampled_probability}
            sampled_probabilities = self._sample_probabilities(exact_probabilities)
            sample_keys = list(sampled_probabilities.keys())
            # Flatten the sample probability vectors into a matrix
            sample_matrix = np.array([sampled_probabilities[key] for key in sample_keys])
            del sampled_probabilities, exact_probabilities
            """
            These are group terms, we need to map them to the overall term_expectation index
            with the same term_index dictionary we used in constructing the sparse matrix
            So in this case each group we do one matrix multiplication for all the group terms
            We keep the term_rows so we know which rows to append it to in term_expectations

            Define n_basis as the number of determinants full expanded (eg 0000, 0001, 0010 ...)
            n_group_terms is the number of terms within a particular group
            Sample matrix has shape (n_samples, n_basis)
            z_parity_matrix has shape (n_group_terms, n_basis)
            """
            z_parity_matrix, term_rows = [], []
            for term in terms:
                x_mask, y_mask, z_mask = term
                measured_mask = (x_mask | y_mask | z_mask)
                z_parity_matrix.append(self._z_parity_vector(measured_mask))
                term_rows.append(term_index[term])

            z_parity_matrix = np.array(z_parity_matrix)
            term_rows = np.array(term_rows)

            # Append the group terms to the matrix to the correct rows
            term_expectations[term_rows, :] = z_parity_matrix @ sample_matrix.T
            del z_parity_matrix, sample_matrix

        # Clear parity vectors to save RAM 
        self._parity_vectors.clear()

        """
        Two modes to return the expectation values, either by building a CSR matrix and using
        1x matrix multiplication to get all expectations, or summing them one by one 
        Generally CSR avoids python loops and will be faster but likely will cost more RAM
        """
        if self.low_ram == True:
            return self._reconstruct_expectations_low_ram(
                observables,
                term_index,
                term_expectations,
                sample_keys
            )

        else:
            return self._reconstruct_expectations_csr(
                observables, 
                term_index, 
                term_expectations,
                sample_keys
            )        

    def _reconstruct_expectations_low_ram(
            self,
            observables,
            term_index, 
            term_expectations,
            sample_keys
        ):
        """"
        Instead of using a CSR matrix, build the observables one by one
        Probably slower but would likely have less peak memory 

        1) Loop through all the observables 
        2) For every observable, get all the pauli terms cached expectations 
        3) Sum the expectations 
        """
        # Start building the sample expectation values 
        sample_observable_expectation = defaultdict(dict)

        # Now iterate through all the observables Hij Sij one by one
        for observable_key, observable in observables.items():
            # First we create a vector to store the results 
            # Vector because of multiple samples, len of total samples
            observable_expectations = np.full(
                len(sample_keys),
                observable.constant, # Fill in with all the constant terms
                dtype=complex # Preserve imaginary constants 
            )

            for term, coeff in observable.terms.items():
                # Skip any 0 terms 
                if term == (0, 0, 0):
                    continue
                # term_expectations should contain the expectations from each sample
                observable_expectations += coeff * term_expectations[term_index[term]]

            # Loop through sample keys and the observable expectations 
            for sample_key, expectation in zip(sample_keys, observable_expectations):
                sample_observable_expectation[sample_key][observable_key] = expectation

        return sample_observable_expectation


    def _reconstruct_expectations_csr(
            self, 
            observables, 
            term_index, 
            term_expectations,
            sample_keys
        ):
        """
        Build a sparse coefficient matrix here to speed up the calculations later 
        C[observables, terms]
        Later on build a dense term matrix t[terms, samples] 
        Can do 1 matrix multiplication for C@t with numpy for more efficient calculations
        
        Sparse matrix will have row index is observable_index, column index as term_index
        term_index is a global mapping for every term
        
        constant_terms has shape len(observables), 1
        """
        rows, cols, data = [], [], []
        constant_terms = []
        
        observable_keys = list(observables.keys())
        for observable_index, observable_key in enumerate(observable_keys):
            for term, coeff in observables[observable_key].terms.items():
                if term == (0, 0, 0):
                    continue
                rows.append(observable_index)
                cols.append(term_index[term])
                data.append(coeff)
            # Add constant terms to list
            constant_terms.append(observables[observable_key].constant)
        constant_terms = np.asarray(constant_terms)[:, None] # Make it shape (n_obs, 1)
        coeff_sparse_matrix = csr_matrix((data, (rows, cols)),
                                            shape = (len(observables), len(term_index)))
        del rows, cols, data # Save ram

        # Reconstruct final output
        sample_observable_expectation = defaultdict(dict)
                
        sampled_expectations_matrix = constant_terms + coeff_sparse_matrix @ term_expectations
        for sample_index, sample_key in enumerate(sample_keys):
            for observable_index, observable_key in enumerate(observable_keys):
                sample_observable_expectation[sample_key][observable_key] = (
                    sampled_expectations_matrix[(observable_index, sample_index)]
                )
        return sample_observable_expectation

    def _get_final_state(self, circuit):
        """
        For ordinary simulations without hardware noise, this just returns the original circuit 
        Makes this a class function required for hardware noise simulations, that require 
        use of density matrix 
        """
        return get_final_state(circuit)

    def _rotate_and_get_probabilities(self, final_state, group_mask):
        """
        For ordinary simualtions without hardware noise, this takes in the final
        state and rotates it with the group mask. Then it squares the amplitudes
        and normalises them to get exact probabilities. 
        For Hardware noise simulations, treatment with the density matrix
        is defined in the subclass
        """
        rotated_state = rotate_basis(final_state, group_mask)
        exact_probabilities = np.abs(rotated_state) ** 2
        exact_probabilities = exact_probabilities / np.sum(exact_probabilities)
        return exact_probabilities

    def _probabilities2term_expectation(self, probability_vector, term):
        """Convert one sampled probability vector into one Pauli expectation."""
        x_mask, y_mask, z_mask = term
        measured_mask = x_mask | y_mask | z_mask
        return np.dot(self._z_parity_vector(measured_mask), probability_vector)

    def _z_parity_vector(self, measured_mask):
        """
        Return cached Z-parity signs for one measured bitmask.

        For a measured Pauli term, only the qubits included in the measured mask matter.
        Each computational basis state, e.g. 0000, 0001, 0010, ..., is AND-ed with the
        measured mask to select the occupied measured qubits.

        The parity of the number of selected occupied qubits determines the sign:
            even count -> +1
            odd count  -> -1

        The resulting parity vector stores this +1/-1 sign for every computational basis
        state. After X/Y basis rotations have been applied, the original Pauli type no
        longer matters here; only whether the term acts on a given qubit matters.
        """
        if measured_mask not in self._parity_vectors:
            basis_states = np.arange(self._probability_vector_size)
            occupied_counts = np.bitwise_count(basis_states & measured_mask).astype(np.int8)
            self._parity_vectors[measured_mask] = (-1) ** occupied_counts

        return self._parity_vectors[measured_mask]

    def _sample_probabilities(self, exact_probabilities):
        """
        DEFINED BY SUBCLASS
        This function will take in the exact probabilities and output the sampled ones 
        Output is in the form of {sample_key: [sample vector], ...}
        Each subclass will be responsible for deciding the shots that each sample gets 
        """
        raise NotImplementedError



@dataclass
class ExactMeasurementProtocol(BaseMeasurementProtocol):
    """Exact rotated-basis protocol using unsampled probabilities."""

    def __post_init__(self):
        self.n_samples = 1

    def _sample_probabilities(self, exact_probabilities):
        return {"SV": exact_probabilities}


class ShotMeasurementProtocol(BaseMeasurementProtocol):
    """
    Shot protocol for one shot count and optional repeats.
    Currently shot allocation NOT supported, shots specified refer to shots per commuting group
    """
    def __init__(
        self,
        n_shots=10_000,
        n_repeats=1,
        largest_first=True,
        low_ram=False
    ):
        super().__init__(
            largest_first=largest_first,
            low_ram=low_ram
        )

        if not isinstance(n_shots, int) or n_shots <= 0:
            raise ValueError("n_shots must be a positive integer.")
       
        if not isinstance(n_repeats, int) or n_repeats <= 0:
            raise ValueError("n_repeats must be a positive integer.")

        self.n_shots = n_shots
        self.n_repeats = n_repeats
        self.n_samples = n_repeats

    def _sample_probabilities(self, exact_probabilities):
        sampled_probabilities = {}

        for repeat in range(self.n_repeats):
            counts = np.random.multinomial(self.n_shots, exact_probabilities)
            probability_vector = counts / self.n_shots

            sampled_probabilities[f"shots_{repeat}"] = probability_vector

        return sampled_probabilities


class MultiShotProtocol(BaseMeasurementProtocol):
    """Protocol that samples several shot counts in one grouped evaluation."""

    def __init__(
        self,
        sample_sizes=(1000, 10000, 20000, 50000, 100000),
        n_repeats=10,
        largest_first=True,
        low_ram=False
    ):
        super().__init__(
            largest_first=largest_first,
            low_ram=low_ram
        )

        if not sample_sizes:
            raise ValueError("sample_sizes cannot be empty.")
        if not all(isinstance(sample_size, int) and sample_size > 0 for sample_size in sample_sizes):
            raise ValueError("sample_sizes must contain positive integers.")
        if not isinstance(n_repeats, int) or n_repeats <= 0:
            raise ValueError("n_repeats must be a positive integer.")

        self.sample_sizes = tuple(sample_sizes)
        self.n_repeats = n_repeats
        self.n_samples = n_repeats * len(sample_sizes)

    def _sample_probabilities(self, exact_probabilities):
        sampled_probabilities = {}

        for sample_size in self.sample_sizes:
            for repeat in range(self.n_repeats):
                counts = np.random.multinomial(sample_size, exact_probabilities)
                probability_vector = counts / sample_size

                sampled_probabilities[f"shots_{sample_size}_{repeat}"] = probability_vector

        return sampled_probabilities


class BootstrapMeasurementProtocol(BaseMeasurementProtocol):
    """
    Block-bootstrap protocol from a pool of fixed-shot probability vectors.
    This method can be slower than multishot especially if the cost of each evaluation is small
    Eg for smaller probability vectors (small active space) because the overhead cost is larger
    However, for a small fixed pool of shots and huge vectors, bootstrapping can be faster
    Generally though multishot is recommended (usually faster)
    """

    def __init__(
        self,
        sample_sizes=(1000, 10000, 20000, 50000, 100000),
        n_resamples=10,
        total_samples=None,
        largest_first=True,
        low_ram=False
    ):
        super().__init__(
            largest_first=largest_first,
            low_ram=low_ram
        )

        if not sample_sizes:
            raise ValueError("sample_sizes cannot be empty.")
        if not all(isinstance(sample_size, int) and sample_size > 0 for sample_size in sample_sizes):
            raise ValueError("sample_sizes must contain positive integers.")
        if not isinstance(n_resamples, int) or n_resamples <= 0:
            raise ValueError("n_resamples must be a positive integer.")
        if total_samples is not None and (not isinstance(total_samples, int) or total_samples <= 0):
            raise ValueError("total_samples must be a positive integer.")

        self.sample_sizes = tuple(sample_sizes)
        self.n_resamples = n_resamples
        self.sample_shots = reduce(gcd, self.sample_sizes)
        self.n_samples = n_resamples * len(sample_sizes)
        if self.sample_shots <= 0:
            raise ValueError("Sample Sizes cannot be reduced properly")
        if not all(sample_size % self.sample_shots == 0 for sample_size in self.sample_sizes):
            raise ValueError("All sample sizes must be divisible by sample_shots.")

        # Default to be same number as total max shots such that it can be drawn independently
        if total_samples is None:
            self.total_samples = ceil(
                self.n_resamples * max(self.sample_sizes) / self.sample_shots
            )
        else:
            self.total_samples = total_samples


    def _sample_probabilities(self, exact_probabilities):
        pool_vectors = np.zeros((self.total_samples, len(exact_probabilities)))

        for pool_index in range(self.total_samples):
            counts = np.random.multinomial(self.sample_shots, exact_probabilities)
            pool_vectors[pool_index] = counts / self.sample_shots

        sampled_probabilities = {}
        pool_probabilities = np.full(self.total_samples, 1 / self.total_samples)

        for sample_size in self.sample_sizes:
            n_blocks = sample_size // self.sample_shots
            for resample in range(self.n_resamples):
                weights = multinomial.rvs(n_blocks, pool_probabilities)
                sampled_probabilities[f"shots_{sample_size}_{resample}"] = (
                    weights @ pool_vectors / n_blocks
                )

        return sampled_probabilities


class HardwareShotsProtocol(MultiShotProtocol):
    """
    Measurement protocol that uses Multishot Protocol subclass, modified to allow the simulation of hardware noise
    
    The key difference with this protocol is that it uses density matrices to represent the statevector, 
    and is needed because the state is no longer pure. When hardware noise is added, the probabilities are added 
    and averaged rather than the amplitudes. Physically, these differ from a superposition because the probabilities 
    of the states are not interacting with subsequent operations. 

    To obtain the probability vectors, we perform rotations on the density matrices by using cached
    pauli expectation values. The rationale and calcualtions for these are documented more under
    rotations.py

    For circuit type noise, specify them through qibo's noise model. These are executed
    before basis rotations are performed using qibo. For readout noise, specify them
    separately. This is executed after basis rotations, and does not use qibo's model.
    """
    def  __init__(
        self,
        noise_model, # Expects qibo noise model object
        readout_error: float | None = None, # between 0 and 1 
        sample_sizes=(1000, 10000, 20000, 50000, 100000),
        n_repeats=10,
        largest_first=True,
        low_ram=False,
        expectation_tensor=None,
    ):
        super().__init__(
            largest_first=largest_first,
            low_ram=low_ram
        )
        
        if not sample_sizes:
            raise ValueError("sample_sizes cannot be empty.")
        if not all(isinstance(sample_size, int) and sample_size > 0 for sample_size in sample_sizes):
            raise ValueError("sample_sizes must contain positive integers.")
        if not isinstance(n_repeats, int) or n_repeats <= 0:
            raise ValueError("n_repeats must be a positive integer.")

        self.noise_model = noise_model
        self.readout_error = readout_error
        self.expectation_tensor = expectation_tensor
        self.sample_sizes = tuple(sample_sizes)
        self.n_repeats = n_repeats
        self.n_samples = n_repeats * len(sample_sizes)

    def _get_final_state(self, circuit):
        """
        For hardware shot protocol, first prepare the tensor. If it is already provided, then use the cache
        Return this tensor as the final state in the protocol
        Also prepare the Z parity matrix and store as self attribute. 
        """
        # Check that density matrix is enabled
        if not circuit.density_matrix:
            raise ValueError("HardwareShotsProtocol requires circuit to use density matrix")
        tensor = self.expectation_tensor

        # If no cache is provided, get noisy density matrix, then build expectation tensor
        if tensor is None:
            rho = self.noise_model.apply(circuit)().state()
            tensor = build_expectations_cache(rho)
        # If expectation tensor cache is provided, validate shape 
        elif self.expectation_tensor.shape != (4,) * circuit.nqubits:
            raise ValueError(f"Expected a Pauli expectation tensor of shape {(4,) * circuit.nqubits}," +
                             f"got {self.expectation_tensor.shape}")

        # If readout errors present, then apply them to expectation tensor
        if self.readout_error is not None:
            tensor = apply_readout_to_tensor(tensor, self.readout_error)
        # Calculate the parity matrix 
        self._parity_matrix = get_parity_matrix(circuit.nqubits)
        return tensor
    
    def _rotate_and_get_probabilities(self, final_state, group_mask):
        """
        This function basically needs to take in the final state (density matrix)
        and apply group rotations on it. For statevectors they can be rotated
        using rotate_basis which applies the H and Sdg gates to rotate x and y 
        computational basis into Z 

        Here, the final_state refers to the noisy density matrix obtained above
        Given a group_mask, we need to get the probability vector. 
        If there are identity terms, we will treat them as Z (same probability vector) 
        """
        x_mask, y_mask, z_mask = group_mask
        nqubits = final_state.ndim
        allowed_indices = []

        # First get the allowed expectations for the commuting group 
        # We loop through all the masks to check
        for q in range(nqubits):
            bit = 1 << (nqubits - 1 - q) # check bit by bit

            if x_mask & bit:
                allowed_indices.append([0, 1]) # Get I and X
            elif y_mask & bit:
                allowed_indices.append([0, 2]) # Get I and Y
            else:
                # If qubit is identity, just treat like Z anyways 
                allowed_indices.append([0, 3]) 

        # Get the expectation values 
        expectations = final_state[np.ix_(*allowed_indices)].flatten()

        # Reconstruct the probabilities 
        probabilities = (self._parity_matrix@expectations) / (2**nqubits)
        # Clip small probabilities within a tolerance to allow for floating point errors
        if not np.isfinite(probabilities).all() or probabilities.min() < -1e-12:
            raise ValueError(f"Invalid reconstructed probabilities: min={probabilities.min():.3e}")

        probabilities = np.maximum(probabilities, 0.0)
        return probabilities



