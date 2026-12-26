# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Changes of coordinates applied to event samples as they are read.

:class:`SampleTransformer` is the hook by which a data loader changes the coordinates
its events are expressed in, carrying the Jacobian along so densities stay normalised.
"""

import abc

import numpy as np


class SampleTransformer(abc.ABC):
    """Change of coordinates applied to per-event samples as they are read.

    A data loader may express its events in coordinates the model does not use. Subclasses
    implement the forward map and its log Jacobian determinant, which is applied to the PE
    prior so that the reweighted density stays normalised across the change.

    See Also
    --------
    IdentitySampleTransformer : The no-op transformer, used when no change is needed.
    """

    @abc.abstractmethod
    def transform(self, samples: np.ndarray) -> np.ndarray:
        """Transform the input samples to a new coordinate system.

        Parameters
        ----------
        samples : np.ndarray
            The input samples to be transformed.

        Returns
        -------
        np.ndarray
            The transformed samples.
        """
        pass

    @abc.abstractmethod
    def log_abs_det_jacobian(
        self, samples: np.ndarray, transformed_samples: np.ndarray
    ) -> np.ndarray:
        """Compute the log absolute determinant of the Jacobian of the transformation.

        Parameters
        ----------
        samples : np.ndarray
            The original samples before transformation.
        transformed_samples : np.ndarray
            The transformed samples after applying the transformation.

        Returns
        -------
        np.ndarray
            The log absolute determinant of the Jacobian for each sample.
        """
        pass

    def check(self, samples: np.ndarray, transformed_samples: np.ndarray) -> np.ndarray:
        """Additional validity checks on a transformation.

        Subclasses may override this to reject samples the transform sends somewhere
        unusable -- outside the model's support, say. The base implementation accepts
        everything.

        Parameters
        ----------
        samples : np.ndarray
            The original samples, of shape ``(n_samples, n_parameters)``.
        transformed_samples : np.ndarray
            The transformed samples.

        Returns
        -------
        np.ndarray
            Boolean mask of length ``n_samples``, true for samples to keep.
        """
        return np.ones(samples.shape[0], dtype=bool)


class IdentitySampleTransformer(SampleTransformer):
    """The transformer that changes nothing.

    Used when the data loader's coordinates already match the model's, so the samples
    pass through untouched and the log Jacobian determinant is zero.
    """

    def transform(self, samples: np.ndarray) -> np.ndarray:
        """Return the samples unchanged.

        Parameters
        ----------
        samples : np.ndarray
            The samples to transform.

        Returns
        -------
        np.ndarray
            ``samples``, unchanged.
        """
        return samples

    def log_abs_det_jacobian(
        self, samples: np.ndarray, transformed_samples: np.ndarray
    ) -> np.ndarray:
        """The log Jacobian determinant of the identity, which is zero.

        Parameters
        ----------
        samples : np.ndarray
            The original samples.
        transformed_samples : np.ndarray
            The transformed samples; identical to ``samples``.

        Returns
        -------
        np.ndarray
            Zeros of shape ``samples.shape[:-1]``.
        """
        return np.zeros(samples.shape[:-1])
