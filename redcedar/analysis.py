"""Dataset analysis — PCA, Mutual Information, Resource Estimation."""


class AnalysisManager:
    """Run dataset analysis operations on the server."""

    def __init__(self, client):
        self._client = client

    def preprocess(self, train_id, data):
        """Apply a trained quantum model's saved fitted preprocessing to data.

        Args:
            train_id: Training job ID from training.run().
            data: A CSV file path (uploaded as a samples file), or an uploaded
                  samples-file ID.

        Returns:
            Dict with preprocessed values in [0, 1] and metadata. The values
            are continuous; callers perform binarization.
            ``feature_type`` is ``original_input_features`` when each column
            corresponds to an original input feature (after preprocessing), or
            ``transformed_components`` when columns are derived from multiple
            input features, for example by PCA. ``feature_indices``
            (zero-based) and ``bits_per_feature`` align with the columns of
            ``values``. Indices refer to input features after ignored columns
            are removed, or to transformed components, respectively. Features
            assigned zero bits are omitted. An absent saved transform file
            disables that step. Zero-bit columns must be at the end; saved
            allocations select the leading preprocessed columns. Raises an
            error if the bit allocation is invalid or a transform cannot
            describe its feature mapping.
        """
        data_id = self._client.datasets._as_id(data, kind="samples")
        if self._client.core:
            return self._client._local_call(
                self._client.core.preprocess, train_id, data_id)
        return self._client._post(
            "/analysis/preprocess",
            body={"train_id": train_id, "data_id": data_id, "user_id": "sdk"},
        )

    def pca(self, dataset_id, verbose=False, on_progress=None):
        """Run PCA analysis on a dataset.

        Args:
            dataset_id: Dataset ID from the catalog (e.g., 'wdbc', 'iris').
            verbose: Print progress to stdout; "log" also prints the server's log for the job.
            on_progress: Callback(percent, message) for progress updates.

        Returns:
            Dict with variance_ratios, cumulative_variance, thresholds, etc.
        """
        if self._client.core:   # local mode: call the core directly
            return self._client._run_local(self._client.core.pca, dataset_id,
                                           verbose=verbose, on_progress=on_progress)
        return self._client._run_job(
            "/analysis/pca",
            "/analysis/pca/{job_id}/stream",
            body={"dataset_id": dataset_id},
            verbose=verbose,
            on_progress=on_progress,
        )

    def mi(self, dataset_id, verbose=False, on_progress=None):
        """Run Mutual Information feature importance analysis.

        Args:
            dataset_id: Dataset ID from the catalog.
            verbose: Print progress to stdout; "log" also prints the server's log for the job.
            on_progress: Callback(percent, message) for progress updates.

        Returns:
            Dict with ranked_features, cumulative_mi, thresholds, etc.
        """
        if self._client.core:   # local mode: call the core directly
            return self._client._run_local(self._client.core.mi, dataset_id,
                                           verbose=verbose, on_progress=on_progress)
        return self._client._run_job(
            "/analysis/mi",
            "/analysis/mi/{job_id}/stream",
            body={"dataset_id": dataset_id},
            verbose=verbose,
            on_progress=on_progress,
        )

    def qre(self, dataset_id, verbose=False, on_progress=None):
        """Run Quantum Resource Estimation.

        Args:
            dataset_id: Dataset ID from the catalog.
            verbose: Print progress to stdout; "log" also prints the server's log for the job.
            on_progress: Callback(percent, message) for progress updates.

        Returns:
            Dict with estimatedQubits, standardDeviation, plotData, etc.
        """
        if self._client.core:   # local mode: call the core directly
            return self._client._run_local(self._client.core.qre, dataset_id,
                                           verbose=verbose, on_progress=on_progress)
        return self._client._run_job(
            "/analysis/qre",
            "/analysis/qre/{job_id}/stream",
            body={"dataset_id": dataset_id},
            verbose=verbose,
            on_progress=on_progress,
        )
