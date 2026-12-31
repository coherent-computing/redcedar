"""Explainable AI — identify which features drive classification."""


class ExplainableManager:
    """Run explainable AI analysis on trained models."""

    def __init__(self, client):
        self._client = client

    def run(self, train_id, verbose=False, on_progress=None, settings=None, order=None,
            interaction_samples=None):
        """Run explainable AI analysis on a trained model.

        Constructs quantum circuits to identify which input
        features are most important for classification decisions.

        Args:
            train_id: Training job ID (from training.run() result).
            verbose: Print progress to stdout; "log" also prints the server's log for the job.
            on_progress: Callback(percent, message) for progress updates.
            settings: Optional dict of runtime overrides (e.g. backend, parallelize), and
                distribution_limit: how many bit patterns to return for each class
                qubit, most likely first (default 20; None returns all of them).
            order: Random forest only: also find the groups of this many features that work
                together most strongly (2: pairs; at most 3), as interactions in the result.
            interaction_samples: How many training rows the interactions are averaged over
                (default 50, at most 400). The time grows with it.

        Returns:
            Dict with feature_importances (one per feature, most important first;
            for a random forest, its importance per column), qubit_map (the
            quantum model's importance per data qubit), distributions,
            convergence values, feature_indices, etc.
        """
        interactions = {}
        if order is not None:
            interactions["order"] = order
        if interaction_samples is not None:
            interactions["interaction_samples"] = interaction_samples
        if self._client.core:   # local mode: call the core directly
            return self._client._run_local(self._client.core.explain, train_id, settings=settings,
                                           verbose=verbose, on_progress=on_progress, **interactions)
        body = {"train_id": train_id, "user_id": "sdk", **interactions}
        if settings:
            body["settings"] = settings
        return self._client._run_job(
            "/applications/explainable",
            "/applications/explainable/{job_id}/stream",
            body=body,
            verbose=verbose,
            on_progress=on_progress,
        )
