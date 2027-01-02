# Release Notes

**Red Cedar** is continually evolving, with issues fixed and enhancements made to add features.
This section presents a brief record of relevant changes made to each version that has been released. Latest version is at the top.

## Version 2.2 Release Notes

### Release 2.2 - 2 January 2027

- **Your own datasets in the web app** -- The web app's Datasets menu now has two pages: Example Datasets, the ready-made ones, and My Datasets, your own. A dataset of your own is one labeled file, plus any number of files of rows to classify, each with a file of their answers (the actual classes or values) when you have one. Add a dataset with its labeled file, and add rows to classify and answers later. The dataset in use is shown at the top of both pages, with a choice of how training uses its rows: keep 20% aside to test the model, as before (Evaluate tests the model on them), or train on all rows, for a model you will use on new rows (`test_size=0` in the SDK). The Classification and Regression pages list the files of the model's own dataset first. Your datasets stay the same when another server is active. Files uploaded earlier, or with the Python client, are under Other Files on My Datasets.

- **Score predictions in the web app** -- After you classify rows, or predict their values, a new step on the same page compares the predictions with the answers, when you know them: the dataset's answers with one click, a CSV file from your computer, or the target column when the rows still have it. Rows are matched by an ID column that both files have (for example `patient_id`), so the answers may be in another order or leave some rows out; otherwise they are matched by row order. For classification you see the accuracy, the results for each class and which rows are wrong; for regression the mean absolute error, R² and the error of each row. Download Predictions saves a file with one line for each row (with its ID when the rows have one), and after scoring also each answer and whether the prediction was right; Download Score Summary saves the totals.

- **A prediction for every row, from one method** -- The quantum learning framework has a new method, `evaluate()`, beside `train()` and `validate()`. It runs a trained model on any rows and returns the prediction for each one: the class, the probability of every class, or the regression value. Predictions on new rows and the regression scores (mean absolute error and R²) now use it, and the regression loss reads the model's output with the same code. Results are the same as in 2.1.1, on Qiskit and CUDA-Q.

- **Circuit structures on CUDA-Q** -- CUDA-Q now builds the circuit structure you choose (`circuit_structure`): `bipartite`, `funnel` or `qcnn2`, the same circuits as Qiskit. Before, it built `bipartite` whatever was chosen. Any other name now stops the training with an error on both. The web app's Circuit Structure menu no longer has Block; saved settings that use it become Bipartite.

- **The full explainable distribution** -- Explainable AI finds how likely each pattern of the data qubits is, and returned only the 20 most likely for each class qubit. The new setting `distribution_limit` returns as many as you ask for, or all of them: `client.explainable.run(train_id, settings={"distribution_limit": None})`. The default is still 20, and the web app still shows 20. On CUDA-Q and quantum hardware, all of them means the patterns that were measured. See [The Distributions](user_guide.md#the-distributions).

- **See the data as the circuit gets it** -- `client.analysis.preprocess(train_id, data)` returns your rows as a trained quantum model prepares them: scaled, compressed and reduced to the features it uses, with values from 0 to 1, and the number of qubits each feature has. See [client.analysis.preprocess](user_guide.md#clientanalysispreprocesstrain_id-data).

- **More trained models are kept** -- Each signed-in user now keeps their 100 newest models on a server instead of 20. As before, a training that takes a user past the limit deletes their oldest models (see [Known Issues](known_issues.md)).

- **More uploaded files are kept** -- Each signed-in user now keeps their 50 newest uploaded files of each kind (training files, and files of rows to classify) on a server instead of 20. As before, an upload that takes a user past the limit deletes their oldest file of that kind, unless a trained model still needs it.

- **Workers reconnect sooner** -- When a worker's network connection fails, it now tries again after 1 second, then at most every 15 seconds. Before, the wait grew to 60 seconds and stayed there after later failures too.

- **Large results arrive faster in the SDK** -- The Python client took about four times as long to read a job's result each time the result doubled in size, so a result of several MB could take half a minute. It now takes less than a second.

- **Stop any running job from the SDK** -- `client.stop(job_id)` stops training, evaluation, inference and explainable AI. Before, the SDK could stop only training, with `client.training.stop()`, which still works. See [Stopping a Job](user_guide.md#stopping-a-job).

- **Which features work together, for a random forest** -- Explainable AI can now also find the pairs of features a random forest uses together, beside the importance of each feature: `client.explainable.run(train_id, order=2)`, or Feature pairs on the web app's Explainable AI page. It is averaged over 50 training rows by default, takes from seconds to several minutes depending on the dataset and the number of trees, and can be stopped. A server needs the Python package `shapiq` for this; it is in `requirements.txt`. See [Feature Interactions](user_guide.md#feature-interactions).

- **Improved security** -- The web app and the server check access more strictly, to prevent unauthorized access.

- **Bug fix: stopping a job that is waiting in the queue** -- Asking the server to stop an inference or explainable AI job that was still waiting in the queue stopped the quantum job that was running instead, and the waiting job ran anyway. The server now refuses the request (409) and leaves the running job alone. The web app's Stop buttons are off while a job waits, so they were not affected.

## Version 2.1 Release Notes

### Release 2.1.1 - 16 December 2026

- **Regression predicts much better** -- On the Energy Efficiency example (`05_regression.ipynb`), the predictions are now off by 4.7 on average, about half the error of always guessing the average (9.3); with 2.0 they were off by 19.7. A regression model's target is now scaled to 0-1 when the training data is prepared, and the scaling is saved with the model's preprocessing, so evaluation and predictions scale their targets the same way. For the `huber` and `mse` losses, the optimizer now works on each row's prediction error instead of the model's raw output (`mse` was not accepted by the optimizer before). Regression models trained with 2.1 still work and give the same results as before; train them again to get the better predictions.

- **CUDA-Q training shows measured results** -- On CUDA-Q, the loss and accuracy shown during training were the optimizer's own forecast rather than measured values, and the loss appeared to jump up at the start of each new layer. They are now measured on every update, so they are real values, as Qiskit's are. Without a shot count, CUDA-Q now samples 1,000 shots per circuit instead of 100: at 100 shots the noise was larger than the changes the optimizer looks for, and training stalled. CUDA-Q models now train to about the same loss as Qiskit's exact simulation. Measuring on every update runs more circuits, so CUDA-Q training takes longer (an 8-qubit training on one GPU about 40% longer). Qiskit is not affected. A faster way to get exact results on CUDA-Q is planned.

- **Several GPUs for a compute server** -- A CUDA-Q worker can now run on several GPUs with MPI, for example on an HPC node: `srun_worker.sh` starts it on all GPUs of the Slurm allocation, or on `-g N` of them. The first process runs the server and the optimizer, and the circuits of each step are split over all GPUs. A worker on one GPU (`run_worker.sh`) now sets up CUDA-Q before it connects, so the first training no longer includes that setup.

- **Worker scripts** -- Workers now start with their own scripts: `run_worker.sh` (one GPU, or CPU for Qiskit) or `srun_worker.sh` (several GPUs). `run_server.sh` again only runs a server; in 2.1 a worker started with `run_server.sh --connect`, which now stops with a message pointing to `run_worker.sh`.

- **Faster CUDA-Q circuits** -- CUDA-Q circuits now measure only the qubits the model reads its prediction from, as Qiskit does, instead of every qubit, and the model's parameter values are prepared once per set rather than once per circuit. Training results are unchanged.

- **Node order on CUDA-Q** -- The entanglement nets now share their structure between Qiskit and CUDA-Q, so CUDA-Q follows the Node Order settings Sub-net first and New nodes only, as Qiskit does. Before, CUDA-Q ran them as Sequential.

- **Training log** -- Each training's log now starts with the number of qubits and how the circuits run (for example "CUDA-Q nvidia, parallel on 4 GPUs (MPI)", or "Qiskit statevector"), and ends with a table of how many circuits ran, the time spent running them and the time spent in the rest of the training. With several GPUs it also shows each GPU's share.

### Release 2.1 - 6 December 2026

- **Remote compute servers** -- A Red Cedar server can now run as a worker that connects out to the central server users work with and announces itself there. Because the worker opens the connection, it needs no open port and can provide compute from behind a firewall, such as a GPU workstation or an HPC node. A super user selects the active worker under Admin > Servers; jobs then run on it, and return to the central server if it disconnects. The active worker can't be changed while it has a job running or queued. Catalog datasets kept only on the central server can be used while a worker is active. Workers sign in with a super user's SDK key and keep their own uploads and trained models. The feature is visible to super users only.

- **Faster optimizer** -- When the optimizer tries several values of a parameter, the circuits for all of them now go to the simulator or quantum computer in one submission, instead of one submission per value. The optimizer code is also simpler. In our tests, an 8-qubit, one-layer Qiskit training went from 56 s to 51 s, with the same test accuracy.

- **Repetitions setting** -- `num_repetitions` sets how many times the optimizer goes through the nodes of each layer (default 1). With 2, every node is optimized a second time, starting from the first pass's values; training takes about twice as long. Set it on the web app's Training Settings page, beside Nodes to Optimize per Layer, or with `settings={"num_repetitions": 2}` in the SDK (`--set num_repetitions=2` on the command line).

- **Quantum regression reports the same scores as the random forest** -- After training, a quantum regression model reports the test mean absolute error and R², in the target's units, as the random forest does: on the web app's Training page, in each layer's results and in the SDK's `training.run()` result. Evaluate (`training.evaluate()`) reports R² too. The training loss is still shown, but it is measured on targets scaled to 0-1, so it can't be compared with the forest's numbers. For regression the web app no longer shows accuracy, which applies to classes only, and Training Analysis now shows a regression model's test loss over training (it showed nothing before).

- **Regression training fixes** -- Quantum regression now scales the target with the range of the training targets, saved with the model; before, it used the range of whichever rows it saw first, which could shift every prediction. The optimizer compares each update with the actual target values, and the huber loss is computed on the error itself. Regression models trained with an earlier version should be retrained.

- **Bug fix: CUDA-Q on several GPUs with more than two classes** -- The command-line workflow run on several GPUs with MPI (`RC_PARALLEL=1`) stopped with a `KeyError` on every process except the first when the model had more than one prediction qubit. Fixed; such models now train on 16 GPUs.

- **CUDA-Q with one setting** -- The command-line workflows (`run_qml_workflow.py`, for classification and regression) take `-a cudaq` or `-a qiskit`, like the server's start script. With `-a cudaq`, neither `RC_CIRCUIT_API` nor `RC_EXECUTOR` needs to be set in the environment.

- **The same training code everywhere** -- Training, evaluation, predictions and explainable AI now run the same code whether they are started from the web app, the SDK, local mode or the command-line workflows, so results agree between them. Results are the same as in 2.0.

- **Missing values are named** -- A training file with empty cells used to give only "Missing values are not supported." The message now lists each column with empty cells and how many, and the number of rows affected. It appears when the file is checked after upload and when training starts.

- **Web app: classes with no test rows** -- The per-class results showed 0.0% for a class that had no rows in the test set. They now show a dash.

- **Web app: unlabeled datasets and an overview diagram** -- The files a trained model classifies or predicts are now called unlabeled datasets (they were sample datasets), in the menu and on the pages. The Overview page has a diagram of how a training dataset becomes a model, and how the model turns an unlabeled dataset into predictions.

- **SDK 2.1.0** -- The SDK itself has no changes in this release; its version follows the server's. It works with 2.0 and 2.1 servers.

## Version 2.0 Release Notes

### Release 2.0 - 14 November 2026

- **Explainable AI: one importance per feature** -- When a feature is encoded on several data qubits, explainable AI gave one importance per qubit only. It now also returns `feature_importances`, one per feature: the probability that any of the feature's qubits reads 1 (for a one-qubit feature, the same as before), with each qubit's own importance. `redcedar explain` shows it (see [Explainable AI](user_guide.md#explainable-ai)).

- **Columns that are not features are left out** -- Text columns (such as a patient name) and ID columns (named like an ID, or row numbers at the start of a file without a header) are no longer used as features, and training reports them. A text column used to stop training with an error, and a numbered ID was used as a feature, which can make the test accuracy look better than it is. Prediction files may have these columns or not (see [Your Own Data](user_guide.md#your-own-data)). Models trained with an earlier version still read their files with every column, so their results don't change.

- **Bug fix: N bits per feature** -- `bits_type` `"1"`, `"2"` or `"3"` (the web app's "N bits per feature") stopped training with "num_bits should be sum of pca_bits" unless the number of features times N happened to equal the data qubits. It now takes as many of the most important features as the data qubits hold; the last one gets the qubits left over.

- **Bug fix: local mode with a new job database** -- The first upload in [local mode](user_guide.md#local-mode-for-development) failed with "no such table: jobs" when the job database was new.

- **Command line** -- `redcedar train` takes any setting with `--set KEY=VALUE` (dotted keys for groups, such as `forest_options.n_estimators`), over a settings file, and has new flags: `--model`, `--trees`, `--min-layers`, `--nodes`, `--batch-size`, `--parallelize`, and `--save DIR` to write the result to a folder. A new `redcedar explain` command shows the features a model relies on. The User Guide shows how to move from `run_qml_workflow.py` (see [Command Line](user_guide.md#command-line)).

- **Bug fix: queued jobs in the web app showed no results** -- When Explainable AI, Evaluate, Classification, Regression or Training Analysis had to wait in the queue and then ran quickly, the page went back to "Idle" without showing the results. The page now shows them.

- **Trained models are kept** -- The server deleted every model older than 24 hours, and all but the newest 30, each time it started, so a restart or an update removed older models. Now each signed-in user keeps their 20 newest models: when a training takes a user past 20, their oldest are deleted (see [Known Issues](known_issues.md)).

- **All your models are listed** -- `client.inference.models()`, `redcedar models` and the web app's Recent Models showed only your six newest models. They now list all of them, newest first (a server keeps each user's 20 newest models); `models(limit=N)` lists fewer. Models trained within the same minute were not always listed newest first; they are now.

- **Prediction files are stored as sample datasets** -- A CSV file passed by path to `inference.run()` or `redcedar predict` was stored as a training dataset, with a new copy on every call. It is now stored as a sample dataset, and a sample file identical to one you already uploaded (same name and contents) is not stored again: the earlier one is used, also in the web app. Training files are stored each time, as before. `datasets.upload()` and `datasets.uploads()` take `kind="samples"` (see [Your Uploaded Files](user_guide.md#your-uploaded-files)).

- **File names instead of server paths** -- `redcedar models`, the training console output and the web app's Recent Models showed an uploaded file by its path on the server. They now show the file name.

- **Web app** -- Explainable AI, Evaluate, Classification and Regression show the queue position while a job waits, as Training does. Explainable AI's description fits a random forest when one is the active model. The Regression page explains that a model trained on a catalog dataset has its columns checked when it runs.

- **Random forest baseline** -- `settings={"model": "random_forest"}` trains a random forest, a classical model, instead of the quantum model, on the same training rows, and tests it on the same held-out rows, so the two results can be compared directly. Evaluation, predictions and explainable AI (feature importances) work on it with the same calls. Its settings go in `forest_options` (number of trees up to 2000, minimum rows per leaf, depth, features per split, class weight). Forest jobs run beside quantum jobs instead of waiting for them. In the web app, Training Settings has Quantum and Random Forest tabs; the tab shown is the model Run Training trains (see [Random Forest](user_guide.md#random-forest)). Two new example notebooks: `06_random_forest.ipynb` (the Quick Start's steps with a forest) and `07_quantum_and_forest.ipynb` (both models side by side), and the script `quantum_and_forest.py`.

## Version 0.9 Release Notes

Version 0.9 is the first tagged version of Red Cedar. Each release below lists the changes since the one before it.

### Release 0.94 - 11 November 2026

- **Delete uploaded files and models from the SDK** -- `client.datasets.uploads()` lists your uploaded files and `client.datasets.delete_upload(dataset_id)` deletes one. `client.inference.delete_model(train_id)` deletes one of your trained models. A model needs the file it was trained on, so delete the models trained on a file before the file (see [Your Uploaded Files](user_guide.md#your-uploaded-files)).
- **Your own models only** -- `client.inference.models()`, `redcedar models` and the web app's Recent Models list the models you trained. They listed every user's models before.
- **Sample datasets** -- The web app has two kinds of uploaded files: training datasets, with the classes or target values the model learns from, and sample datasets, the rows a trained model classifies or predicts. Inference > Classification and Regression run the active model on a sample dataset whose columns fit it, show the predictions, and download them as a CSV file. Scoring a model on its held-out test rows moved to Model Training > Evaluate.
- **How a dataset will train** -- After a training dataset is uploaded, the web app shows how it will be trained (for example "Trains as classification of the last column, diagnosis"), in the upload list, and on Run Training. A file whose target is whole numbers is detected as classification, one class per value; a link offers to train it as regression instead.
- **Delete models in the web app** -- Recent Models has a delete button on each model, with a two-step confirmation.
- **Public datasets** -- In the web app, a file you upload can be made public: other users then see it under Public Files, with your name, and can train on it. Only you (or a super user) can delete it.
- **Uploaded files are private** -- A user can use an uploaded file only when it is theirs or public, in every request that takes its ID.
- **Models are private** -- Evaluation, predictions, training analysis and explainable AI refuse a model that another user trained, as if it didn't exist.
- **The 20-file limit keeps files that models need** -- When an upload takes a user past 20 files, the oldest is deleted as before, unless a trained model still needs it: a model reads its training file again, so deleting it would break the model.
- **Admin pages** -- An Admin section in the web app's menu holds Jobs, Users, Uploads and Models. Admins can use Jobs (and now manage the job queue, which needed the super role) and Models, a list of every user's trained models; super users can also manage users, see and delete every user's uploaded files, and delete any model. Job Management shows each job's owner by name, and its tables sort by any column. The sort on the admin pages is remembered.
- **User Management** -- A Last Active column (who is using the app right now), an invite dialog, and a way to sign out and manage your account on a phone.
- **Training Settings page** -- Regrouped: the dataset first, the seed among the primary settings, and an Execution section with the backend and parallelization.
- **WDBC with its original labels** -- The catalog's WDBC dataset now has the diagnosis as `M` and `B`, from the original UCI release, instead of OpenML's `1` and `2`. The rows are the same. **Models trained on WDBC with an earlier version predict `1`/`2`: retrain them to get `M`/`B`.**
- **Bug fix: the queue status shared the running job's owner** -- Every signed-in user's queue status included the running job's ID and its owner's user ID. Only the job's owner gets them now.

### Release 0.93 - 8 November 2026

- **Predictions on new data** -- `client.inference.run(train_id, "new_data.csv")` returns a prediction for each row: the class label and the probability of each class, or a number for a regression model. When the file also has the target column, the result includes the accuracy (classification) or the mean absolute error (regression). Columns are matched by header name, or by position in a file without a header row. `output="predictions.csv"` writes the rows with their predictions.
- **Evaluation renamed** -- Scoring a model on the test rows held back from its training run is now `client.training.evaluate(train_id)`, and `client.inference.run()` makes predictions on new data. Code that called `inference.run(train_id)` for the test accuracy must change to `training.evaluate(train_id)`. The example notebooks are updated.
- **Regression** -- `training.run(..., task="regression")` trains a regression model. Without `task=`, the task is detected from the target column; whole numbers are read as classes, so pass `task="regression"` for a target of whole numbers. Evaluation, predictions and the training replay support regression models (loss and mean absolute error); explainable AI supports classification models only. Settings: `num_qubits_target` (default 2) and `loss_type` (default `weighted_hamming`). **Regression predictions are not useful yet in this release:** on the Energy Efficiency example the model predicts about the same value for every sample, and its error is larger than that of predicting the average (see [Known Issues](known_issues.md)).
- **Train on all rows** -- `test_size=0` trains the model on every row. The model then has no test set: the layer results have no test values, and `training.evaluate()` and `training.analyze()` report that there are no test rows.
- **CSV files directly** -- `training.run()` and `inference.run()` take a CSV file path and upload it.
- **Command line** -- The `redcedar` command: `redcedar train`, `evaluate`, `predict` and `models` (also `python -m redcedar`).
- **Connecting** -- `connect()` defaults to `http://127.0.0.1:8002`. A hosted server requires an API key (see [Connecting to a Server](user_guide.md#connecting-to-a-server)). `connect(local=True)` calls the Red Cedar code directly in your Python process, with no server, for development with the Red Cedar source (`pip install -e .` in the `red-cedar` folder); see [Local Mode](user_guide.md#local-mode-for-development).
- **Quieter progress** -- `verbose=True` now prints the progress line, a dot every few seconds while the job is working, and the test result after each training layer. The server's full log for the job, which `verbose=True` used to print, now needs `verbose="log"` (`--log` on the command line).
- **Explainable AI names principal components** -- With dimension reduction (`dimension_reduction: "pca"`, the default), a data qubit holds a principal component, a mix of all the dataset's columns. Explainable AI now names it `PC1`, `PC2`, ... and lists in `made_of` the columns with the largest shares of it, largest first; the web UI shows them in a table under the qubit mapping. With `dimension_reduction: "none"`, each data qubit holds one column and is named after it (see [Explainable AI](user_guide.md#explainable-ai)).
- **Examples** -- The example notebooks are reworked and saved with the output of a run, so they can be read on GitHub. The Quick Start trains on classified samples, classifies the samples in a second file, and checks the predicted classes against their actual classes; `quick_start.py` does the same from the command line. `05_regression.ipynb` shows the same steps for regression. The other notebooks follow the same structure, and `01_full_pipeline.ipynb` is removed (see [Examples](examples.md)).
- **Documentation** -- The Quick Start's second step is "Classify Samples Using the Trained Model". The User Guide explains the training loss and accuracy, and what explainable AI's feature names mean with and without dimension reduction.
- **Versions** -- `client.status()` and `redcedar status` show the server's version and the SDK's. The SDK now follows the server's version number: this release is SDK 0.93.0 (it was 0.1.0), and SDK-only fixes get a new patch number (0.93.1, 0.93.2, ...).
- **Bug fix: CUDA-Q server crash** -- A server running on CUDA-Q could crash after several training jobs. Fixed.
- **Bug fix: seeded CUDA-Q runs** -- Two CUDA-Q runs with the same seed could give different results. Seeded runs now repeat.
- **CUDA-Q explainable AI** -- Explainable AI on CUDA-Q is seeded and uses 10000 shots, so repeated runs on the same model give the same result. The shot count is temporary and will become a setting.
- **Bug fix: fractional targets in CSV files with a header row** -- The target column of such a file was read as text, so a fractional regression target was detected as class labels. Targets that are numbers are now read as numbers.
- **Bug fix: CSV files without a header row and with text class labels** -- The class label in the last column (for example `M`) made the first row look like a header, so the first sample was used as column names and not loaded. The header check now looks at the feature columns, and counts a text value at the top of the target column only when it doesn't occur again in that column (a column name, not a class label).
- **Bug fix: split sizes for uploaded files** -- `train_size` and `test_size` were ignored for uploaded CSV files, which always used the 80/20 split.
- **Bug fix: explainable AI feature names** -- With dimension reduction (the default), the numbers of the selected components were looked up in the dataset's column names, so a data qubit was labelled with a column it did not stand for (for example `mean_radius` for principal component 1). Components are now named as above.
- **Bug fix: explainable AI importance for features with more than one qubit** -- The importance values were shifted by one qubit for each extra qubit of a feature, and the last data qubit always showed 0%. Each qubit now gets its own value.
- **Bug fix: web UI Job Management times and job types** -- Times are shown in your local time zone (they were UTC without saying so), and each job is labelled with its type (training, inference, explainable AI, training analysis, PCA, mutual information, resource estimation).

### Release 0.92 - 2 November 2026

- **CUDA-Q results corrected** -- On the CUDA-Q backend, the predicted class was read from the wrong qubit: a data qubit instead of the prediction qubit. Training on CUDA-Q was therefore scored against the wrong bit. Results are now read by qubit index, the same way as on Qiskit. On a 6-qubit WDBC test, CUDA-Q test accuracy went from 0.535 to 0.781 (Qiskit: 0.746). **Models trained on CUDA-Q with an earlier version should be retrained.** Models trained on Qiskit are not affected.
- **Same bit order on Qiskit and CUDA-Q** -- CUDA-Q circuits are now built so that their results come back in the same bit order as Qiskit, and results are no longer reversed after execution. Qiskit and CUDA-Q now give the same results for the same circuit, within shot noise.
- **Seed and operator direction** -- Two new training settings: `seed`, which sets the initial parameters, and `op_direction` (`backward`, the default, or `forward`). Both are saved with the model. With a seed set, repeated runs give the same result on Qiskit and on CUDA-Q. On CUDA-Q, the first seeded run after the server starts can differ slightly from later runs with the same seed.
- **Shared optimizer for classification and regression** -- Classification and regression now use the same optimizer and loss function code. Classification results are unchanged. The regression loss options are `hamming`, `weighted_hamming` and `huber`.
- **Bug fix: regression workflow** -- The command-line regression workflow (`workflow_regression/`) failed with a `TypeError` at the final test step, after training had finished, so no results were saved. It now reports the test loss and saves results.
- **Bug fix: queued jobs** -- A queued job started only when another request reached the server, so with only Python client SDK jobs, a queued job could wait indefinitely. The next queued job now starts as soon as the running job finishes.
- **Bug fix: job progress streams** -- Progress events that arrived while the server was sending earlier events were dropped. Training curves could miss points, and a lost completion event left the client waiting. All events are now delivered, for both training and analysis jobs.
- **Bug fix: CSV files without a header row** -- Class labels from a CSV file with no header row were read as numbers, and saving the per-class results failed. Class labels are now strings for both kinds of file. Regression targets are unchanged.
- Circuits that contain a mid-circuit measurement now raise a clear error instead of returning shifted bits on hardware. Red Cedar circuits do not contain any today.
- New checks in `tests/` for CUDA-Q bit order and class reading (`test_cudaq_bit_order.py`, `check_cudaq_class_read.py`), CUDA-Q results against an exact statevector (`test_cudaq_cct_exact.py`), Qiskit and CUDA-Q equivalence (`test_api_equivalence.py`), and explainable AI from start to finish on both APIs (`check_eai.py`).

### Release 0.91 - 28 September 2026

- **IQM hardware support** -- Training and inference can run on IQM quantum computers (Garnet, Sirius, Emerald) through `qiskit-iqm`, using backend IDs such as `iqm-garnet`. Circuits are sent in batches of 100. The access token is read from `IQM_API_TOKEN`. **Requires an additional package**: `pip install qiskit-iqm`.
- **Stop a running job** -- A new endpoint, `POST /jobs/{job_id}/stop`, stops any running or queued job: training, inference or explainable AI.
- **Data loading and preprocessing (preview)** -- A new module, `quantum_learning/data_loading/`, adds `ClassicalData.load_data()`, train/test splitting, preprocessing (including PCA that chooses the number of components automatically), bit-bit encoding transforms, settings with type checking, and saving and loading of preprocessing objects. The notebook `advanced_data_loading.ipynb` in the same folder shows how to use it. The training workflows and the server do not use it yet.
- Fixed server startup on Windows: `run_server.bat` now starts the server with `python -m uvicorn`.

### Release 0.90 - 23 September 2026

Version 0.9 is the base version from which versioning began. It provides a server for dataset analysis, training, inference and explainable AI, along with command-line workflows for classification and regression and a Python client SDK for notebooks and scripts. Models are defined as hierarchical operators rather than circuits and are synthesized for the selected backend; training uses sub-net initialization, bit-bit encoding of classical data, and exact coordinate update, with no classical optimizer. Circuits run on Qiskit simulators, on CUDA-Q (including multi-GPU execution), and on IonQ simulators and hardware.

<br>
&nbsp;&copy;&nbsp;2026 Cascade Quantum. All Rights Reserved.
