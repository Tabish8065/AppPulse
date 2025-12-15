
# orchestrate.py (HPO with Managed Spot)
import boto3, sagemaker
from sagemaker.pytorch import PyTorch
from sagemaker.inputs import TrainingInput
from sagemaker.tuner import HyperparameterTuner, ContinuousParameter, IntegerParameter, CategoricalParameter

# ---- config ----
role   = "arn:aws:iam::893994910980:role/App-Pulse-SageMakerRole"
region = "us-east-1"
bucket = "app-pulse-dataset"
data_prefix = "dataset"   # folder containing your training CSVs

boto_sess = boto3.Session(region_name=region)
sess = sagemaker.Session(boto_session=boto_sess)

# ---- base estimator (script-mode) ----
estimator = PyTorch(
    entry_point="train.py",          # make sure src/train.py exists
    source_dir="src",
    role=role,
    framework_version="2.0.1",
    py_version="py310",
    instance_type="ml.g4dn.xlarge",
    instance_count=1,
    enable_sagemaker_metrics=True,
    sagemaker_session=sess,
    hyperparameters={
        "NORM_MODE": "global",
        "SEED": 42
        # NOTE: HPO will override searched hyperparameters below
    },
)

# ---- Managed Spot (optional)
# estimator.use_spot_instances = True
# estimator.max_run  = 1800
# estimator.max_wait = 3600
# estimator.checkpoint_s3_uri = f"s3://{bucket}/checkpoints/"

# ---- search space ----
hyperparameter_ranges = {
    "SEQ_LEN":       CategoricalParameter([90, 120]),  # or ["90","120"] if you prefer strings
    "BATCH_SIZE":    IntegerParameter(64, 112),
    "LR":            ContinuousParameter(1e-4, 2e-3),
    "WINDOW_STRIDE": IntegerParameter(15, 60),
    "EPOCHS":        IntegerParameter(20, 25),
    "PATIENCE":      IntegerParameter(3, 8),
}

# ---- metric regex (must match train.py single-line print) ----
metric_definitions = [
    {"Name": "val_mse", "Regex": r"val_mse=([0-9\.]+)"},
]
print("1")

# ---- tuner ----
tuner = HyperparameterTuner(
    estimator=estimator,
    objective_metric_name="val_mse",
    hyperparameter_ranges=hyperparameter_ranges,
    metric_definitions=metric_definitions,
    strategy="Bayesian",
    objective_type="Minimize",
    max_jobs=16,
    max_parallel_jobs=1,
    early_stopping_type="Auto",
)

# ---- training input channel ('train')
train_input = TrainingInput(
    s3_data=f"s3://{bucket}/{data_prefix}/",
    content_type="text/csv",
    distribution="FullyReplicated",
)

# ---- launch HPO
tuner.fit({"train": train_input}, wait=False)
print("HPO launched. Check SageMaker console for trial status and metrics.")
