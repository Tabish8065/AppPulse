
import boto3, sagemaker
from sagemaker.pytorch import PyTorchModel

role = "arn:aws:iam::893994910980:role/App-Pulse-SageMakerRole"
region = "us-east-1"
# bucket = "app-pulse-dataset"
model_s3 = "s3://sagemaker-us-east-1-893994910980/pytorch-training-251209-1150-016-803c8c5d/output/model.tar.gz"

sess = sagemaker.Session(boto_session=boto3.Session(region_name=region))

pytorch_model = PyTorchModel(
    model_data=model_s3,          # tar.gz with model.pt + JSONs
    role=role,
    framework_version="2.0.1",
    py_version="py310",
    entry_point="inference.py",   # now supplied externally
    source_dir="src",             # folder that contains inference.py
    sagemaker_session=sess,
)

predictor = pytorch_model.deploy(
    initial_instance_count=1,
    instance_type="ml.m5.large",
    endpoint_name="apppulse-endpoint"
)
print("Endpoint deployed:", predictor.endpoint_name)
