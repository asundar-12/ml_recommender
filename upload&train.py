import boto3
from sagemaker import get_execution_role
from sagemaker.estimator import Estimator

# Define S3 bucket and paths
s3_bucket = "movie3input"
output_bucket = "movie3output"
s3_prefix = "recommender-data"

# Define local filenames
train_filename = "train.csv"
test_filename = "test.csv"

# Upload files to S3
s3_client = boto3.client("s3")
s3_client.upload_file(train_filename, s3_bucket, f"{s3_prefix}/train/train.csv")
s3_client.upload_file(test_filename, s3_bucket, f"{s3_prefix}/test/test.csv")

# S3 paths for training script
train_data_path = f"s3://{s3_bucket}/{s3_prefix}/train/train.csv"
test_data_path = f"s3://{s3_bucket}/{s3_prefix}/test/test.csv"

print(f"Train data uploaded to: {train_data_path}")
print(f"Test data uploaded to: {test_data_path}")

# Set up SageMaker session
role = get_execution_role()  # Make sure AWS role has SageMaker permissions

# Specify training script location
script_path = "train_recommender.py"

# Define S3 input and output paths
input_data = {
    "train": f"s3://{s3_bucket}/{s3_prefix}/train/",
    "test": f"s3://{s3_bucket}/{s3_prefix}/test/"
}
output_data = f"s3://{output_bucket}/output/"

# Define the estimator
estimator = Estimator(
    role=role,
    entry_point=script_path,  
    instance_type="ml.m5.large",
    instance_count=1,
    output_path=output_data,  
)

# Start the training job
estimator.fit(input_data)
