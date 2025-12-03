import kagglehub

# Download latest version
path = kagglehub.dataset_download("giovannicarlozzi/serie-a-matches-dataset")

print("Path to dataset files:", path)